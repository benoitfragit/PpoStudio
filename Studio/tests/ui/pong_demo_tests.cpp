// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The one-click Pong demo of the start screen, headless, with the real ppokit-run: a
 *        click creates the project, trains it and plays its BEST; a second click learns again
 *        and keeps the changes of the user; a folder in use or not writable is explained; a
 *        folder of the same name that is not the demo is left byte for byte.
 */
#include "page_text.hpp"
#include "evaluation_view.hpp"
#include "export_panel.hpp"
#include "pong_demo.hpp"
#include "studio_app.hpp"
#include "studio_theme.hpp"

#include "ppokit/editor/export_session.hpp"
#include "ppokit/eval/best_store.hpp"
#include "ppokit/runtime/writer_lock.hpp"
#include "ppokit/schema/project.hpp"

#include <imgui.h>
#include <imgui_internal.h>
#include <imnodes.h>
#include <implot.h>

#include <chrono>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <map>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace ppokit;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

void Frame(studio::StudioApp& app, std::string* text = nullptr)
{
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(0.F, 0.F));
    ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
    ImGui::Begin("studio", nullptr, ImGuiWindowFlags_NoDecoration);
    if (text) ImGui::LogToBuffer(2);
    app.Draw();
    if (text) *text = EndLog();
    ImGui::End();
    ImGui::Render();
}

void Click(studio::StudioApp& app, ImVec2 point)
{
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(point.x, point.y);
    Frame(app);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    Frame(app);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    Frame(app);
    io.AddMousePosEvent(-1.F, -1.F);
}

/** @brief Draws frames until `done`, or two minutes. */
bool Until(studio::StudioApp& app, std::function<bool()> const& done)
{
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::minutes(2);
    while (std::chrono::steady_clock::now() < deadline)
    {
        Frame(app);
        if (done()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return false;
}

bool ConsoleHas(studio::StudioApp& app, std::string const& part)
{
    for (std::string const& line : app.Project()->ConsoleLines())
    {
        if (line.find(part) != std::string::npos) return true;
    }
    return false;
}

std::string ReadText(fs::path const& path)
{
    std::ifstream stream(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

/** @brief The programs a studio of the build tree knows; no viewer, since there is no screen. */
std::vector<fs::path> Programs()
{
    return {PPOKIT_RUN_PROGRAM, PPOKIT_GRAPH_NETWORK, PPOKIT_PONG_ENVIRONMENT, PPOKIT_PONG_VISUALISER};
}

/** @brief Clicks the button, waits for the best agent to play, then stops everything. */
void LearnsThenPlays(studio::StudioApp& app, fs::path const& folder, std::string const& when)
{
    Frame(app);
    Frame(app);
    Check(app.Start().LastHotspots().demo.x > 0.F, when + ": the start screen offers the demo");
    Click(app, app.Start().LastHotspots().demo);
    Frame(app);
    Check(app.Project() != nullptr && app.Project()->Project().root == folder && app.Project()->Running(),
        when + ": one click opens the project and trains it");
    if (app.Project() == nullptr) return;
    Check(app.Project()->Shown() == studio::ProjectWindow::Section::Run && !app.Project()->NotBuilt(),
        when + ": the curves are shown, and there is nothing to build");
    // The training may end just after a frame: the next one starts the game.
    auto const ended = [&] {
        if (app.Project()->Running()) return false;
        Frame(app);
        return !app.Project()->Running();
    };
    Check(Until(app, [&] { return app.Project()->LoadedModel().has_value() || ended(); })
            && app.Project()->LoadedModel() && app.Project()->LoadedModel()->role == "BEST",
        when + ": once it has learned, the BEST plays: " + app.Project()->Status());
    Check(app.Project()->Status() == "It learned! The best agent plays." && !app.Project()->StatusIsError(),
        when + ": the status says so: " + app.Project()->Status());
    Check(app.Project()->Shown() == studio::ProjectWindow::Section::Run, when + ": the page does not change");
    auto const best = eval::ReadBest(folder / "checkpoints", "pong_validation");
    Check(best && best->report.Passed(), when + ": a BEST that passed the validation is kept");
    Check(fs::exists(folder / "checkpoints" / "history"), when + ": the Time machine has its history");
    Check(ConsoleHas(app, "--fresh"), when + ": it learns from zero");
    app.Project()->RequestStop();
    Check(Until(app, [&] { return !app.Project()->Running(); }), when + ": Stop ends the game");
    Check(!app.Project()->Running(), when + ": nothing starts after a Stop");
}

auto ExportFormats(studio::StudioApp& app)
{
    Click(app, app.Project()->Evaluation()->LastHotspots().exportMenu);
    Frame(app);
    return app.Project()->Evaluation()->LastHotspots();
}

/** @brief Opens the menu of the rare actions. @return Where it offers the import, its first line. */
ImVec2 ImportItem(studio::StudioApp& app)
{
    Click(app, app.Project()->Evaluation()->LastHotspots().more);
    std::string text;
    Frame(app, &text);
    auto const& popups = ImGui::GetCurrentContext()->OpenPopupStack;
    Check(text.find("Import ONNX") != std::string::npos && popups.Size == 1, "the menu of the page offers the import");
    if (popups.empty()) return ImVec2(-1.F, -1.F);
    ImGuiWindow* const menu = popups.back().Window;
    return ImVec2(menu->Rect().GetCenter().x, menu->Pos.y + menu->WindowPadding.y + ImGui::GetTextLineHeight() * 0.5F);
}

/** @brief The part of a dialog that holds its fields: its buttons are under it. */
ImGuiWindow* FieldsOf(ImGuiWindow const* dialog)
{
    for (ImGuiWindow* const child : dialog->DC.ChildWindows)
        if (std::string(child->Name).find("/fields_") != std::string::npos) return child;
    Check(false, "the dialog has fields");
    return const_cast<ImGuiWindow*>(dialog);
}

void OpenExport(studio::StudioApp& app)
{
    if (!app.Project() || !app.Project()->Evaluation()) return;
    app.Project()->Show(studio::ProjectWindow::Section::Evaluation);
    auto& style = ImGui::GetStyle();
    float const original = style.FontScaleDpi;
    for (float dpi : {1.F, 1.5F})
    {
        style.FontScaleDpi = dpi;
        Frame(app);
        Frame(app);
        auto const checkDialog = [&](ImVec2 button, char const* title) {
            Click(app, button);
            std::string text;
            Frame(app, &text);
            if (std::string(title) == "Import ONNX")
                Check(text.find("Play and Evaluate") != std::string::npos && text.find("cannot resume training") != std::string::npos
                        && text.find("Without a checkpoint, Train starts from scratch") != std::string::npos,
                    "the import dialog explains how to use the policy and the training limitation");
            auto const* dialog = ImGui::FindWindowByName(title);
            auto& io = ImGui::GetIO();
            Check(dialog && dialog->Active && dialog->Size.x <= io.DisplaySize.x && dialog->Size.y <= io.DisplaySize.y,
                std::string("Evaluation opens ") + title + " within the window");
            auto const escape = [&] {
                io.AddKeyEvent(ImGuiKey_Escape, true);
                Frame(app);
                io.AddKeyEvent(ImGuiKey_Escape, false);
                Frame(app);
            };
            // In a field, then in an open list, Escape leaves that one only: what was typed elsewhere stays.
            for (char const* const inside : {"##destination", "##source"})
            {
                if (!dialog || (std::string(inside) == "##source" && std::string(title) == "Import ONNX")) continue;
                ImGui::ActivateItemByID(FieldsOf(dialog)->GetID(inside));
                Frame(app);
                Frame(app);
                bool const entered = io.WantTextInput || ImGui::GetCurrentContext()->OpenPopupStack.Size > 1;
                escape();
                Check(entered && dialog->Active && !io.WantTextInput && ImGui::GetCurrentContext()->OpenPopupStack.Size == 1,
                    std::string("Escape in ") + inside + " keeps " + title + " open");
            }
            escape();
            Check(dialog && !dialog->Active && !app.Project()->Unsaved(), "Escape closes without changing the project");
        };
        checkDialog(ExportFormats(app).exportC99, "Export C99");
        checkDialog(ExportFormats(app).exportOnnx, "Export ONNX");
        checkDialog(ImportItem(app), "Import ONNX");
    }
    style.FontScaleDpi = original;
}

void CheckPolicyFile(editor::ExportSession& job, fs::path const& project, editor::ExportRequest const& request)
{
    job.Start(PPOKIT_RUN_PROGRAM, project, request);
    auto const limit = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (job.Busy() && std::chrono::steady_clock::now() < limit)
    {
        job.Poll();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    Check(!job.Busy(), "policy check completes");
}

/** @brief Without the agent chosen, an export says so before it starts, and makes no folder for nothing. */
void NothingToExport(fs::path const& folder)
{
    auto const project = schema::LoadProject(folder);
    bool const had = fs::exists(folder / "export");
    auto const shown = [&](editor::TrainedAgents const& agents, bool chooseBest) {
        studio::ExportPanel panel(project, {PPOKIT_RUN_PROGRAM}, editor::ExportAction::ExportC99, agents, editor::AgentToExport(agents));
        Check(!panel.TakeChoice(), "the dialog opens on the agent of the button, and chooses nothing by itself");
        fs::path lastOnnx;
        std::string text;
        auto const frame = [&] {
            ImGui::NewFrame();
            ImGui::LogToBuffer(3);
            panel.Draw(nullptr, lastOnnx);
            text = EndLog();
            ImGui::Render();
        };
        auto const press = [&](ImGuiID id) {
            ImGui::ActivateItemByID(id);
            frame();
            frame();
        };
        frame();
        frame();
        ImGuiWindow* const dialog = ImGui::FindWindowByName("Export C99");
        if (chooseBest)
        {
            press(FieldsOf(dialog)->GetID("##source"));
            // Dear ImGui knows a choice by its rank, then by its name.
            ImGuiWindow* const list = ImGui::GetCurrentContext()->OpenPopupStack.back().Window;
            press(ImHashStr("BEST", 0, list->GetID(0)));
        }
        std::string const before = text;
        // With the mouse: a dimmed button does not answer it.
        ImGuiIO& io = ImGui::GetIO();
        ImGuiID const button = dialog->GetID("Check compatibility");
        for (float y = dialog->Pos.y; y < dialog->Pos.y + dialog->Size.y; y += 6.F)
        {
            io.AddMousePosEvent(dialog->WorkRect.Max.x - 20.F, y);
            frame();
            if (ImGui::GetCurrentContext()->HoveredId == button) break;
        }
        for (bool const down : {true, false})
        {
            io.AddMouseButtonEvent(ImGuiMouseButton_Left, down);
            frame();
        }
        io.AddMousePosEvent(-1.F, -1.F);
        frame();
        Check(panel.TakeChoice() == (chooseBest ? std::optional(editor::ExportSource::Best) : std::nullopt) && !panel.TakeChoice(),
            "a choice of the dialog is told once");
        return before + "\n--- " + text;
    };
    editor::TrainedAgents agents;
    std::string const never = shown(agents, false);
    Check(never.find("Train first.") != std::string::npos && never.find("Check failed") == std::string::npos
            && never.find("exit 1") == std::string::npos,
        "a project never trained: " + never);
    agents.latest = true;
    std::string const latest = shown(agents, false);
    Check(latest.find("LATEST uses the last training save.") != std::string::npos && latest.find("Checking") != std::string::npos,
        "trained, LATEST can be checked: " + latest);
    std::string const best = shown(agents, true);
    Check(best.find("No BEST agent yet.") != std::string::npos && best.find("Checking") == std::string::npos,
        "BEST waits for a passing evaluation: " + best);
    agents.best = {"validation"};
    std::string const both = shown(agents, false);
    Check(both.find("BEST of the first suite that has one") != std::string::npos && both.find("Checking") != std::string::npos,
        "an export starts on BEST when there is one: " + both);
    std::error_code error;
    if (!had) fs::remove(folder / "export", error);
}

/** @brief Exercise the export workflow on the trained demo, without another training. */
void ExportPong(fs::path const& project, fs::path const& destination)
{
    editor::ExportSession job;
    editor::ExportRequest request;
    request.destination = destination;
    request.name = "paddle";
    request.prefix = "pong";
    request.source = editor::ExportSource::Best;
    request.verify = !job.Compiler().empty();
    auto const run = [&] { CheckPolicyFile(job, project, request); };
    fs::path const header = destination / "paddle.h";
    fs::path const test = destination / "paddle_test.c";
    fs::path const report = destination / "paddle_report.md";
    run();
    Check(job.Ready() && !fs::exists(header) && !fs::exists(test) && !fs::exists(report),
        "a successful preflight writes no final files: " + job.Log());
    if (request.verify) Check(job.Log().find("0 failed") != std::string::npos, "local self-test: " + job.Log());
    Check(job.Log().find("Exported ") == std::string::npos, "nothing is said to be exported before it is saved: " + job.Log());
    auto const checked = job.Log();
    std::ofstream(report) << "mine";
    job.Save();
    Check(!job.Saved() && !fs::exists(header) && !fs::exists(test) && ReadText(report) == "mine",
        "collision after preflight leaves all files alone");
    Check(job.Ready() && job.Log().find("paddle_report.md exists") != std::string::npos
            && job.Log().find("hard links") == std::string::npos,
        "a file collision names the conflicting file without blaming the disk");
    fs::remove(report);
    job.Save();
    Check(job.Saved() && ReadText(header).find("pong_act") != std::string::npos
            && ReadText(test).find("paddle.h") != std::string::npos
            && ReadText(report).find("paddle_test.c") != std::string::npos,
        "BEST saves the complete checked export: " + job.Log());
    Check(job.Log() == checked, "a successful retry keeps the test output and clears the previous save error");
    auto const before = ReadText(header);
    request.verify = false;
    request.source = editor::ExportSource::Latest;
    run();
    Check(!job.Ready() && ReadText(header) == before, "even an earlier export cannot be overwritten");
    request.name = "recent";
    run();
    Check(job.Ready(), "LATEST: " + job.Log());
    job.Cancel();
    Check(!job.Ready() && !fs::exists(destination / "recent.h"), "a cancelled export cannot be published");
    request.source = editor::ExportSource::File;
    request.policy = ppokit::schema::LoadProject(project).TrainingPolicy();
    run();
    Check(job.Ready(), "existing policy: " + job.Log());
    // Replace one byte, preserving size and modification time. The old compatibility check is invalid.
    fs::path staged;
    for (auto const& entry : fs::directory_iterator(destination))
        if (entry.is_directory() && fs::is_regular_file(entry.path() / "recent.h")) staged = entry.path() / "recent.h";
    Check(!staged.empty(), "the checked header is staged before publication");
    if (!staged.empty())
    {
        auto const stamp = fs::last_write_time(staged);
        std::fstream(staged, std::ios::in | std::ios::out | std::ios::binary).put('!');
        fs::last_write_time(staged, stamp);
        job.Save();
        Check(!job.Ready() && !job.Saved() && !fs::exists(staged)
                && !fs::exists(destination / "recent.h") && !fs::exists(destination / "recent_test.c")
                && !fs::exists(destination / "recent_report.md") && job.Log().find("changed") != std::string::npos,
            "a changed export requires a new check and publishes nothing");
    }
    request.name = "prefix";
    request.prefix = "Not valid";
    run();
    Check(!job.Ready() && job.Log().find("C identifier") != std::string::npos,
        "prefix refusal comes from the generator: " + job.Log());
    request.prefix = "pong";
    request.name = "../escape";
    run();
    Check(!job.Ready() && !fs::exists(destination.parent_path() / "escape.h"), "no path in the model name");
    request.name = "retry";
    request.policy = header;
    run();
    Check(!job.Ready() && !fs::exists(destination / "retry.h"), "a mismatched policy cannot be published");
    job.Start(PPOKIT_RUN_PROGRAM, project, request);
    job.Cancel();
    Check(!job.Ready() && !job.Busy(), "cancel while running");
}

/** @brief Slot names are reserved even when training has never published a file. */
void ManagedDestinations(fs::path const& project, fs::path const& onnx)
{
    auto guarded = schema::LoadProject(project);
    guarded.manifestName = "guarded.json";
    guarded.checkpointRoot = "run storage";
    guarded.trainingPolicy = "reserved/train.ppokit";
    guarded.trainingCheckpoint = "reserved/latest.ppokit";
    guarded.policyCheckpoint = "reserved/deployed.ppokit";
    schema::SaveProject(guarded);

    editor::ExportSession job;
    editor::ExportRequest request;
    request.action = editor::ExportAction::ImportOnnx;
    request.onnx = onnx.lexically_relative(project);
    for (auto const& path : {guarded.Checkpoints() / "best/unused.ppokit", guarded.TrainingPolicy(),
             guarded.LatestCheckpoint(), guarded.Policy()})
    {
        request.destination = path.parent_path();
        request.name = path.stem().u8string();
        job.Start(PPOKIT_RUN_PROGRAM, guarded.Manifest(), request);
        Check(!job.Busy() && !fs::exists(request.destination) && job.Log().find("reserved for project checkpoints") != std::string::npos,
            "refuse the managed destination before creating a folder: " + path.u8string());
    }

    request.destination = "run storage copy";
    request.name = "restored";
    CheckPolicyFile(job, guarded.Manifest(), request);
    Check(job.Ready(), "a sibling with the same prefix can hold a policy: " + job.Log());
    guarded.trainingPolicy = "run storage copy/restored.ppokit";
    schema::SaveProject(guarded);
    job.Save();
    Check(job.Ready() && !fs::exists(guarded.TrainingPolicy())
            && job.Log().find("reserved for project checkpoints") != std::string::npos,
        "Save rechecks the project's current checkpoint names");
    job.Cancel();
    // Creating the missing target would silently install a new training policy.
    // Some Windows configurations disallow symlink creation without elevation.
    std::error_code error;
    fs::create_symlink("missing.ppokit", guarded.TrainingPolicy(), error);
    if (!error)
    {
        request.name = "missing";
        job.Start(PPOKIT_RUN_PROGRAM, guarded.Manifest(), request);
        Check(!job.Busy() && !fs::exists(guarded.TrainingPolicy())
                && job.Log().find("broken checkpoint link") != std::string::npos,
            "a dangling training-policy symlink cannot be filled through its target");
        fs::remove(guarded.TrainingPolicy());
    }
    fs::remove(guarded.Manifest());
}

/** @brief Round trip through the same ppokit-run and temporary files as the two ONNX dialogs. */
void OnnxPong(fs::path const& project)
{
    auto const latest = schema::LoadProject(project).TrainingPolicy();
    auto const before = ReadText(latest);
    editor::ExportSession job;
    editor::ExportRequest request;
    request.action = editor::ExportAction::ExportOnnx;
    request.destination = "ONNX files";
    request.name = "paddle.onnx";
    request.prefix.clear();
    request.verify = true; // C options are ignored in both ONNX directions.
    auto const run = [&] { CheckPolicyFile(job, project, request); };
    fs::path const onnx = project / request.destination / request.name;
    run();
    Check(job.Ready() && !fs::exists(onnx), "LATEST stays private until Save: " + job.Log());
    Check(!job.Log().empty() && job.Log().find(".ppokit-export-") == std::string::npos,
        "the panel keeps the ONNX report without advertising the temporary file");
    job.Save();
    Check(job.Saved() && fs::is_regular_file(onnx) && fs::equivalent(job.OutputFile(), onnx),
        "one ONNX file, no duplicate extension: " + job.Log());
    if (!job.Saved()) return;
    auto const model = ReadText(onnx);
    ManagedDestinations(project, onnx);
    run();
    Check(!job.Ready() && ReadText(onnx) == model, "export cannot replace a model");

    request.action = editor::ExportAction::ImportOnnx;
    request.name = "restored";
    auto const policy = onnx.parent_path() / "restored.ppokit";
    run();
    Check(!job.Ready() && job.Log().find("Choose an ONNX file") != std::string::npos, "import needs an ONNX file");
    request.onnx = latest;
    run();
    Check(!job.Ready() && !fs::exists(policy), "a policy is not an ONNX model");
    Check(job.Log().find("ONNX") != std::string::npos && job.Log().find("Failed (exit") == std::string::npos
            && job.Log().find(".ppokit-export-") == std::string::npos,
        "import shows the reason without the command or private paths: " + job.Log());
    request.onnx = request.destination / onnx.filename();
    run();
    Check(job.Ready() && !fs::exists(policy), "project-relative ONNX input: " + job.Log());
    job.Cancel();
    job.Save();
    Check(!job.Saved() && !fs::exists(policy), "cancel discards an import");
    run();
    std::ofstream(policy) << "mine";
    job.Save();
    Check(job.Ready() && ReadText(policy) == "mine", "import refuses a late name collision");
    fs::remove(policy);
    job.Save();
    Check(job.Saved() && !before.empty() && ReadText(policy) == before
            && ReadText(latest) == before && ReadText(onnx) == model,
        "retry restores the original policy bytes and leaves both inputs untouched: " + job.Log());
    request.action = editor::ExportAction::ExportOnnx;
    request.source = editor::ExportSource::File;
    request.policy = policy;
    run();
    Check(job.Ready(), "the imported policy can be exported again: " + job.Log());
    job.Cancel();
    request.source = editor::ExportSource::Best;
    run();
    Check(job.Ready(), "BEST to ONNX: " + job.Log());
    job.Cancel();
    for (auto const& entry : fs::directory_iterator(onnx.parent_path()))
        Check(entry.path() == policy || entry.path() == onnx, "no temporary files or C companions left behind");
    // A real project name can contain the same letters as a staging folder.
    request.action = editor::ExportAction::ExportC99;
    request.prefix = "pong";
    request.verify = false;
    job.Start(PPOKIT_RUN_PROGRAM, project / "missing.ppokit-export-example", request);
    Check(job.Log().find("missing.ppokit-export-example") != std::string::npos,
        "ONNX diagnostics do not filter later C99 errors in the same session");
}

/** @brief Exercise the default paths, typed input and explicit Play selection in the actual modals. */
void OnnxDialogs(studio::StudioApp& app, fs::path const& project)
{
    if (!app.Project() || !app.Project()->Evaluation()) return;
    Frame(app);
    Frame(app);
    auto const convert = [&](ImVec2 button, char const* title, char const* input, fs::path const& output,
                             char const* folder = nullptr) {
        Click(app, button);
        Frame(app);
        auto* dialog = ImGui::FindWindowByName(title);
        if (!dialog || !dialog->Active) return false;
        auto const activate = [&](char const* label) {
            bool const field = label[0] == '#' || std::string(label) == "Use last export";
            ImGui::ActivateItemByID((field ? FieldsOf(dialog) : dialog)->GetID(label));
            Frame(app);
        };
        std::string text;
        Frame(app, &text);
        ImVec2 const place = dialog->Pos;
        ImVec2 const size = dialog->Size;
        Check(text.find("[ Check compatibility ]") != std::string::npos && text.find("Save file") == std::string::npos
                && text.find("Open folder") == std::string::npos,
            std::string(title) + " first offers the check only: " + text);
        if (input)
        {
            activate("##onnx");
            ImGui::GetIO().AddInputCharactersUTF8(input);
            Frame(app);
            activate("Use last export");
        }
        if (folder)
        {
            activate("##destination");
            ImGui::GetIO().AddInputCharactersUTF8(folder);
            Frame(app);
        }
        activate("Check compatibility");
        auto const limit = std::chrono::steady_clock::now() + std::chrono::seconds(15);
        while (!fs::is_regular_file(output) && std::chrono::steady_clock::now() < limit)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            activate("Save file");
        }
        if (!fs::is_regular_file(output)) return false;
        Frame(app);
        Frame(app, &text);
        Check(text.find("Saved the ") != std::string::npos && text.find("[ Open folder ]") != std::string::npos
                && text.find("Check compatibility") == std::string::npos && text.find("Save file") == std::string::npos,
            std::string(title) + " says that it is saved, and offers what comes next: " + text);
        Check(dialog->Pos.y == place.y && dialog->Size.y == size.y, std::string(title) + " keeps its place from the check to the save: "
                + std::to_string(size.y) + " then " + std::to_string(dialog->Size.y));
        if (input)
        {
            Check(app.Project()->Launching().inference.role.empty(), "import alone leaves Play unchanged");
            activate("Use for Play");
        }
        activate("Close");
        Frame(app);
        return !dialog->Active && !app.Project()->Unsaved();
    };
    auto const first = project / "export/agent.onnx";
    Check(convert(ExportFormats(app).exportOnnx, "Export ONNX", nullptr, first),
        "Export ONNX saves the default model");
    // The model exported is the one the button names: an ONNX file holds its policy byte for byte.
    auto const best = eval::ReadBest(app.Project()->Project().Checkpoints(), "pong_validation");
    std::string const bestPolicy = best ? ReadText(best->policy) : std::string();
    Check(!bestPolicy.empty() && ReadText(first).find(bestPolicy) != std::string::npos,
        "the default model is the BEST");
    auto const shown = [&app] {
        std::string text;
        Frame(app, &text);
        return text;
    };
    auto const choose = [&](bool latest) {
        Click(app, app.Project()->Evaluation()->LastHotspots().exportArrow);
        Frame(app);
        auto const spots = app.Project()->Evaluation()->LastHotspots();
        Click(app, latest ? spots.exportLatest : spots.exportBest);
        Frame(app);
    };
    Check(shown().find("[ Export BEST ]") != std::string::npos, "the button says so: " + shown());
    // The demo ends on its BEST: LATEST becomes another policy, with one weight changed, as if saved without a generation.
    fs::path const latest = app.Project()->Project().TrainingPolicy();
    fs::path const generation = project / "checkpoints" / "generation.json";
    fs::path const aside = project / "checkpoints" / "generation.aside";
    std::string const latestBefore = ReadText(latest);
    std::string latestPolicy = latestBefore;
    std::size_t const digit = latestPolicy.find_last_of("0123456789");
    latestPolicy[digit] = latestPolicy[digit] == '1' ? '2' : '1';
    fs::rename(generation, aside);
    std::ofstream(latest, std::ios::binary) << latestPolicy;
    choose(true);
    Check(shown().find("[ Export LATEST ]") != std::string::npos, "the button follows the choice of its arrow: " + shown());
    auto const chosen = project / "export/chosen";
    Check(convert(ExportFormats(app).exportOnnx, "Export ONNX", nullptr, chosen / "agent_2.onnx", "export/chosen")
            && ReadText(chosen / "agent_2.onnx").find(latestPolicy) != std::string::npos,
        "and LATEST is what the file holds");
    std::ofstream(latest, std::ios::binary) << latestBefore;
    fs::rename(aside, generation);
    choose(false);
    Check(shown().find("[ Export BEST ]") != std::string::npos, "back to BEST: " + shown());
    auto const policy = project / "import/agent.ppokit";
    Check(convert(ImportItem(app), "Import ONNX", "missing.onnx", policy),
        "Use last export replaces the typed path with the saved model and imports it");
    auto const& settings = app.Project()->Launching();
    auto const args = settings.Arguments(schema::ProjectCommand::Inference, {"play"});
    Check(args.size() == 3 && args[1] == "--policy" && fs::equivalent(fs::u8path(args[2]), policy)
            && settings.evaluation.role.empty() && !app.Project()->Running(),
        "Use for Play selects the imported policy without starting a run or changing evaluation");
    auto const second = project / "export/agent_2.onnx";
    auto const model = ReadText(first);
    std::ofstream(first) << "mine";
    Check(convert(ExportFormats(app).exportOnnx, "Export ONNX", nullptr, second)
            && ReadText(first) == "mine" && ReadText(second) == model,
        "a second export proposes a free name and keeps the existing file");
    fs::path const home = project.parent_path() / "home";
    fs::create_directories(home);
#if defined(_WIN32)
    _wputenv_s(L"USERPROFILE", home.c_str());
#else
    ::setenv("HOME", home.c_str(), 1);
#endif
    Check(convert(ExportFormats(app).exportOnnx, "Export ONNX", nullptr, home / "models/agent_3.onnx", "~/models")
            && !fs::exists(project / "~"),
        "a destination typed with ~ is in the home folder");
}

/** @brief A Stop during the training is obeyed: the best agent does not start playing. */
void StopStaysStopped(studio::StudioApp& app)
{
    Check(app.StartDemo(), "the demo starts again");
    app.Project()->RequestStop();
    Check(Until(app, [&] { return !app.Project()->Running(); }), "Stop ends the training");
    Frame(app);
    Check(!app.Project()->Running() && !app.Project()->LoadedModel(), "a stopped demo does not go on with a game");
}

/** @brief A Stop once the training has ended, before the window noticed it, is obeyed too: the click is not lost. */
void StopAtTheEndStaysStopped(studio::StudioApp& app)
{
    Check(app.StartDemo(), "the demo starts once more");
    // No frame is drawn: the window does not know yet that the training is over.
    auto const limit = std::chrono::steady_clock::now() + std::chrono::minutes(2);
    while (app.Project()->Running() && std::chrono::steady_clock::now() < limit) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    Check(!app.Project()->Running(), "the training ends by itself");
    app.Project()->RequestStop();
    Frame(app);
    Frame(app);
    Check(!app.Project()->Running() && !app.Project()->LoadedModel(), "a Stop at the very end starts no game: " + app.Project()->Status());
    app.Project()->RequestStop();
    Check(Until(app, [&] { return !app.Project()->Running(); }), "and nothing is left running");
}

/** @brief A project that names no pace plays at the speed of the game, until Stop, since it has a visualiser. */
void PlaysToBeWatched(studio::StudioApp& app, fs::path const& folder)
{
    schema::Project project = schema::LoadProject(folder);
    project.program.inference = schema::ProjectCommandLine{{}, {"play", "--project", "{project}"}};
    schema::SaveProject(project);
    Check(app.OpenProject(folder) && app.Project()->Launch(schema::ProjectCommand::Inference), "Play starts");
    Check(ConsoleHas(app, "--realtime --episodes 1000"), "Play lasts long enough to be watched");
    app.Project()->RequestStop();
    Check(Until(app, [&] { return !app.Project()->Running(); }), "and Stop ends it");
}

/** @brief Everything under `folder`: each path from it and, for a file, its bytes. */
std::map<std::string, std::string> Snapshot(fs::path const& folder)
{
    std::map<std::string, std::string> entries;
    if (fs::is_regular_file(folder))
    {
        entries["."] = "file " + ReadText(folder);
        return entries;
    }
    for (fs::directory_entry const& entry : fs::recursive_directory_iterator(folder))
    {
        entries[entry.path().lexically_relative(folder).generic_u8string()] =
            entry.is_regular_file() ? "file " + ReadText(entry.path()) : std::string("folder");
    }
    return entries;
}

/** @brief A project of the user that happens to be called pong_demo, as Create writes one. */
void WriteOtherProject(fs::path const& folder, char const* environment = "pong_demo_environment", char const* more = "")
{
    fs::create_directories(folder / "eval");
    std::ofstream(folder / "project.json", std::ios::binary) << R"({
  "schema": "ppokit.project/1",
  "name": "pong_demo",
  "controlProtocol": "udp/1",
  "program": {
    "executable": "ppokit-run",
    "train": ["train", "--project", "{project}", "--updates", "300"],
    "evaluate": ["eval", "--project", "{project}"],
    "inference": ["play", "--project", "{project}"]
  },
  "libraries": {
    "environment": ")" << environment << R"(",
    "network": "ppokit_graph_network"
  })" << more << "\n}\n";
    for (char const* file : {"task.json", "network.json", "training.json", "eval/smoke.json", "pong_demo_environment.cpp"})
    {
        std::ofstream(folder / file, std::ios::binary) << "the user's " << file << '\n';
    }
}

/**
 * @brief A folder named pong_demo that is not the demo is never written in, the lock of a
 *        training included: the demo goes beside it, and comes back to the same place.
 */
void OtherFoldersAreLeftAlone(fs::path const& root)
{
    studio::PongLibraries const libraries = *studio::FindPongLibraries(root / "nowhere", Programs());
    // The task of a genuine demo, for a folder that holds only a part of one.
    std::string const pongTask = ReadText(root / "projects" / studio::PongDemoName / "task.json");
    struct Case
    {
        char const* name;
        std::function<void(fs::path const&)> write;
    };
    std::vector<Case> const cases{
        {"another project", [](fs::path const& folder) { WriteOtherProject(folder); }},
        {"the Pong example copied by hand", [](fs::path const& folder) {
             WriteOtherProject(folder, "pong_environment", ",\n  \"externalCurriculum\": \"curriculum.json\"");
         }},
        {"a project.json that does not read", [](fs::path const& folder) {
             WriteOtherProject(folder);
             std::ofstream(folder / "project.json", std::ios::binary) << "not a project";
         }},
        {"a folder without project.json", [](fs::path const& folder) {
             fs::create_directories(folder / "checkpoints");
             std::ofstream(folder / "task.json", std::ios::binary) << "half written";
         }},
        {"a file", [](fs::path const& folder) { std::ofstream(folder, std::ios::binary) << "not a folder"; }},
    };
    for (Case const& other : cases)
    {
        std::string const name = other.name;
        fs::path const projects = root / "others" / name;
        fs::path const taken = projects / studio::PongDemoName;
        fs::path const beside = projects / "pong_demo_2";
        fs::create_directories(projects);
        other.write(taken);
        auto const before = Snapshot(taken);
        studio::PongDemo const demo = studio::PreparePongDemo(projects, libraries);
        Check(demo.folder == beside && demo.avoided == taken && !demo.busy, name + ": the demo goes beside it");
        Check(Snapshot(taken) == before, name + ": its paths and bytes are unchanged");
        Check(fs::exists(beside / "project.json") && schema::LoadProject(beside).name == "pong_demo_2",
            name + ": the demo is a whole project, named after its folder");
        Check(ReadText(beside / "about-this-demo.txt").find("Pong demo of PPOStudio") != std::string::npos,
            name + ": and it has the note that says what the folder is");
        studio::PongDemo const again = studio::PreparePongDemo(projects, libraries);
        Check(again.folder == beside && again.avoided.empty() && !fs::exists(projects / "pong_demo_3")
                && Snapshot(taken) == before,
            name + ": the next click finds the same demo again, with nothing more to say");
    }
    {
        // The user moves their project away and gives its name back to the demo: still the demo.
        fs::path const projects = root / "others" / "another project";
        fs::rename(projects / studio::PongDemoName, projects / "my_project");
        fs::rename(projects / "pong_demo_2", projects / studio::PongDemoName);
        studio::PongDemo const renamed = studio::PreparePongDemo(projects, libraries);
        Check(renamed.folder == projects / studio::PongDemoName && renamed.avoided.empty()
                && !fs::exists(projects / "pong_demo_2"),
            "a demo created as pong_demo_2 is still the demo once renamed pong_demo");
    }
    {
        // A first click that failed half way (a full disk): the next one completes the same folder.
        fs::path const projects = root / "others" / "half written";
        fs::path const folder = projects / studio::PongDemoName;
        fs::create_directories(folder / "checkpoints");
        std::ofstream(folder / "about-this-demo.txt", std::ios::binary) << "The Pong demo of PPOStudio.";
        std::ofstream(folder / "task.json", std::ios::binary) << pongTask;
        studio::PongDemo const completed = studio::PreparePongDemo(projects, libraries);
        Check(completed.folder == folder && completed.avoided.empty() && fs::exists(folder / "project.json")
                && !fs::exists(projects / "pong_demo_2"),
            "a demo left half written is completed where it is");
    }
    {
        // The other project trains in another window: its lock is neither taken nor waited for.
        fs::path const projects = root / "others" / "training";
        fs::path const taken = projects / studio::PongDemoName;
        WriteOtherProject(taken);
        fs::create_directories(taken / "checkpoints");
        runtime::WriterLock const training({taken / "checkpoints" / "generation.json"});
        auto const before = Snapshot(taken);
        studio::PongDemo const demo = studio::PreparePongDemo(projects, libraries);
        Check(demo.folder == projects / "pong_demo_2" && !demo.busy && Snapshot(taken) == before,
            "another project that trains is left alone, and the demo is not said busy");
        // Both names taken: the third.
        std::ofstream(projects / "pong_demo_2" / "project.json", std::ios::binary) << "not the demo any more";
        studio::PongDemo const third = studio::PreparePongDemo(projects, libraries);
        Check(third.folder == projects / "pong_demo_3" && third.avoided == taken, "two names taken: the demo takes the third");
    }
    {
        fs::path const projects = root / "others" / "free";
        fs::create_directories(projects / studio::PongDemoName);
        studio::PongDemo const demo = studio::PreparePongDemo(projects, libraries);
        Check(demo.folder == projects / studio::PongDemoName && demo.avoided.empty(), "an empty folder of the name is used");
        // A copy of the demo under another name is the user's: with the demo deleted, as its
        // note says to get the original back, the next click writes the original, not in the copy.
        fs::copy(projects / studio::PongDemoName, projects / "pong_demo_2", fs::copy_options::recursive);
        std::ofstream(projects / "pong_demo_2" / "network.json", std::ios::binary) << "the user's network";
        fs::remove_all(projects / studio::PongDemoName);
        auto const copy = Snapshot(projects / "pong_demo_2");
        studio::PongDemo const original = studio::PreparePongDemo(projects, libraries);
        Check(original.folder == projects / studio::PongDemoName && original.avoided.empty()
                && fs::exists(original.folder / "project.json") && Snapshot(projects / "pong_demo_2") == copy,
            "a copy of the demo under another name is left alone, and the original comes back");
    }
    {
        // One click with the name taken: the training runs beside the project, never in it.
        fs::path const projects = root / "others" / "click";
        fs::path const taken = projects / studio::PongDemoName;
        WriteOtherProject(taken);
        auto const before = Snapshot(taken);
        studio::StudioApp app(root / "recent.txt", Programs(), {projects, root / "nowhere"});
        Frame(app);
        Frame(app);
        Click(app, app.Start().LastHotspots().demo);
        Frame(app);
        Check(app.Project() != nullptr && app.Project()->Project().root == projects / "pong_demo_2" && app.Project()->Running(),
            "one click with the name taken trains the demo beside the project");
        if (app.Project() != nullptr)
        {
            Check(app.Project()->Status() == "Learning from zero. The demo is in pong_demo_2: your pong_demo is untouched.",
                "and says where the demo is: " + app.Project()->Status());
            app.Project()->RequestStop();
            Check(Until(app, [&] { return !app.Project()->Running(); }), "Stop ends that training");
            // The next click finds the demo where it is: there is nothing new to say.
            Check(app.StartDemo() && app.Project()->Project().root == projects / "pong_demo_2"
                    && app.Project()->Status() == "Learning from zero.",
                "the next click trains the same demo and says no more: " + app.Project()->Status());
            Check(Until(app, [&] { return app.Project()->LoadedModel().has_value() || !app.Project()->Running(); }),
                "it learns");
            app.Project()->RequestStop();
            Check(Until(app, [&] { return !app.Project()->Running(); }), "Stop ends it");
        }
        Check(Snapshot(taken) == before, "the project of the user has the same paths and bytes after the trainings");
    }
}

int Run(fs::path const& root)
{
    fs::path const projects = root / "projects";
    fs::path const folder = projects / studio::PongDemoName;
    {
        studio::StudioApp without(root / "recent.txt", {PPOKIT_RUN_PROGRAM}, {projects, root / "nowhere"});
        Frame(without);
        Frame(without);
        Check(without.Start().LastHotspots().demo.x < 0.F && !without.StartDemo(),
            "a studio built without Pong offers no demo");
        Check(!fs::exists(projects), "and it writes nothing");
    }
    {
        studio::StudioApp app(root / "recent.txt", Programs(), {projects, root / "nowhere"});
        LearnsThenPlays(app, folder, "first click");
        OpenExport(app);
        NothingToExport(folder);
        ExportPong(folder, root / "export C99");
        OnnxPong(folder);
        OnnxDialogs(app, folder);
    }
    {
        // An installed studio: the libraries are in the Pong example, and no registry names them.
        fs::path const installed = root / "installed";
        fs::create_directories(installed);
        for (char const* library : {PPOKIT_GRAPH_NETWORK, PPOKIT_PONG_ENVIRONMENT, PPOKIT_PONG_VISUALISER})
        {
            fs::copy_file(library, installed / fs::path(library).filename());
        }
        // A demo written before the note existed is the demo all the same.
        fs::remove(folder / "about-this-demo.txt");
        // What the user changed stays; what is missing, or older than the studio, comes back.
        std::string const changed = ReadText(folder / "training.json") + "\n";
        std::ofstream(folder / "training.json", std::ios::binary) << changed;
        fs::remove(folder / "network.json");
        fs::path const environment = folder / fs::path(PPOKIT_PONG_ENVIRONMENT).filename();
        std::ofstream(environment, std::ios::binary) << "an older library";
        std::ofstream(folder / "task.json", std::ios::binary) << "a task the user changed";
        studio::StudioApp app(root / "recent.txt", {PPOKIT_RUN_PROGRAM}, {projects, installed});
        LearnsThenPlays(app, folder, "second click");
        Check(ReadText(folder / "training.json") == changed, "the settings the user changed are kept");
        Check(fs::file_size(environment) == fs::file_size(PPOKIT_PONG_ENVIRONMENT), "an older library is replaced");
        Check(ReadText(folder / "task.json.before-update") == "a task the user changed",
            "the task that goes with the library follows, and the user's is kept beside it");
        Check(fs::exists(folder / "checkpoints" / "archive"), "the former training is archived, not lost");
        Check(!fs::exists(projects / "pong_demo_2") && fs::exists(folder / "about-this-demo.txt"),
            "a demo the user changed is still the demo: no second folder, and it gets its note");
        StopStaysStopped(app);
        StopAtTheEndStaysStopped(app);
        PlaysToBeWatched(app, folder);
    }
    {
        // Held as a training of another window holds it. Each lock belongs to its own open file.
        runtime::WriterLock const other({folder / "checkpoints" / "generation.json"});
        studio::StudioApp app(root / "recent.txt", Programs(), {projects, root / "nowhere"});
        Check(!app.StartDemo() && app.Project() != nullptr && !app.Project()->Running()
                && app.Project()->Status() == "Already training in another window.",
            "a demo that trains in another window is opened, and nothing starts");
        Check(app.Project() != nullptr && app.Project()->Project().root == folder && !fs::exists(projects / "pong_demo_2"),
            "it is the same demo, not a second one");
    }
    OtherFoldersAreLeftAlone(root);
    {
        // A file where the folder should be: refused on every system, by any user.
        std::ofstream(root / "blocked") << "not a folder";
        studio::StudioApp app(root / "recent.txt", Programs(), {root / "blocked", root / "nowhere"});
        std::string reason;
        try
        {
            studio::PreparePongDemo(root / "blocked", *studio::FindPongLibraries(root / "nowhere", Programs()));
        }
        catch (std::exception const& error)
        {
            reason = error.what();
        }
        Check(reason.rfind("The demo cannot be written in ", 0) == 0 && reason.find("blocked") != std::string::npos,
            "a folder that cannot be written is named: " + reason);
        Check(!app.StartDemo() && app.Project() == nullptr, "and the start screen stays");
    }
    return failures;
}

} // namespace

int main()
{
    ImGui::CreateContext();
    ImPlot::CreateContext();
    ImNodes::CreateContext();
    studio::ApplyStudioTheme();
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(1366.F, 768.F);
    io.DeltaTime = 1.F / 60.F;
    io.IniFilename = nullptr;
    unsigned char* pixels = nullptr;
    int width = 0;
    int height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
    // Letters outside every western code page, as in the home folder of some users.
    fs::path const root = fs::temp_directory_path() / fs::u8path(u8"ppokit_pong_demo_tests \u00e9\u65e5\u672c");
    std::error_code ignored;
    fs::remove_all(root, ignored);
    fs::create_directories(root);
    try
    {
        if (Run(root) != 0)
        {
            std::cerr << failures << " Pong demo check(s) failed\n";
            return 1;
        }
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: unexpected exception: " << error.what() << '\n';
        return 1;
    }
    fs::remove_all(root, ignored);
    std::cout << "Pong demo checks passed\n";
    return 0;
}
