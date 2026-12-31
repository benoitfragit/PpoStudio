// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "export_panel.hpp"

#include "file_dialogs.hpp"
#include "launch_settings.hpp"
#include "open_file.hpp"
#include "page_keys.hpp"
#include "studio_icons.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/recent_projects.hpp"

#include <imgui.h>

#include <algorithm>
#include <exception>
#include <utility>

namespace ppokit::studio {
namespace {
namespace fs = std::filesystem;
using Action = editor::ExportAction;

void Field(char const* id, std::string& value, bool browse = false)
{
    ImGui::SetNextItemWidth(browse ? -ImGui::GetFrameHeight() - ImGui::GetStyle().ItemSpacing.x * 2.F : -1.F);
    value.resize(std::max<std::size_t>(value.size() + 1, 4096));
    ImGui::InputText(id, value.data(), value.size());
    value.resize(std::char_traits<char>::length(value.c_str()));
}

void NextButton(char const* label)
{
    ContinueLine(ImGui::CalcTextSize(label).x + ImGui::GetStyle().FramePadding.x * 2.F);
}

// A suggestion only. The session still checks the chosen path at Check and at Save.
std::string FreeOnnxName(fs::path const& folder, Action action)
{
    auto const extension = action == Action::ImportOnnx ? ".ppokit" : ".onnx";
    for (std::size_t index = 1; ; ++index)
    {
        std::string const name = index == 1 ? "agent" : "agent_" + std::to_string(index);
        std::error_code error;
        auto const status = fs::symlink_status(folder / (name + extension), error);
        if (error || status.type() == fs::file_type::not_found) return name;
    }
}

} // namespace

ExportPanel::ExportPanel(schema::Project const& project, std::vector<fs::path> const& programs, Action action,
    std::optional<editor::TrainedAgents> agents)
    : root_(fs::absolute(project.root)), project_(project.manifestName.empty() ? root_ : project.Manifest()),
      agents_(std::move(agents)),
      destination_((root_ / (action == Action::ImportOnnx ? "import" : "export")).u8string())
{
    request_.action = action;
    if (action != Action::ExportC99) request_.name = FreeOnnxName(fs::u8path(destination_), action);
    // Use the runner beside Studio or registered by its build, even for projects with a custom Train command.
#ifdef _WIN32
    constexpr char Runner[] = "ppokit-run.exe";
#else
    constexpr char Runner[] = "ppokit-run";
#endif
    for (auto const& program : programs)
        if (program.filename() == Runner)
        {
            runner_ = program;
            break;
        }
}

std::string ExportPanel::Missing() const
{
    if (request_.action == Action::ImportOnnx || !agents_ || source_ == 2) return {};
    if (!agents_->latest && agents_->best.empty()) return editor::TrainFirstHelp;
    if (source_ == 0) return agents_->latest ? "" : editor::TrainFirstHelp;
    return agents_->best.empty() ? "No BEST agent yet." : "";
}

void ExportPanel::Source(fs::path const& lastOnnxExport)
{
    bool const importing = request_.action == Action::ImportOnnx;
    bool useLast = false;
    if (importing)
    {
        ImGui::TextUnformatted("ONNX model (.onnx)");
        if (!lastOnnxExport.empty())
        {
            NextButton("Use last export");
            useLast = ImGui::Button("Use last export");
            ItemTooltip(lastOnnxExport.u8string().c_str());
        }
    }
    else
    {
        constexpr char const* Choices[] = {"LATEST", "BEST", "Policy file"};
        ImGui::TextUnformatted("Trained actor (saved project files only)");
        ImGui::SetNextItemWidth(-1.F);
        ImGui::Combo("##source", &source_, Choices, 3);
    }
    if (importing || source_ == 2)
    {
        bool const browse = NativeDialogsAvailable();
        Field(importing ? "##onnx" : "##policy", input_, browse);
        // Override any final edit committed when the field lost focus.
        if (useLast) input_ = lastOnnxExport.u8string();
        if (browse)
        {
            ImGui::SameLine();
            if (IconButton("choose-policy", StudioIcon::Open, importing ? "Choose an ONNX file" : "Choose a policy file"))
                if (auto file = importing ? PickOnnx(root_) : PickPolicy(root_)) input_ = file->u8string();
        }
        MutedWrapped("Use an absolute path or a path relative to the project.");
    }
    else if (auto const missing = Missing(); !missing.empty()) StatusLine(editor::Health::Watch, missing.c_str());
    else if (source_ == 1) MutedWrapped("BEST uses the first saved suite with a best agent, in file name order.");
    else MutedWrapped("LATEST uses the last training save.");
}

void ExportPanel::Form(fs::path const& lastOnnxExport)
{
    Source(lastOnnxExport);
    bool const browse = NativeDialogsAvailable();
    bool const importing = request_.action == Action::ImportOnnx;
    ImGui::TextUnformatted("Destination folder");
    Field("##destination", destination_, browse);
    if (browse)
    {
        ImGui::SameLine();
        if (IconButton("choose-folder", StudioIcon::Open, "Choose a destination"))
            if (auto folder = PickFolder(root_, importing ? L"Where to save the policy" : L"Where to save the exported actor"))
                destination_ = folder->u8string();
    }
    if (request_.action != Action::ExportC99)
    {
        ImGui::TextUnformatted(importing ? "Policy file name (.ppokit)" : "Model file name (.onnx)");
        Field("##name", request_.name);
        MutedWrapped(importing ? "Use this policy for Play and Evaluate. It cannot resume training. "
                                 "Without a checkpoint, Train starts from scratch. LATEST and BEST stay unchanged."
                               : "Export the actor for inference. Training state stays in the project.");
        return;
    }
    ImGui::TextUnformatted("File name without .h");
    Field("##name", request_.name);
    ImGui::TextWrapped("C prefix in lowercase (policy gives policy_act)");
    Field("##prefix", request_.prefix);
    if (job_.Compiler().empty()) MutedWrapped("No C compiler found on PATH. You can run the test later.");
    else
    {
        ImGui::Checkbox("Compile and run the generated test locally", &request_.verify);
        if (request_.verify) MutedWrapped(job_.Compiler().u8string().c_str());
    }
}

void ExportPanel::Check()
{
    problem_.clear();
    try
    {
        request_.source = static_cast<editor::ExportSource>(source_);
        request_.destination = editor::TypedPath(destination_);
        if (request_.action == Action::ImportOnnx) request_.onnx = editor::TypedPath(input_);
        else request_.policy = editor::TypedPath(input_);
        job_.Start(runner_, project_, request_);
    }
    catch (std::exception const& error) { problem_ = error.what(); }
}

void ExportPanel::Result(LaunchSettings* settings)
{
    if (request_.action == Action::ExportC99)
    {
        if (problem_.empty())
            StatusLine(editor::Health::Good, job_.Saved() ? "Saved all three files." : "Compatible. Ready to save.");
        if (job_.Log().find("Warning: this test replays no decision") != std::string::npos)
            StatusLine(editor::Health::Watch, "The test checks invalid inputs only. No decisions were compared.");
        else if (request_.verify) MutedWrapped("Local test passed. See the decision count below.");
        ImGui::TextWrapped("%s", job_.Destination().u8string().c_str());
        CopyLink("Copy folder path", job_.Destination().u8string());
        auto const& name = request_.name;
        ImGui::TextWrapped("%s.h, %s_test.c, %s_report.md", name.c_str(), name.c_str(), name.c_str());
        return;
    }
    bool const importing = request_.action == Action::ImportOnnx;
    auto const output = job_.OutputFile().u8string();
    if (problem_.empty())
    {
        auto const saved = importing ? "Saved the PPOKit policy." : "Saved the ONNX model.";
        StatusLine(editor::Health::Good, job_.Saved() ? saved : "Compatible. Ready to save.");
    }
    ImGui::TextWrapped("%s", output.c_str());
    CopyLink("Copy file path", output);
    if (!importing || !job_.Saved() || !settings) return;
    auto& play = settings->inference;
    if (output.size() >= play.customFile.size())
    {
        MutedWrapped("The path is too long for Play. Move the policy to a shorter path.");
        return;
    }
    if (play.role != "CUSTOM" || output != play.customFile.data())
    {
        if (ImGui::Button("Use for Play"))
        {
            play.role = "CUSTOM";
            std::copy_n(output.c_str(), output.size() + 1, play.customFile.begin());
        }
        ItemTooltip("Select this policy for Play in this window. Change it in Launch settings.");
    }
    else StatusLine(editor::Health::Good, "Selected for Play in this window. Change it in Launch settings.");
}

bool ExportPanel::Draw(LaunchSettings* settings, fs::path& lastOnnxExport)
{
    bool const c99 = request_.action == Action::ExportC99;
    auto const title = c99 ? "Export C99" : (request_.action == Action::ImportOnnx ? "Import ONNX" : "Export ONNX");
    if (opening_)
    {
        ImGui::OpenPopup(title);
        opening_ = false;
    }
    auto const size = ImGui::GetIO().DisplaySize;
    float const em = ImGui::GetFontSize();
    ImGui::SetNextWindowSize({std::min(size.x * .92F, 36.F * em), std::min(size.y * .90F, 33.F * em)});
    if (!ImGui::BeginPopupModal(title, nullptr, ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoSavedSettings))
        return false;

    // Escape in a field gives its text back, and does not leave the panel with what was typed in the others.
    bool const typing = ImGui::GetIO().WantTextInput;
    job_.Poll();
    bool const editing = !job_.Ready() && !job_.Saved() && !job_.Busy();
    if (editing) Form(lastOnnxExport);
    else if (job_.Busy())
        MutedWrapped(c99 ? "Checking the saved project and generating the C files..."
                         : "Checking the ONNX model against the saved project...");
    else Result(settings);
    ImGui::Separator();
    if (editing)
    {
        ImGui::BeginDisabled(!Missing().empty());
        if (AccentButton("Check compatibility")) Check();
        ImGui::EndDisabled();
    }
    else if (job_.Ready())
    {
        if (AccentButton(c99 ? "Save files" : "Save file"))
        {
            job_.Save();
            if (job_.Saved() && request_.action == Action::ExportOnnx) lastOnnxExport = job_.OutputFile();
            problem_.clear();
            if (job_.Ready()) problem_ = "Save failed. Resolve the issue below and retry, or choose Edit.";
        }
        NextButton("Edit");
        if (ImGui::Button("Edit"))
        {
            job_.Cancel();
            problem_.clear();
        }
    }
    else if (job_.Saved())
    {
        if (ImGui::Button("Open folder") && !OpenWithDefaultProgram(job_.Destination()))
            problem_ = "Could not open this folder. Copy the path above.";
    }
    if (editing || !job_.Busy()) NextButton("Cancel");
    bool const close = ImGui::Button(job_.Saved() ? "Close" : "Cancel") || (!typing && CancelPressed());
    if (close) ImGui::CloseCurrentPopup();
    if (!problem_.empty()) StatusLine(editor::Health::Problem, problem_.c_str());
    if (!job_.Log().empty())
    {
        if (editing && !job_.Busy() && problem_.empty()) StatusLine(editor::Health::Problem, "Check failed. Adjust the settings and retry.");
        ImGui::TextWrapped("%s", job_.Log().c_str());
    }
    ImGui::EndPopup();
    return !close;
}

} // namespace ppokit::studio
