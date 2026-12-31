// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The studio on a copy of the reach project, headless: every section draws, the
 *        Overview says where the project stands (and nothing before a first training), the
 *        menu opens the sections, Train / Evaluate / Play start the real program
 *        and its console arrives, Stop ends training cleanly, changes are saved before a
 *        launch, a missing program is explained, a project that is not built yet shows the
 *        lines to copy, a project run by its own program keeps its settings, a new project is
 *        created and opened.
 */
#include "studio_app.hpp"
#include "launch_settings.hpp"
#include "studio_theme.hpp"
#include "task_header.hpp"
#include "view_layout.hpp"

#include "ppokit/artifacts/artifact.hpp"
#include "ppokit/editor/recent_projects.hpp"
#include "ppokit/editor/tune_document.hpp"
#include "ppokit/live/datagram.hpp"
#include "ppokit/runtime/curriculum.hpp"
#include "ppokit/runtime/run_log.hpp"
#include "ppokit/runtime/writer_lock.hpp"
#include "ppokit/schema/project.hpp"

#include <imgui.h>
#include <imgui_internal.h>
#include <imnodes.h>
#include <implot.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <map>
#include <sstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

/** @brief A JSON file, its keys in the order of the file. */
nlohmann::ordered_json ReadOrderedJson(std::filesystem::path const& path)
{
    std::ifstream stream(path);
    return nlohmann::ordered_json::parse(stream);
}

void WriteOrderedJson(std::filesystem::path const& path, nlohmann::ordered_json const& json)
{
    std::ofstream(path) << json.dump(2) << '\n';
}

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

template<typename View>
void Frame(View& view, std::string* renderedText = nullptr)
{
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(0.F, 0.F));
    ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
    ImGui::Begin("studio", nullptr, ImGuiWindowFlags_NoDecoration);
    if (renderedText) ImGui::LogToBuffer(2);
    view.Draw();
    if (renderedText)
    {
        *renderedText = ImGui::GetCurrentContext()->LogBuffer.c_str();
        // ImGui ends its lines as the system does: the checks read them the same everywhere.
        renderedText->erase(std::remove(renderedText->begin(), renderedText->end(), '\r'), renderedText->end());
        ImGui::LogFinish();
    }
    ImGui::End();
    ImGui::Render();
}

/** @brief A left click at `point`: press in one frame, release in the next. */
template<typename View>
void Click(View& view, ImVec2 point)
{
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(point.x, point.y);
    Frame(view);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    Frame(view);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    Frame(view);
    io.AddMousePosEvent(-1.F, -1.F);
    Frame(view);
}

/** @brief Opens a page as a user does: its menu entry, then its tab when the entry opened another page. */
void OpenPage(studio::ProjectWindow& window, studio::ProjectWindow::Section section)
{
    Click(window, window.NavigationEntryCenter(section));
    if (window.Shown() != section) Click(window, window.NavigationEntryCenter(section));
}

bool ConsoleHas(studio::ProjectWindow const& window, std::string const& part)
{
    for (std::string const& line : window.ConsoleLines())
    {
        if (line.find(part) != std::string::npos)
        {
            return true;
        }
    }
    return false;
}

/** @brief Joins the process console for an actionable integration-test failure. */
std::string ConsoleText(studio::ProjectWindow const& window)
{
    std::string text;
    for (std::string const& line : window.ConsoleLines())
    {
        if (!text.empty()) text += '\n';
        text += line;
    }
    return text;
}

/** @brief Returns the common runner used by Studio integration tests. */
std::filesystem::path RunnerProgram()
{
    char const* const overrideProgram = std::getenv("PPOKIT_STUDIO_TEST_RUNNER");
    return overrideProgram != nullptr && overrideProgram[0] != '\0'
        ? std::filesystem::path(overrideProgram)
        : std::filesystem::path(PPOKIT_RUN_PROGRAM);
}

/** @brief Draws frames until the program ends (at most 60 s). */
void WaitForProgram(studio::ProjectWindow& window)
{
    for (int frame = 0; frame < 6000 && window.Running(); ++frame)
    {
        Frame(window);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    Frame(window);
}

/** @brief A copy of the reach project whose commands are short (3 updates, 2 episodes). */
std::filesystem::path CopyReach(std::filesystem::path const& into)
{
    std::filesystem::path const source = PPOKIT_REACH_PROJECT;
    std::filesystem::create_directories(into / "eval");
    for (char const* file : {"task.json", "network.json", "training.json", "curriculum.json", "eval/smoke.json"})
    {
        std::filesystem::copy_file(source / file, into / file, std::filesystem::copy_options::overwrite_existing);
    }
    schema::Project project;
    project.root = into;
    project.name = "reach";
    project.controlProtocol = "udp/1";
    project.program.executable = "ppokit-run";
    project.program.train = schema::ProjectCommandLine{{}, {"train", "--project", "{project}", "--updates", "3"}};
    project.program.evaluate = schema::ProjectCommandLine{{}, {"eval", "--project", "{project}"}};
    project.program.inference = schema::ProjectCommandLine{{}, {"play", "--project", "{project}", "--episodes", "2"}};
    project.environmentLibrary = PPOKIT_REACH_ENVIRONMENT;
    project.networkLibrary = PPOKIT_REACH_NETWORK;
    project.externalCurriculum = "curriculum.json";
    schema::SaveProject(project);
    return into;
}

/** @brief The settings that the user chooses reach the actual program arguments. */
void LaunchChoices()
{
    using Command = schema::ProjectCommand;
    studio::LaunchSettings choices;
    std::vector<std::string> const train{"train", "--fresh", "--updates", "60", "--save-every", "3"};
    Check(choices.Arguments(Command::Train, train) == train, "project defaults preserve the declared command");
    choices.start = studio::LaunchSettings::Start::Resume;
    choices.budget = studio::LaunchSettings::Budget::Absolute;
    choices.updates = 75;
    Check(choices.Arguments(Command::Train, train) ==
        std::vector<std::string>{"train", "--save-every", "3", "--resume", "--until-update", "75"},
        "explicit resume and absolute budget replace only inherited fields");
    choices.inference.role = "EVAL";
    Check(choices.Arguments(Command::Inference, {"play", "--best", "--realtime", "--suite", "validation"}) ==
        std::vector<std::string>{"play", "--realtime", "--suite", "validation", "--model", "EVAL"},
        "an explicit policy retains the pacing and suite");
    Check(choices.Arguments(Command::Evaluate, {"eval", "--best"}) == std::vector<std::string>{"eval", "--best"},
        "overriding inference preserves the independent evaluation choice");
    choices.evaluation.role = "CUSTOM";
    bool rejected = false;
    try { (void)choices.Arguments(Command::Evaluate, {"eval"}); }
    catch (std::runtime_error const&) { rejected = true; }
    Check(rejected, "an empty custom file cannot launch a different policy by accident");
    if (std::filesystem::path const home = editor::DefaultProjectsFolder().parent_path(); !home.empty())
    {
        std::snprintf(choices.evaluation.customFile.data(), choices.evaluation.customFile.size(), "~/agent.ppokit");
        Check(choices.Arguments(Command::Evaluate, {"eval"})
                == std::vector<std::string>{"eval", "--policy", (home / "agent.ppokit").u8string()},
            "a custom file typed with ~ is in the home folder");
    }

    // Collection threads: automatic leaves the command as it is, a number replaces the declared one.
    studio::LaunchSettings threads;
    std::vector<std::string> const declared{"train", "--threads", "8", "--save-every", "3"};
    Check(threads.Arguments(Command::Train, declared) == declared && threads.collectionThreads == 0,
        "automatic threads keep the project's command");
    threads.collectionThreads = 2;
    Check(threads.Arguments(Command::Train, declared)
            == std::vector<std::string>{"train", "--save-every", "3", "--threads", "2"},
        "an explicit number of threads replaces the declared one");
    Check(threads.Arguments(Command::Inference, {"play"}) == std::vector<std::string>{"play"},
        "the threads of a training do not reach evaluation or inference");
}

/** @brief Headless host exposing the launch button's position for interaction tests. */
struct LaunchSettingsHost
{
    studio::LaunchSettings settings;
    schema::Project project;
    ImVec2 buttonCenter{};
    /** @brief False for a project with its own program: only the stop timeout is offered. */
    bool runnerOptions = true;
    /** @brief Where the button is drawn, from the left of the window. */
    float left = 0.F;

    void Draw()
    {
        if (left > 0.F) ImGui::SetCursorPosX(left);
        ImVec2 const topLeft = ImGui::GetCursorScreenPos();
        buttonCenter = ImVec2(topLeft.x + ImGui::CalcTextSize("Launch settings...").x * 0.5F
                + ImGui::GetStyle().FramePadding.x,
            topLeft.y + ImGui::GetFrameHeight() * 0.5F);
        settings.Draw(project, {}, runnerOptions);
    }

    /** @brief The panel of the settings, or null when it is closed. */
    static ImGuiWindow const* Popup()
    {
        ImGuiWindow const* popup = nullptr;
        for (ImGuiWindow const* window : ImGui::GetCurrentContext()->Windows)
        {
            if (window->Active && !window->Hidden && (window->Flags & ImGuiWindowFlags_Popup) != 0) popup = window;
        }
        return popup;
    }
};

/** @brief The launch panel fits a small window, closes, and retains its selections. */
void LaunchSettingsPanel(std::filesystem::path const& folder)
{
    LaunchSettingsHost host;
    host.project.root = folder;
    host.settings.start = studio::LaunchSettings::Start::Resume;
    host.settings.SetAdvancedShown(true);
    ImGuiIO& io = ImGui::GetIO();
    ImVec2 const previousSize = io.DisplaySize;
    io.DisplaySize = ImVec2(640.F, 480.F);
    Frame(host);
    Click(host, host.buttonCenter);
    Frame(host);
    ImGuiWindow const* const popup = LaunchSettingsHost::Popup();
    Check(popup != nullptr, "launch settings open as a popup");
    if (popup)
    {
        Check(popup->Size.x <= io.DisplaySize.x * 0.9F + 1.F
                && popup->Size.y <= io.DisplaySize.y * 0.8F + 1.F,
            "launch settings fit the small viewport");
    }
    std::string panel;
    Frame(host, &panel);
    Check(panel.find("Start") != std::string::npos && panel.find("Length") != std::string::npos
            && panel.find("Wait when stopping") != std::string::npos,
        "a project run by ppokit-run chooses its start, its policies and its stop timeout here: " + panel);
    Check(panel.find("Threads") != std::string::npos && panel.find("Automatic") != std::string::npos,
        "the threads of the collection are chosen here");
    host.settings.collectionThreads = 3;
    Frame(host, &panel);
    Check(panel.find("Threads") != std::string::npos && host.settings.collectionThreads == 3,
        "an explicit number of threads shows its field and is kept");
    host.settings.collectionThreads = 0;
    host.runnerOptions = false;
    Frame(host, &panel);
    Check(panel.find("Length") == std::string::npos && panel.find("Wait when stopping") != std::string::npos,
        "a project with its own program still has its stop timeout here");
    host.runnerOptions = true;
    Frame(host);
    Click(host, ImVec2(630.F, 470.F));
    Frame(host);
    Check(ImGui::GetCurrentContext()->OpenPopupStack.empty(), "clicking outside closes the launch panel");
    Check(host.settings.start == studio::LaunchSettings::Start::Resume,
        "closing the launch panel retains its choices");

    // From a button on the right, the panel grows once it is open: it stays inside the window.
    host.left = 480.F;
    host.settings.SetAdvancedShown(false);
    Frame(host);
    Click(host, host.buttonCenter);
    Frame(host);
    ImGuiWindow const* const right = LaunchSettingsHost::Popup();
    Check(right != nullptr, "launch settings open from the right of the window");
    if (right)
    {
        host.settings.recordProbes = true;
        host.settings.evaluation.role = "CUSTOM";
        host.settings.SetAdvancedShown(true);
        for (int frame = 0; frame < 3; ++frame) Frame(host);
        Check(right->Pos.x >= 0.F && right->Pos.x + right->Size.x <= io.DisplaySize.x + 1.F && right->Pos.y >= 0.F
                && right->Pos.y + right->Size.y <= io.DisplaySize.y + 1.F,
            "the launch panel stays inside the window when it grows: x " + std::to_string(right->Pos.x) + " width "
                + std::to_string(right->Size.x));
    }
    Click(host, ImVec2(5.F, 470.F));
    Frame(host);
    io.DisplaySize = previousSize;
}

/** @brief What Play does by default is the longest choice of the panel: it is read whole. */
void DefaultPolicyIsReadWhole(std::filesystem::path const& folder)
{
    LaunchSettingsHost host;
    host.project.root = folder;
    host.settings.SetAdvancedShown(true);
    Frame(host);
    Click(host, host.buttonCenter);
    Frame(host);
    ImGuiWindow const* const popup = LaunchSettingsHost::Popup();
    Check(popup != nullptr, "launch settings open");
    if (popup == nullptr) return;
    ImGuiIO& io = ImGui::GetIO();
    ImGuiWindow const* choices = nullptr;
    for (ImGuiWindow const* window : ImGui::GetCurrentContext()->Windows)
        if (window->Active && window->ParentWindow == popup) choices = window;
    Check(choices != nullptr, "the choices are in the panel");
    if (choices == nullptr) return;
    ImGuiID const field = ImHashStr("##policy", 0, ImHashStr("Play with", 0, choices->ID));
    auto const over = [&](float x, float y) {
        io.AddMousePosEvent(x, y);
        Frame(host);
        return ImGui::GetCurrentContext()->HoveredId == field;
    };
    float const middle = popup->Pos.x + popup->Size.x * 0.7F;
    float y = popup->Pos.y;
    while (y < popup->Pos.y + popup->Size.y && !over(middle, y)) y += 6.F;
    float left = middle;
    float right = middle;
    while (over(left - 2.F, y)) left -= 2.F;
    while (over(right + 2.F, y)) right += 2.F;
    float const needed = ImGui::CalcTextSize("Project default (BEST, else LATEST)").x + ImGui::GetFrameHeight()
        + ImGui::GetStyle().FramePadding.x;
    Check(right - left >= needed, "its field is " + std::to_string(right - left) + " wide for " + std::to_string(needed));
    Click(host, ImVec2(io.DisplaySize.x - 2.F, io.DisplaySize.y - 2.F));
    Frame(host);
}

/** @brief The folder where ppokit-run keeps the other computers, for this program and those it starts. */
void UseComputersFolder(std::filesystem::path const& folder)
{
    std::filesystem::create_directories(folder);
#if defined(_WIN32)
    _putenv_s("PPOKIT_COMPUTERS_DIR", folder.string().c_str());
#else
    ::setenv("PPOKIT_COMPUTERS_DIR", folder.c_str(), 1);
#endif
}

/** @brief What is started here uses the other computers once some are enabled, and the Console shows it. */
void CommandsForSeveralComputers(std::filesystem::path const& folder, std::filesystem::path const& unused)
{
    using Command = schema::ProjectCommand;
    std::filesystem::path const computers = folder / "computers";
    UseComputersFolder(computers);
    std::filesystem::path const project = CopyReach(folder / "project");
    {
        studio::ProjectWindow trained(project, {RunnerProgram()});
        Check(trained.Launch(Command::Train), "an agent to evaluate");
        WaitForProgram(trained);
    }
    // A ppokit-run without a network: it ends at once, and writes down how it was called.
    std::filesystem::path const runner = folder / RunnerProgram().filename();
    std::filesystem::copy_file(PPOKIT_COMPUTERS_PROGRAM, runner, std::filesystem::copy_options::overwrite_existing);
    studio::ProjectWindow window(project, {runner});
    auto const command = [&] {
        WaitForProgram(window);
        std::string last;
        for (std::string const& line : window.ConsoleLines())
            if (line.rfind("> ", 0) == 0) last = line;
        return last;
    };
    Check(window.Launch(Command::Train) && command().find("--computers") == std::string::npos && window.Status().find("computer") == std::string::npos,
        "without another computer the command of Train is as before: " + window.Status());

    std::ofstream(computers / "computers.json") << R"({"schema":"ppokit.paired_computers/1","self":"","computers":[
        {"id":"21fc","name":"PC-Salon","code":"","enabled":true,"threads":0}]})";
    Check(window.Launch(Command::Train) && window.Status() == "Training. On this computer only: see Computers in Launch settings.",
        "a training without its own generators runs here, and it is said: " + window.Status());
    Check(command().find("--computers") == std::string::npos, "and is not given what ppokit-run would refuse");
    window.Training()->Document().SetRandomPerEnvironment(true);
    Check(window.Launch(Command::Train) && command().find(" --computers") != std::string::npos, "once it can be shared, it is: " + command());
    Check(window.Launch(Command::Evaluate) && command().find(" --computers") != std::string::npos, "Evaluate is shared: " + window.Status());
    Check(window.Launch(Command::Inference) && command().find("--computers") == std::string::npos, "Play is not: " + window.Status());
    Check(window.LaunchTune() && command().find(" --computers") != std::string::npos, "so is a search of settings: " + command());
    std::ofstream(computers / "no_computers") << "";
    studio::ProjectWindow older(project, {runner});
    for (int frame = 0; frame < 200 && !older.Computers().Session().Missing(); ++frame)
    {
        Frame(older);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    Check(older.Computers().Session().Missing() && older.Launch(Command::Train), "a ppokit-run without these commands trains");
    WaitForProgram(older);
    Check(!ConsoleHas(older, "--computers"), "and is not asked for them");
    UseComputersFolder(unused);
}

/** @brief A real ppokit-run receives Stop even while its Studio session is negotiating. */
void SupervisedProject(std::filesystem::path const& folder)
{
    CopyReach(folder);
    auto project = schema::LoadProject(folder);
    project.environmentLibrary = PPOKIT_REACH_ENVIRONMENT;
    project.networkLibrary = PPOKIT_REACH_NETWORK;
    project.program.executable = "ppokit-run";
    project.program.train = schema::ProjectCommandLine{{}, {"train", "--project", "{project}", "--updates", "100000"}};
    project.externalCurriculum.clear(); // completed in a fraction of a second: the training would end before it is stopped
    schema::SaveProject(project);
    studio::ProjectWindow window(folder, {RunnerProgram()});
    Check(window.Launch(schema::ProjectCommand::Train), "Studio starts its UDP-supervised generic runner");
    Frame(window);
    Click(window, window.StopButtonCenter());
    WaitForProgram(window);
    Check(!window.Running() && ConsoleHas(window, "Stopped on request") && ConsoleHas(window, "< exit code 0"),
        "UDP stop is confirmed by a successful process exit: " + ConsoleText(window));
    Check(!ConsoleHas(window, "--control"), "the private session endpoint stays out of the console");

    project.program.train = schema::ProjectCommandLine{{}, {"train", "--project", "{project}", "--updates", "1"}};
    project.program.inference = schema::ProjectCommandLine{{}, {"play", "--project", "{project}", "--episodes", "1000000",
        "--realtime", "--step-seconds", "0.1"}};
    schema::SaveProject(project);
    studio::ProjectWindow inference(folder, {RunnerProgram()});
    Check(inference.Launch(schema::ProjectCommand::Train), "prepare a local actor for inference");
    WaitForProgram(inference);
    Check(inference.Launch(schema::ProjectCommand::Inference), "launch supervised inference");
    auto const previousSize = ImGui::GetIO().DisplaySize;
    ImGui::GetIO().DisplaySize = ImVec2(640.F, 720.F);
    Frame(inference);
    Frame(inference);
    auto const button = inference.StopButtonCenter();
    Check(button.x >= 0.F && button.x < 640.F && button.y >= 0.F && button.y < 720.F,
        "Stop remains inside a compact window");
    Check(inference.Running(), "long inference is still running before the click");
    auto const taskBefore = ReadOrderedJson(project.Task());
    Check(!inference.ChangeActionKind("move", editor::ActionKind{schema::ActionHead::Bernoulli})
            && !inference.ChangeRewardWeight("Time", 0.125) && ReadOrderedJson(project.Task()) == taskBefore,
        "active inference protects the task, including reward weights");
    auto const trainingBefore = ReadOrderedJson(project.Training());
    auto const evaluationBefore = ReadOrderedJson(project.Evaluations() / "smoke.json");
    inference.Training()->Document().Set(core::PpoParameter::Epochs, 3.0);
    inference.Evaluation()->Document().Suite(0).episodesPerSeed += 1;
    Check(inference.Unsaved() && !inference.SaveAll() && !inference.Training()->Save()
            && !inference.Network()->Save() && !inference.Evaluation()->Save()
            && ReadOrderedJson(project.Training()) == trainingBefore
            && ReadOrderedJson(project.Evaluations() / "smoke.json") == evaluationBefore,
        "active inference protects every saved configuration even from direct save calls");
    Click(inference, button);
    WaitForProgram(inference);
    Check(!inference.Running() && inference.Status() == "Play stopped, as you asked.",
        "the real inference Stop button reaches successful OS process exit: " + inference.Status() + '\n'
            + ConsoleText(inference));
    Check(inference.SaveAll() && !inference.Unsaved(), "configuration saving is available after process exit");
    ImGui::GetIO().DisplaySize = previousSize;
}

/**
 * @brief A training of several environments shows, next to the viewer button, the selector of
 *        the environment the viewer watches; choosing one reaches the running ppokit-run.
 */
void WatchedEnvironment(std::filesystem::path const& folder)
{
    CopyReach(folder);
    auto project = schema::LoadProject(folder);
    project.environmentLibrary = PPOKIT_REACH_ENVIRONMENT;
    project.networkLibrary = PPOKIT_REACH_NETWORK;
    project.program.executable = "ppokit-run";
    project.program.train = schema::ProjectCommandLine{{}, {"train", "--project", "{project}", "--updates", "100000"}};
    project.externalCurriculum.clear(); // completed in a fraction of a second: the training would end before it is stopped
    schema::SaveProject(project);
    studio::ProjectWindow window(folder, {RunnerProgram()});
    std::string before;
    Frame(window, &before);
    Check(before.find("Env 0") == std::string::npos, "nothing to choose while no training runs");
    window.Training()->Document().Set(core::PpoParameter::Environments, 4.0);
    // Without observers nothing watches an environment: there is nothing to choose.
    Check(window.Launch(schema::ProjectCommand::Train), "Studio starts a training without observers");
    std::string unobserved;
    Frame(window, &unobserved);
    Check(unobserved.find("Env 0") == std::string::npos, "four environments without observers: no selector");
    Click(window, window.StopButtonCenter());
    WaitForProgram(window);
    auto network = ReadOrderedJson(folder / "network.json");
    network["components"] = nlohmann::ordered_json::array({PPOKIT_TEST_COMPONENTS});
    network["observers"] = {{"nodes",
                                {{"target", {{"type", "input"}, {"from", "observation.target"}}},
                                    {"watch", {{"type", "component:bounded@1"}, {"config", {{"limit", 1.0e6}}}}}}},
        {"edges", nlohmann::ordered_json::array({nlohmann::ordered_json::array({"target", "watch"})})}};
    WriteOrderedJson(folder / "network.json", network);
    Check(window.Launch(schema::ProjectCommand::Train), "Studio starts a training of four environments");
    std::string running;
    Frame(window, &running);
    Check(running.find("Env 0") != std::string::npos && window.WatchedEnvironment() == 0,
        "a training of several environments offers the watched environment, the first by default");
    window.WatchEnvironment(9);
    Check(window.WatchedEnvironment() == 0, "an environment the training does not have is ignored");
    window.WatchEnvironment(2);
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (!ConsoleHas(window, "The observers now watch environment 2.") && window.Running()
        && std::chrono::steady_clock::now() < deadline)
    {
        Frame(window);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    std::string chosen;
    Frame(window, &chosen);
    Check(ConsoleHas(window, "Collecting from 4 environments")
            && ConsoleHas(window, "The observers now watch environment 2.")
            && chosen.find("Env 2") != std::string::npos,
        "the chosen environment reaches the running training: " + ConsoleText(window));
    Click(window, window.StopButtonCenter());
    WaitForProgram(window);
    Check(!window.Running() && ConsoleHas(window, "< exit code 0"), "the training of four environments stops cleanly");
    std::string ended;
    Frame(window, &ended);
    Check(ended.find("ended (last update") != std::string::npos && ended.find("training (last update") == std::string::npos,
        "the Run page says at once that the training ended: " + ended);

    // A training of one environment has nothing to choose.
    window.Training()->Document().Set(core::PpoParameter::Environments, 1.0);
    Check(window.Launch(schema::ProjectCommand::Train), "Studio starts a training of one environment");
    std::string single;
    Frame(window, &single);
    Check(single.find("Env 0") == std::string::npos, "one environment: no selector");
    Click(window, window.StopButtonCenter());
    WaitForProgram(window);
}

void Sections(studio::ProjectWindow& window)
{
    using Section = studio::ProjectWindow::Section;
    Check(window.Issues().empty(), "a complete project has nothing to look at");
    for (Section const section : {Section::Overview, Section::Network, Section::Training, Section::Evaluation,
             Section::Task, Section::Run, Section::TimeMachine, Section::Console})
    {
        window.Show(section);
        Frame(window);
        Frame(window);
    }
    Check(window.Network() != nullptr && window.Training() != nullptr, "network and training settings are open");
    Frame(window);
    Check(window.TrainStart().find("No checkpoint yet: Train starts a new training.") != std::string::npos,
        "before any training, the tooltip of Train says that it starts a new one: " + window.TrainStart());
    Check(window.Evaluation() != nullptr && window.Evaluation()->Document().Suites().size() == 1
            && !window.Evaluation()->Dirty(),
        "the evaluation suites of eval/ are open, unchanged");
}

/**
 * @brief Position in `text` of the first line that is exactly `line`, or the end of the text
 *        when there is none. ImGui ends the lines of its log as the platform does ("\r\n" on
 *        Windows): the carriage return is not part of the line.
 */
std::size_t PositionOfLine(std::string const& text, std::string const& line)
{
    std::size_t start = 0;
    while (start <= text.size())
    {
        std::size_t end = text.find('\n', start);
        if (end == std::string::npos)
        {
            end = text.size();
        }
        std::size_t length = end - start;
        if (length > 0 && text[end - 1] == '\r')
        {
            --length;
        }
        if (text.compare(start, length, line) == 0)
        {
            return start;
        }
        start = end + 1;
    }
    return text.size();
}

/**
 * @brief The frame of every view: the top bar says what runs and offers Train, Evaluate and
 *        Play; the menu and the tabs of its entries open every page.
 */
void TopBarAndMenu(studio::ProjectWindow& window)
{
    using Section = studio::ProjectWindow::Section;
    window.Show(Section::Console);
    std::string text;
    Frame(window, &text);
    Check(text.find("Idle") != std::string::npos, "with nothing running the top bar says Idle: " + text);
    Check(text.find("[ Evaluate ]") != std::string::npos && text.find("[ Play ]") != std::string::npos
            && text.find("Inference") == std::string::npos,
        "the top bar offers Evaluate and Play");
    Check(text.find("To look at") == std::string::npos, "a complete project shows no list of problems");
    for (Section const section : {Section::Overview, Section::Task, Section::Network, Section::Training,
             Section::Curriculum, Section::Evaluation, Section::Run, Section::Console})
    {
        OpenPage(window, section);
        Check(window.Shown() == section, "a click on the menu, then on a tab, opens a page");
    }
    window.Show(Section::Environment);
    Frame(window);
    Check(window.Shown() == Section::Task, "without a settings file, the environment opens on its task");
    // An entry opens the page last shown among its own.
    OpenPage(window, Section::Run);
    OpenPage(window, Section::Overview);
    Click(window, window.NavigationEntryCenter(Section::Training));
    Check(window.Shown() == Section::Run, "Training opens again on Progress, the page left");
    OpenPage(window, Section::Training);
    window.Show(Section::Console);
    Frame(window);
}

/** @brief The text of the frame drawn with the pointer on the menu entry of `section`: its tooltip included. */
std::string HoverMenuEntry(studio::ProjectWindow& window, studio::ProjectWindow::Section section)
{
    ImGuiIO& io = ImGui::GetIO();
    ImVec2 const center = window.NavigationEntryCenter(section);
    io.AddMousePosEvent(center.x, center.y);
    // A tooltip that just opened is sized in its second frame.
    Frame(window);
    Frame(window);
    std::string text;
    Frame(window, &text);
    io.AddMousePosEvent(-1.F, -1.F);
    Frame(window);
    Frame(window);
    return text;
}

/** @brief How many times `part` occurs in `text`. */
std::size_t Occurrences(std::string const& text, std::string const& part)
{
    std::size_t count = 0;
    for (std::size_t found = text.find(part); found != std::string::npos; found = text.find(part, found + part.size()))
    {
        ++count;
    }
    return count;
}

/**
 * @brief A section whose configuration has a problem: an amber dot in the menu whose tooltip
 *        is the message, the same message as the first line of its view, and nothing left
 *        once the problem is fixed.
 */
void SectionIssues(std::filesystem::path const& into)
{
    using Section = studio::ProjectWindow::Section;
    std::filesystem::path const folder = CopyReach(into);
    std::filesystem::path const training = folder / "training.json";
    nlohmann::ordered_json const valid = ReadOrderedJson(training);
    std::ofstream(training) << "{ this is not JSON";
    {
        studio::ProjectWindow window(folder, {RunnerProgram()});
        std::string const message = window.IssueText(Section::Training);
        Check(message.find("training.json cannot be read.") != std::string::npos
                && message.find("Fix the file and save it: it is read again at once.") != std::string::npos
                && message.find("json.exception") == std::string::npos,
            "a training.json that does not read is a problem of Training, said in plain words: " + message);
        Check(ConsoleHas(window, "! training.json") && ConsoleHas(window, "json.exception"),
            "the Console keeps the error as the reader gave it");
        Check(window.IssueText(Section::Network).empty() && window.IssueText(Section::Task).empty(),
            "the other sections have no problem");
        window.Show(Section::Console);
        Frame(window);
        std::string const hovered = HoverMenuEntry(window, Section::Training);
        Check(Occurrences(hovered, message) == 1,
            "hovering the entry shows the whole message in a tooltip: " + hovered);
        std::string const elsewhere = HoverMenuEntry(window, Section::Task);
        Check(Occurrences(elsewhere, message) == 0, "the entry of a section without problem shows no such message");
        window.Show(Section::Training);
        std::string view;
        Frame(window, &view);
        studio::ViewProblem const problem = window.Issues().front().problem;
        Check(Occurrences(view, problem.summary) == 1 && Occurrences(view, problem.detail) == 1
                && view.find(problem.summary) < PositionOfLine(view, "Training"),
            "the same message is the first line of the view: " + view);
    }
    WriteOrderedJson(training, valid);
    {
        studio::ProjectWindow window(folder, {RunnerProgram()});
        Check(window.Issues().empty(), "once the file is fixed the project has no problem left");
    }

    // A problem only the view finds: a network that opens but does not validate.
    std::filesystem::path const network = folder / "network.json";
    nlohmann::ordered_json const wired = ReadOrderedJson(network);
    nlohmann::ordered_json unwired = wired;
    unwired["actor"]["edges"].erase(unwired["actor"]["edges"].size() - 1);
    WriteOrderedJson(network, unwired);
    {
        studio::ProjectWindow window(folder, {RunnerProgram()});
        std::string const message = window.IssueText(Section::Network);
        Check(window.Network() != nullptr && message.find("The network cannot train yet.") != std::string::npos,
            "a network that opens but does not validate is a problem of Network: " + message);
        window.Show(Section::Network);
        std::string view;
        Frame(window, &view);
        studio::ViewProblem const problem = window.Issues().front().problem;
        Check(Occurrences(view, problem.detail) == 1 && view.find(problem.summary) == std::string::npos,
            "the view of Network says it once, under the graph: " + view);
        window.Show(Section::Console);
        Frame(window);
        Check(HoverMenuEntry(window, Section::Network).find(message) != std::string::npos,
            "the tooltip of the Network entry shows that message");
    }
    WriteOrderedJson(network, wired);
    studio::ProjectWindow fixed(folder, {RunnerProgram()});
    Check(fixed.IssueText(Section::Network).empty(), "once the network is wired again the problem is gone");
}

/**
 * @brief A problem the view finds while the network is edited: the dot of the menu appears
 *        when a block the network needs is removed, and goes once it is back.
 */
void NetworkIssueFollowsTheEdits(std::filesystem::path const& into)
{
    using Section = studio::ProjectWindow::Section;
    std::filesystem::path const folder = CopyReach(into);
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(Section::Network);
    Frame(window);
    Frame(window);
    Check(window.IssueText(Section::Network).empty(), "the network of the project validates");
    window.Network()->SelectNode("trunk");
    window.Network()->RemoveSelection();
    Frame(window);
    std::string const broken = window.IssueText(Section::Network);
    Check(broken.find("The network cannot train yet. Block ") == 0 && window.Unsaved(),
        "removing a block the network needs is a problem of Network, said in plain words: " + broken);
    window.Show(Section::Console);
    Frame(window);
    Check(HoverMenuEntry(window, Section::Network).find(broken) != std::string::npos,
        "the tooltip of the Network entry shows that message");
    window.Show(Section::Network);
    Frame(window);
    ImGuiIO& io = ImGui::GetIO();
    io.AddKeyEvent(ImGuiMod_Ctrl, true);
    io.AddKeyEvent(ImGuiKey_Z, true);
    Frame(window);
    io.AddKeyEvent(ImGuiKey_Z, false);
    io.AddKeyEvent(ImGuiMod_Ctrl, false);
    Frame(window);
    Check(window.IssueText(Section::Network).empty() && !window.Unsaved(), "once the block is back the problem is gone");
    window.Show(Section::Console);
    Frame(window);
    Check(HoverMenuEntry(window, Section::Network).find("cannot train") == std::string::npos,
        "and so is the message of the menu entry");
}

/** @brief The whole text of a file. */
std::string ReadText(std::filesystem::path const& path)
{
    std::ifstream file(path, std::ios::binary);
    std::stringstream text;
    text << file.rdbuf();
    return text.str();
}

/** @brief Ctrl+Z on the page shown. */
void Undo(studio::ProjectWindow& window)
{
    ImGuiIO& io = ImGui::GetIO();
    io.AddKeyEvent(ImGuiMod_Ctrl, true);
    io.AddKeyEvent(ImGuiKey_Z, true);
    Frame(window);
    io.AddKeyEvent(ImGuiKey_Z, false);
    io.AddKeyEvent(ImGuiMod_Ctrl, false);
    Frame(window);
}

/**
 * @brief What saves on its own before running a program never writes a network that does not
 *        validate: the files stay byte for byte, the draft and its history stay in the editor.
 */
void BrokenNetworkIsNeverSavedByALaunch(std::filesystem::path const& into)
{
    using Section = studio::ProjectWindow::Section;
    using Command = schema::ProjectCommand;
    std::filesystem::path const folder = CopyReach(into);
    std::filesystem::path const graph = folder / "network.json";
    std::filesystem::path const layout = folder / "network.layout.json";
    std::string const valid = ReadText(graph);
    Check(!std::filesystem::exists(layout), "the project starts without a layout file");
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(Section::Network);
    Frame(window);
    Frame(window);
    window.Network()->SelectNode("trunk");
    window.Network()->RemoveSelection();
    Frame(window);

    editor::SeedTrial trial;
    trial.current = window.Training()->Document().Values()[trial.parameter];
    trial.tried = 2.0 * trial.current;
    trial.updates = 1;
    trial.seeds = 6;
    trial.suite = window.Evaluation()->Document().Suites().front().name;
    struct Attempt
    {
        char const* name;
        std::function<bool()> run;
        char const* refusal;
    };
    std::vector<Attempt> const attempts{
        {"Train", [&] { return window.Launch(Command::Train); }, "Nothing was started"},
        {"Evaluate", [&] { return window.Launch(Command::Evaluate); }, "Nothing was started"},
        {"Play", [&] { return window.Launch(Command::Inference); }, "Nothing was started"},
        {"Train then Play", [&] { return window.TrainThenPlay(false); }, "Nothing was started"},
        {"Build timeline", [&] { return window.LaunchTimeline(""); }, "Nothing was started"},
        {"Find good settings", [&] { return window.LaunchTune(3); }, "Nothing was started"},
        {"Try a change", [&] { return window.LaunchTrial(trial); }, "Nothing was started"},
        {"Apply the settings found", [&] { return window.ApplyTune(); }, "Nothing was applied"},
    };
    // The same checks whether the layout file exists or not: the second round has one.
    for (bool const withLayout : {false, true})
    {
        std::string const graphBefore = ReadText(graph);
        std::string const layoutBefore = withLayout ? ReadText(layout) : std::string();
        for (Attempt const& attempt : attempts)
        {
            window.Show(Section::Overview);
            bool const started = attempt.run();
            std::string const expected = std::string(attempt.refusal)
                + " and nothing was saved: the network has a problem. Block ";
            Check(!started && !window.Running() && window.StatusIsError() && window.Status().rfind(expected, 0) == 0,
                std::string(attempt.name) + " is refused in plain words: " + window.Status());
            Check(ReadText(graph) == graphBefore && std::filesystem::exists(layout) == withLayout
                    && (!withLayout || ReadText(layout) == layoutBefore),
                std::string(attempt.name) + " leaves network.json and its layout byte for byte");
            Check(window.Unsaved() && window.Network()->UnsavedChanges().size() == 1
                    && !window.Network()->LastValidation().valid,
                std::string(attempt.name) + " keeps the draft and what changed in it");
            Check(window.Shown() == Section::Network, std::string(attempt.name) + " shows the Network page");
        }
        Check(!std::filesystem::exists(folder / "checkpoints" / editor::SeedTrialFolderName),
            "a refused trial leaves no file behind");
        std::string page;
        Frame(window);
        Frame(window, &page);
        Check(page.find("Show") != std::string::npos, "the page still offers to show the block: " + page);

        // Ctrl+Z brings the block back: the same Train starts, and writes nothing since nothing changed.
        Undo(window);
        Check(window.Network()->LastValidation().valid && !window.Unsaved(), "Ctrl+Z gives the valid network back");
        Check(window.Status().empty(), "and the refusal goes away with the problem: " + window.Status());
        Check(window.Launch(Command::Train), "once valid again the training starts: " + window.Status());
        WaitForProgram(window);
        Check(ReadText(graph) == graphBefore && std::filesystem::exists(layout) == withLayout,
            "a launch with nothing to save writes nothing");
        if (!withLayout)
        {
            // A save the user asks for writes the layout; then the block is removed again.
            Check(window.Network()->Save() && std::filesystem::exists(layout), "Save writes the layout file");
            window.Show(Section::Network);
            Frame(window);
            window.Network()->SelectNode("trunk");
            window.Network()->RemoveSelection();
            Frame(window);
        }
    }

    // A draft is saved when the user asks for it, with a warning; it still does not run.
    window.Show(Section::Network);
    window.Network()->SelectNode("trunk");
    window.Network()->RemoveSelection();
    Frame(window);
    studio::ProjectWindow::LeaveQuestion const question = window.UnsavedQuestion();
    Check(question.lines.size() == 2
            && question.lines.back() == "This network has a problem: Save keeps it as a draft that cannot train yet.",
        "leaving warns that Save keeps a draft: " + (question.lines.empty() ? std::string() : question.lines.back()));
    Check(window.Network()->Save() && !window.Unsaved() && ReadText(graph) != valid, "the user may save a draft");
    std::string page;
    Frame(window);
    Frame(window, &page);
    Check(page.find("Saved network.json as a draft: it cannot train until its problem is fixed.") != std::string::npos,
        "and the page says it is a draft: " + page);
    std::string const draft = ReadText(graph);
    window.Show(Section::Overview);
    Check(!window.Launch(Command::Train) && !window.Running() && window.Shown() == Section::Network
            && window.Status().rfind("Nothing was started: the network has a problem. Block ", 0) == 0
            && ReadText(graph) == draft,
        "a saved draft is not run either, and nothing is said about saving: " + window.Status());

    // With nothing to save, what counts is the file the program reads. Repaired outside the
    // studio, it trains although the editor still shows the draft.
    std::ofstream(graph, std::ios::binary) << valid;
    Check(window.Launch(Command::Train), "a network repaired outside the studio trains: " + window.Status());
    WaitForProgram(window);
    // Broken outside the studio, it does not, although the editor shows a valid network.
    studio::ProjectWindow reopened(folder, {RunnerProgram()});
    Frame(reopened);
    Check(reopened.Network()->LastValidation().valid && !reopened.Unsaved(), "reopened, the project shows the valid network");
    std::ofstream(graph, std::ios::binary) << draft;
    Check(!reopened.Launch(Command::Train) && !reopened.Running()
            && reopened.Status().rfind("Nothing was started: the network has a problem. ", 0) == 0,
        "a network broken outside the studio is refused before the program starts: " + reopened.Status());
    Frame(reopened);
    Frame(reopened);
    Check(!reopened.Status().empty(), "and that refusal stays while the file is broken");

    // A refusal names a block: once the network has another problem, it no longer says what is true.
    std::ofstream(graph, std::ios::binary) << valid;
    studio::ProjectWindow other(folder, {RunnerProgram()});
    other.Show(Section::Network);
    Frame(other);
    other.Network()->SelectNode("trunk");
    other.Network()->RemoveSelection();
    Frame(other);
    Check(!other.Launch(Command::Train) && other.Status().find("Block ") != std::string::npos, "a first refusal");
    std::string const first = other.Network()->ValidationText();
    other.Network()->SelectNode(other.Network()->LastValidation().node);
    other.Network()->RemoveSelection();
    Frame(other);
    Check(other.Network()->ValidationText() != first && other.Status().empty(),
        "the refusal goes when the block it names is no longer the problem: " + other.Status());
}

/** @brief One frame of the whole application in a full-screen window; returns its text, popups included. */
std::string AppFrame(studio::StudioApp& app)
{
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(0.F, 0.F));
    ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
    ImGui::Begin("studio", nullptr, ImGuiWindowFlags_NoDecoration);
    ImGui::LogToBuffer(4);
    app.Draw();
    std::string const text = ImGui::GetCurrentContext()->LogBuffer.c_str();
    ImGui::LogFinish();
    ImGui::End();
    ImGui::Render();
    return text;
}

/**
 * @brief Middle of a button of the question asked before leaving: its buttons are the last row
 *        of the popup, in the order Cancel, Discard, Save.
 * @param before Labels of the buttons on its left.
 */
ImVec2 LeaveButton(char const* label, std::initializer_list<char const*> before)
{
    for (ImGuiWindow* window : ImGui::GetCurrentContext()->Windows)
    {
        if (window->Active && std::string(window->Name).find("###unsaved-changes") != std::string::npos)
        {
            ImGuiStyle const& style = ImGui::GetStyle();
            float x = window->Pos.x + style.WindowPadding.x;
            for (char const* other : before)
            {
                x += ImGui::CalcTextSize(other).x + style.FramePadding.x * 2.F + style.ItemSpacing.x;
            }
            x += ImGui::CalcTextSize(label).x * 0.5F + style.FramePadding.x;
            return ImVec2(x, window->Pos.y + window->Size.y - style.WindowPadding.y - ImGui::GetFrameHeight() * 0.5F);
        }
    }
    return ImVec2(-1.F, -1.F);
}

/** @brief A left click at `point` of the application. */
void AppClick(studio::StudioApp& app, ImVec2 point)
{
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(point.x, point.y);
    AppFrame(app);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    AppFrame(app);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    AppFrame(app);
    io.AddMousePosEvent(-1.F, -1.F);
    AppFrame(app);
}

/**
 * @brief Leaving with an unsaved network: the question names the network, lists its changes
 *        in plain words and offers Cancel, Discard and Save.
 */
void LeavingAsksAboutTheNetwork(std::filesystem::path const& into)
{
    std::filesystem::path const folder = CopyReach(into);
    std::string const saved = ReadText(folder / "network.json");
    studio::StudioApp app(into / "recent.json", {RunnerProgram()});
    Check(app.OpenProject(folder) && app.Project() != nullptr, "the application opens the project");
    AppFrame(app);
    AppFrame(app);
    Check(app.RequestQuit(), "with nothing unsaved the application may quit at once");

    studio::StudioApp edited(into / "recent.json", {RunnerProgram()});
    edited.OpenProject(folder);
    AppFrame(edited);
    AppFrame(edited);
    std::string const added = edited.Project()->Network()->DropBlock("GRU (memory)", ImVec2(300.F, 300.F));
    edited.Project()->Network()->SelectNode(added);
    edited.Project()->Network()->RemoveSelection();
    Check(!edited.Project()->Unsaved(), "a block added then removed leaves nothing to save");
    edited.Project()->Network()->DropBlock("GRU (memory)", ImVec2(300.F, 300.F));
    edited.Project()->Network()->DropBlock("MLP", ImVec2(300.F, 420.F));
    studio::ProjectWindow::LeaveQuestion const question = edited.Project()->UnsavedQuestion();
    // The two blocks are wired to nothing yet: the question also warns that Save keeps a draft.
    Check(question.title == "Save the network before leaving?" && question.lines.size() == 2
            && question.lines.back() == "This network has a problem: Save keeps it as a draft that cannot train yet.",
        "only the network changed: the question is about the network, and warns about the draft");
    Check(question.lines.front() == "2 changes to network.json are not saved: added GRU (memory), added MLP.",
        "the changes are listed in plain words: " + question.lines.front());

    Check(!edited.RequestQuit(), "with an unsaved network the application asks before quitting");
    AppFrame(edited);
    std::string const asked = AppFrame(edited);
    Check(asked.find(question.lines.front()) != std::string::npos && asked.find("[ Cancel ]") != std::string::npos
            && asked.find("[ Discard ]") != std::string::npos && asked.find("[ Save ]") != std::string::npos,
        "the question shows the changes and offers Cancel, Discard and Save: " + asked);
    AppClick(edited, LeaveButton("Cancel", {}));
    Check(!edited.QuitConfirmed() && edited.Project() != nullptr && edited.Project()->Unsaved()
            && ReadText(folder / "network.json") == saved,
        "Cancel stays in the project and writes nothing");

    Check(!edited.RequestQuit(), "the question is asked again");
    AppFrame(edited);
    AppFrame(edited);
    AppClick(edited, LeaveButton("Save", {"Cancel", "Discard"}));
    Check(edited.QuitConfirmed() && ReadText(folder / "network.json").find("mlp_") != std::string::npos,
        "Save writes the network, then the application quits");

    studio::StudioApp discarded(into / "recent.json", {RunnerProgram()});
    discarded.OpenProject(folder);
    AppFrame(discarded);
    AppFrame(discarded);
    std::string const kept = ReadText(folder / "network.json");
    discarded.Project()->Network()->DropBlock("Dense", ImVec2(300.F, 300.F));
    Check(!discarded.RequestQuit(), "a new change asks again");
    AppFrame(discarded);
    AppFrame(discarded);
    AppClick(discarded, LeaveButton("Discard", {"Cancel"}));
    Check(discarded.QuitConfirmed() && ReadText(folder / "network.json") == kept, "Discard quits without writing the change");
}

/** @brief What the frame shows after the menu: the view of the section. */
std::string ViewText(std::string const& frame)
{
    // The entries of the menu are drawn, not logged: the separator of the top bar comes just before the view.
    std::size_t const caption = frame.find("\n---");
    Check(caption != std::string::npos, "the frame has a top bar and a view: " + frame);
    if (caption == std::string::npos)
    {
        return {};
    }
    std::size_t const lineEnd = frame.find('\n', caption + 1);
    return lineEnd == std::string::npos ? std::string() : frame.substr(lineEnd + 1);
}

/** @brief A point inside an item identified by its label and window, or a negative one if absent. */
template<typename View>
ImVec2 FindItem(View& view, char const* label, ImGuiID scope = 0)
{
    ImGuiContext const& context = *ImGui::GetCurrentContext();
    ImGuiIO& io = ImGui::GetIO();
    ImVec2 found(-1.F, -1.F);
    for (float y = 3.F; y < io.DisplaySize.y && found.x < 0.F; y += 6.F)
    {
        for (float x = 5.F; x < io.DisplaySize.x && found.x < 0.F; x += 14.F)
        {
            io.AddMousePosEvent(x, y);
            Frame(view);
            for (ImGuiWindow const* window : context.Windows)
            {
                if (context.HoveredId != 0 && context.HoveredId == ImHashStr(label, 0, scope ? scope : window->ID))
                {
                    found = ImVec2(x, y);
                }
            }
        }
    }
    io.AddMousePosEvent(-1.F, -1.F);
    Frame(view);
    return found;
}

/** @brief Whether the parts stand in `text` in that order. */
bool InOrder(std::string const& text, std::vector<std::string> const& parts)
{
    std::size_t from = 0;
    for (std::string const& part : parts)
    {
        from = text.find(part, from);
        if (from == std::string::npos)
        {
            return false;
        }
        from += part.size();
    }
    return true;
}

/**
 * @brief A project whose library is not built: nothing starts, and the Overview says "Not
 *        built yet" with a link to its README.md, which has the commands: the Studio builds
 *        nothing and shows no command. Train, Evaluate and Play say "Not built yet." when
 *        hovered. Once the library is there, the same window trains it.
 */
void UnbuiltProject(std::filesystem::path const& folder)
{
    using Section = studio::ProjectWindow::Section;
    CopyReach(folder);
    auto project = schema::LoadProject(folder);
    std::filesystem::path const built = schema::FindLibrary(project, project.environmentLibrary, {RunnerProgram()});
    project.environmentLibrary = "never_built_environment";
    schema::SaveProject(project);
    // The build also makes a library the network names, as the Visualiseur of a template.
    auto network = ReadOrderedJson(folder / "network.json");
    network["components"] = {"never_built_components"};
    WriteOrderedJson(folder / "network.json", network);
    // CMake reads "project (" as it reads "project(": the folder builds alone.
    std::ofstream(folder / "CMakeLists.txt") << "cmake_minimum_required(VERSION 3.21)\nproject (NeverBuilt LANGUAGES CXX)\n";
    studio::ProjectWindow window(folder, {RunnerProgram()});
    Check(!window.Launch(schema::ProjectCommand::Train) && !window.Running()
            && window.Status() == studio::ProjectWindow::NotBuiltStatus,
        "Train starts nothing on an unbuilt project and sends to the Overview: " + window.Status());
    Check(!window.LaunchTimeline("") && window.Status() == studio::ProjectWindow::NotBuiltStatus, "so does Build timeline");

    std::ofstream(folder / "README.md") << "# Never built\n\n## Build it once\n";
    window.Show(Section::Overview);
    Check(window.Overview().notBuilt && window.Overview().readme, "the Overview knows that the project is not built, and its README.md");
    Frame(window);
    std::string text;
    Frame(window, &text);
    std::string const view = ViewText(text);
    Check(InOrder(view, {"Not built yet", "How to build it"}), "the Overview says Not built yet and links to the README.md: [" + view + "]");
    Check(view.find("cmake") == std::string::npos && view.find("Build the project first") == std::string::npos
            && view.find("Not trained yet") == std::string::npos && view.find("Press Train to start.") == std::string::npos,
        "and neither a command nor a step that cannot be done yet: [" + view + "]");
    Check(FindItem(window, "How to build it").x >= 0.F, "the link is there to click");

    // Hovering the launch buttons says it in three words before any click, and a click then starts nothing.
    studio::ProjectWindow idle(folder, {RunnerProgram()});
    idle.Show(Section::Console);
    Frame(idle);
    bool explained = false;
    for (float x = ImGui::GetIO().DisplaySize.x; x > 0.F && !explained; x -= 10.F)
    {
        ImGui::GetIO().AddMousePosEvent(x, 25.F);
        // A tooltip waits a little.
        for (int frame = 0; frame < 30 && !explained; ++frame)
        {
            Frame(idle, &text);
            explained = text.find(studio::ProjectWindow::NotBuiltTooltip) != std::string::npos;
        }
        if (explained)
        {
            Check(text.find("cmake") == std::string::npos && text.find("never_built_environment") == std::string::npos,
                "the tooltip is short: no command and no list of libraries: " + text);
            Click(idle, ImVec2(x, 25.F));
        }
    }
    Check(explained && !idle.Running() && idle.Status().empty(), "hovering Train on an unbuilt project says Not built yet.");

    // The page reads the project again every second: nobody has to reopen it.
    auto const readAgain = [&window, &text] {
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
        Frame(window);
        Frame(window, &text);
    };
    // A project without README.md: its libraries are made another way.
    std::filesystem::remove(folder / "README.md");
    readAgain();
    Check(InOrder(ViewText(text), {"Not built yet", "Put its libraries beside project.json."}) && FindItem(window, "How to build it").x < 0.F,
        "a project without README.md is told where its libraries go: [" + ViewText(text) + "]");

    // The build puts the library beside project.json: the window that was open sees it, and trains.
    std::vector<std::filesystem::path> const places = schema::LocalLibraryFiles(project, project.environmentLibrary);
    Check(!built.empty() && !places.empty(), "the test has a library to put in the folder");
    if (built.empty() || places.empty())
    {
        return;
    }
    Check(window.Network()->ValidationText() == studio::ProjectWindow::NotBuiltStatus,
        "until then the Network page says it in the words of the launches, without the list of the places searched: "
            + window.Network()->ValidationText());
    window.Show(Section::Network);
    Frame(window);
    Frame(window, &text);
    Check(text.find(studio::ProjectWindow::NotBuiltStatus) != std::string::npos && text.find("looked for") == std::string::npos,
        "under the graph too: " + text);
    window.Show(Section::Overview);
    std::filesystem::copy_file(built, places.back(), std::filesystem::copy_options::overwrite_existing);
    std::filesystem::copy_file(PPOKIT_TEST_COMPONENTS,
        folder / (std::string("never_built_components") + std::filesystem::path(PPOKIT_TEST_COMPONENTS).extension().string()));
    Check(!window.Overview().notBuilt, "once its library is beside project.json the project is built, without reopening it");
    readAgain();
    Check(InOrder(ViewText(text), {"Not trained yet", "Press Train to start."})
            && ViewText(text).find("Not built yet") == std::string::npos,
        "the Overview then says to press Train: [" + ViewText(text) + "]");
    Check(window.Network()->ValidationText().empty(),
        "and the Network page no longer misses it, before any Train: " + window.Network()->ValidationText());
    Check(window.Launch(schema::ProjectCommand::Train), "and Train starts: " + window.Status());
    WaitForProgram(window);
    Check(ConsoleHas(window, "update 3/3"), "the project trains with the library the build left: " + ConsoleText(window));
}

/** @brief A project that was never trained: the Overview says what to do first and how it learns, on a wide or a narrow window. */
void OverviewOfANewProject(studio::ProjectWindow& window)
{
    ImGuiIO& io = ImGui::GetIO();
    ImVec2 const previousSize = io.DisplaySize;
    window.Show(studio::ProjectWindow::Section::Overview);
    for (ImVec2 const size : {previousSize, ImVec2(640.F, 720.F)})
    {
        io.DisplaySize = size;
        Frame(window);
        std::string text;
        Frame(window, &text);
        Check(!window.Overview().trained, "a project without journal was never trained");
        Check(ViewText(text).find("Not trained yet") != std::string::npos && ViewText(text).find("Press Train to start.") != std::string::npos,
            "the Overview of a project never trained says what to do first: [" + ViewText(text) + "]");
        Check(ViewText(text).find("sees 3 values") != std::string::npos && ViewText(text).find("Show how it learns") != std::string::npos
                && ViewText(text).find("Collect experience") == std::string::npos,
            "then the project, a line per part; how it learns waits behind its link: [" + ViewText(text) + "]");
    }
    io.DisplaySize = previousSize;
}

/** @brief The Overview drawn alone, as the project window hosts it; remembers a click on "Open progress". */
struct OverviewHost final
{
    studio::OverviewModel model;
    studio::OverviewState state;
    bool openRun = false;
    bool openReadme = false;
    /** @brief Middle of the "Open progress" link: it ends the first line of the reading column. */
    ImVec2 link{};
    float columnHeight = 0.F;

    void Draw()
    {
        ImVec2 const start = ImGui::GetCursorScreenPos();
        float const column = std::min(ImGui::GetContentRegionAvail().x,
            studio::ViewColumnWidth * ImGui::GetFontSize() / studio::StudioFontSize);
        link = ImVec2(start.x + column - ImGui::CalcTextSize("Open progress").x * 0.5F, start.y + ImGui::GetTextLineHeight() * 0.5F);
        studio::OverviewClick const click = studio::DrawOverview(model, state);
        openRun = click.run || openRun;
        openReadme = click.readme || openReadme;
        columnHeight = ImGui::GetItemRectSize().y;
    }
};

/**
 * @brief "How it learns" opens behind its link: the steps of an update with the project's numbers,
 *        the step chosen explained under them, and for a team the MAPPO diagram.
 */
void OverviewGuide(OverviewHost& host)
{
    core::PpoParameterValues values;
    values.Set(core::PpoParameter::RolloutSteps, 2048.0);
    values.Set(core::PpoParameter::Environments, 8.0);
    values.Set(core::PpoParameter::Epochs, 4.0);
    values.Set(core::PpoParameter::Minibatch, 64.0);
    host.model.trained = true;
    host.model.guide = studio::GuideOf(editor::NumbersOf(values), 0, "Numbers from training.json.");
    host.state = {};
    std::string text;
    Frame(host, &text);
    Check(text.find("Show how it learns") != std::string::npos && text.find("Collect experience") == std::string::npos,
        "the guide is closed behind its link: " + text);
    host.state.guideShown = true;
    Frame(host, &text);
    for (char const* part : {"Hide how it learns", "How it learns", "one update of PPO", "Collect experience", "2048 steps",
             "Compute advantages", "GAE", "Update the policy", "Update the critic", "Repeat",
             "Each update collects 2048 steps, then makes 4 passes over them in minibatches of 64: 128 optimizer steps.",
             "256 steps each", "Numbers from training.json."})
    {
        Check(text.find(part) != std::string::npos, std::string("How it learns shows: ") + part);
    }
    Check(text.find("MAPPO") == std::string::npos, "a single agent has no team diagram");
    host.state.step = 2;
    Frame(host, &text);
    Check(text.find("PPO clips each change") != std::string::npos, "the step chosen is explained under the boxes: " + text);

    host.model.guide = studio::GuideOf(editor::NumbersOf(values), 3, "");
    Frame(host, &text);
    for (char const* part : {"one update of MAPPO", "A team: MAPPO", "One shared policy acts for every teammate",
             "Agents 1 to 3", "Shared policy", "Team state", "Centralized critic", "At play time only the first row runs."})
    {
        Check(text.find(part) != std::string::npos, std::string("a team project shows: ") + part);
    }
    // A narrow window still holds every step, on several rows.
    ImGuiIO& io = ImGui::GetIO();
    ImVec2 const previousSize = io.DisplaySize;
    io.DisplaySize = ImVec2(480.F, 900.F);
    Frame(host, &text);
    Check(text.find("Repeat") != std::string::npos && text.find("Centralized critic") != std::string::npos,
        "a narrow window keeps every box");
    // A log contains even clipped text. Check that the column actually grows for the
    // full update sentence. AutoResizeY uses the previous frame's content height.
    host.model.trained = false;
    host.model.guide = studio::GuideOf(editor::NumbersOf(values), 0, "");
    Frame(host);
    Frame(host);
    float const wrappedHeight = host.columnHeight;
    host.model.guide.updateSentence = "One line.";
    Frame(host);
    Frame(host);
    Check(wrappedHeight > host.columnHeight, "a narrow Overview wraps the update sentence above the boxes");
    io.DisplaySize = previousSize;
    host.state = {};
    host.model.guide = {};
}

/** @brief The figures of the Overview say what they mean, and the block draws them. */
void OverviewFigures()
{
    using Json = nlohmann::ordered_json;
    // When: today, yesterday, then the date.
    std::time_t const now = std::time(nullptr);
    Check(studio::WhenText(now, now).find("today ") == 0, "a journal written today says so");
    Check(studio::WhenText(now - 24 * 60 * 60, now).find("yesterday ") == 0, "a journal written yesterday says so");
    std::string const older = studio::WhenText(now - 5 * 24 * 60 * 60, now);
    Check(older.size() == 16 && older[4] == '-' && older[13] == ':', "an older journal gives its date and time: " + older);

    // BEST: the metric that ranks it, else the share of terminated episodes.
    Check(studio::BestFigure(std::nullopt, "stopped.rate").value == "\xE2\x80\x94", "without BEST the figure is a dash");
    eval::BestRecord best;
    best.update = 4200;
    best.report.successRate = 0.95;
    best.report.aggregates = {{"stopped.rate", 0.875}};
    studio::OverviewFigure const ranked = studio::BestFigure(best, "stopped.rate");
    Check(ranked.value == "0.875" && ranked.note == "stopped.rate \xC2\xB7 update 4200", "the BEST shows the metric that ranks it: " + ranked.note);
    studio::OverviewFigure const builtIn = studio::BestFigure(best, "success_rate");
    Check(builtIn.value == "0.95" && builtIn.note.find("termination rate") == 0,
        "the built-in success_rate counts terminations");
    studio::OverviewFigure const unranked = studio::BestFigure(best, "");
    Check(unranked.value == "0.95" && unranked.note == "termination rate \xC2\xB7 update 4200", "without ranking the BEST shows terminations");
    best.report.successRate = 1.0;
    best.report.aggregates = {{"success.rate", 0.9375}};
    auto const taskSuccess = studio::BestFigure(best, "success.rate");
    Check(taskSuccess.value == "0.938" && studio::BestFigure(best, "success_rate").value == "1"
            && taskSuccess.note.find("success.rate") == 0,
        "a missed ball terminates Pong without counting as a task success");

    // LATEST: the checkpoint and what Train does with it.
    editor::TrainCheckpoint checkpoint;
    checkpoint.update = 4210;
    studio::OverviewFigure const resumes = studio::LatestFigure(checkpoint, editor::TrainStart::Default);
    Check(resumes.value == "4210" && resumes.note == "Train resumes here", "LATEST says where Train resumes");
    // The project itself may ask for it: the launch settings are not named.
    Check(studio::LatestFigure(checkpoint, editor::TrainStart::Fresh).note == "Train starts from scratch.",
        "a start from scratch is said, wherever it was chosen");
    Check(studio::LatestFigure(std::nullopt, editor::TrainStart::Default).value == "\xE2\x80\x94", "without checkpoint the figure is a dash");
    Check(studio::LatestFigure(checkpoint, editor::TrainStart::Default, true).note == "Curriculum completed"
            && studio::LatestFigure(checkpoint, editor::TrainStart::Fresh, true).note.find("from scratch") != std::string::npos,
        "a completed curriculum leaves nothing to resume: LATEST does not promise it");
    Check(studio::LatestFigure(checkpoint, editor::TrainStart::Fresh, false, true).note == "Last save of this training",
        "while it trains, LATEST says nothing about the next Train");

    // Last evaluation.
    runtime::RunLog log;
    Check(studio::EvaluationFigure(log).value == "\xE2\x80\x94", "a run without evaluation shows a dash");
    runtime::EvaluationRecord campaign;
    campaign.update = 4200;
    campaign.suite = "validation";
    campaign.passed = true;
    log.evaluations.push_back(campaign);
    campaign.update = 4300;
    campaign.passed = false;
    log.evaluations.push_back(campaign);
    studio::OverviewFigure const evaluation = studio::EvaluationFigure(log);
    Check(evaluation.value == "failed" && evaluation.note == "validation \xC2\xB7 update 4300", "the last evaluation gives its result, suite and update");

    // Curriculum line: only from a status ppokit-run published.
    Check(!studio::CurriculumLine(Json()) && !studio::CurriculumLine(Json{{"schema", "other/1"}}),
        "without a published status there is no curriculum line");
    Json status = {{"schema", "ppokit.curriculum-status/1"}, {"stage", "downwind"}, {"index", 2U}, {"count", 6U},
        {"window", {{"episodes", 50U}, {"successes", 39U}}}, {"criterion", {{"threshold", 0.92}}}};
    std::optional<studio::OverviewCurriculum> const line = studio::CurriculumLine(status);
    Check(line && line->stage == "Stage 3 of 6: downwind" && line->progress && std::fabs(*line->progress - 0.78F) < 1e-4F
            && line->figures == "78 % / 92 %",
        "the curriculum line gives the stage, the progress and the threshold");
    // The end of the line in a narrow column (the viewer docked beside): the figures are never cut.
    {
        float const font = 16.F;
        studio::CurriculumRow const wide = studio::LayOutCurriculumRow(600.F, 90.F, 8.F, font);
        Check(wide.bar > 0.F && wide.bar <= 600.F - 90.F - 8.F && !wide.figuresBelow, "a wide column has a bar, then the figures");
        studio::CurriculumRow const tight = studio::LayOutCurriculumRow(140.F, 90.F, 8.F, font);
        Check(tight.bar > 0.F && tight.bar + 8.F + 90.F <= 140.F && !tight.figuresBelow,
            "a tight column shortens the bar by the whole width of the figures: " + std::to_string(tight.bar));
        studio::CurriculumRow const narrow = studio::LayOutCurriculumRow(100.F, 90.F, 8.F, font);
        Check(narrow.bar == 0.F && !narrow.figuresBelow, "without room for a bar the figures follow the stage");
        studio::CurriculumRow const none = studio::LayOutCurriculumRow(60.F, 90.F, 8.F, font);
        Check(none.bar == 0.F && none.figuresBelow, "without room for the figures they go on a line of their own, whole");
    }
    status["criterion"]["auto_advance"] = false;
    std::optional<studio::OverviewCurriculum> const held = studio::CurriculumLine(status);
    Check(held && held->stage == "Stage 3 of 6: downwind" && !held->progress && held->figures.empty(),
        "a stage that never passes by itself has no share to reach");
    status["criterion"].erase("auto_advance");
    status["window"]["episodes"] = 0U;
    std::optional<studio::OverviewCurriculum> const empty = studio::CurriculumLine(status);
    Check(empty && !empty->progress && empty->figures.empty(), "before any counted episode the line only names the stage");
    status["completed"] = true;
    std::optional<studio::OverviewCurriculum> const completed = studio::CurriculumLine(status);
    Check(completed && completed->stage == "Completed: all 6 stages passed" && !completed->progress && completed->figures.empty(),
        "a curriculum that passed its last stage says it is completed, and no longer names a stage to pass");

    // The block: everything with a curriculum, no curriculum line without one, nothing when never trained.
    OverviewHost host;
    host.model.trained = true;
    host.model.journal = true;
    host.model.when = "today 06:10";
    host.model.duration = "2 h 04 min";
    host.model.meanReturn.updates = {1., 2., 3.};
    host.model.meanReturn.values = {0.1, 0.4, 0.6};
    host.model.best = ranked;
    host.model.latest = resumes;
    host.model.evaluation = evaluation;
    host.model.curriculum = line;
    std::string text;
    Frame(host, &text);
    for (char const* part : {"Last training", "today 06:10", "2 h 04 min", "Open progress", "Return per episode", "BEST", "0.875",
             "LATEST", "4210", "Train resumes here", "Last evaluation during training", "failed", "Curriculum", "Stage 3 of 6: downwind", "78 % / 92 %"})
    {
        Check(text.find(part) != std::string::npos, std::string("the Overview shows: ") + part);
    }
    Check(text.find("gamma") == std::string::npos && text.find("Actor") == std::string::npos,
        "the Overview shows neither PPO parameters nor the former diagram");
    Click(host, host.link);
    Check(host.openRun, "a click on Open progress is reported");
    host.model.curriculum.reset();
    Frame(host, &text);
    Check(text.find("Curriculum") == std::string::npos && text.find("Stage ") == std::string::npos && text.find("BEST") != std::string::npos,
        "a project without curriculum has no curriculum line");
    host.model.journal = false;
    Frame(host, &text);
    Check(text.find("Trained") != std::string::npos && text.find("curves not on this computer") != std::string::npos
            && text.find("BEST") != std::string::npos && text.find("4210") != std::string::npos
            && text.find("Open progress") == std::string::npos && text.find("Return per episode") == std::string::npos
            && text.find("Last evaluation") == std::string::npos,
        "trained elsewhere: its models, neither curve nor evaluation of a journal that is not here: [" + text + "]");
    host.model.trained = false;
    Frame(host, &text);
    Check(text.find("Not trained yet") != std::string::npos && text.find("Press Train to start.") != std::string::npos
            && text.find("BEST") == std::string::npos && text.find("Open progress") == std::string::npos,
        "never trained: the next step, and no figure: [" + text + "]");
    // Not built: said before anything about training, with one link to the README.md and no command.
    host.model.notBuilt = true;
    host.model.readme = true;
    Frame(host, &text);
    Check(InOrder(text, {"Not built yet", "How to build it"}) && text.find("Not trained yet") == std::string::npos
            && text.find("Press Train to start.") == std::string::npos && text.find("cmake") == std::string::npos,
        "never trained and not built: Not built yet and where to read how: [" + text + "]");
    ImVec2 const link = FindItem(host, "How to build it");
    Check(link.x >= 0.F && !host.openReadme, "the link is there");
    Click(host, link);
    Check(host.openReadme, "a click on How to build it is reported");
    // Trained elsewhere and not built here: its figures stay, and Not built yet with the same link.
    host.model.trained = true;
    Frame(host, &text);
    Check(InOrder(text, {"Trained", "Not built yet", "How to build it"}) && text.find("BEST") != std::string::npos,
        "a trained project that is not built says so under its title: [" + text + "]");
    host.model.trained = false;
    host.model.readme = false;
    Frame(host, &text);
    Check(InOrder(text, {"Not built yet", "Put its libraries beside project.json."}) && FindItem(host, "How to build it").x < 0.F,
        "without a README.md there is no link to it: [" + text + "]");
    host.model.notBuilt = false;

    // No BEST: the figure says how one comes, and why a passing evaluation did not promote one.
    runtime::EvaluationRecord passed;
    passed.suite = "team_validation";
    passed.passed = true;
    Check(studio::NoBestFigure({}, passed).note.find("No suite keeps one. See Evaluation > Suite settings.") != std::string::npos,
        "a project whose suites keep no BEST says so, even after a pass");
    Check(studio::NoBestFigure({"team_confirmation"}, passed).note
            == "No BEST yet: 'team_validation' passed but keeps no BEST; a pass of 'team_confirmation' promotes one.",
        "a pass of a suite that keeps no BEST is not a contradiction: " + studio::NoBestFigure({"team_confirmation"}, passed).note);
    Check(studio::NoBestFigure({"team_validation"}, std::nullopt).note
            == "No BEST yet: a passing evaluation of 'team_validation' promotes one.",
        "before any evaluation, the suite that promotes is named");

    OverviewGuide(host);
}

/** @brief The menu entry of the curriculum opens its page on the stages of the project. */
void CurriculumFromTheMenu(studio::ProjectWindow& window)
{
    using Section = studio::ProjectWindow::Section;
    window.Show(Section::Overview);
    Frame(window);
    OpenPage(window, Section::Curriculum);
    Check(window.Shown() == Section::Curriculum, "the Curriculum entry opens the curriculum");
    std::string rendered;
    Frame(window, &rendered);
    Check(rendered.find("near") != std::string::npos && rendered.find("far") != std::string::npos,
        "the curriculum page renders the real stages");
}

/**
 * @brief After a training the Overview says where the project stands, and the curriculum
 *        line is there only while the project has a curriculum switched on.
 */
void OverviewAfterTraining(std::filesystem::path const& into)
{
    using Section = studio::ProjectWindow::Section;
    std::filesystem::path const folder = CopyReach(into);
    {
        schema::Project project = schema::LoadProject(folder);
        project.externalCurriculumProgress = "checkpoints/curriculum-status.json";
        schema::SaveProject(project);
    }
    {
        studio::ProjectWindow window(folder, {RunnerProgram()});
        Check(window.Launch(schema::ProjectCommand::Train), "Train starts the program: " + window.Status());
        WaitForProgram(window);
        window.Show(Section::Overview);
        Frame(window);
        std::string text;
        Frame(window, &text);
        studio::OverviewModel const model = window.Overview();
        Check(model.trained && model.meanReturn.values.size() == 3 && model.when.find("today ") == 0,
            "after three updates the Overview has the curve of the training: " + model.when);
        Check(model.latest.value == "3" && model.latest.note == "Train resumes here", "LATEST is the checkpoint of update 3");
        Check(model.guide.pipeline.size() == 5 && model.guide.teamAgents == 0 && !model.guide.source.empty(),
            "How it learns is ready, for a single agent, with the source of its numbers: " + model.guide.source);
        Check(model.curriculum && model.curriculum->stage == "Stage 1 of 2: near",
            "the project's curriculum gives its stage: " + (model.curriculum ? model.curriculum->stage : std::string("none")));
        std::string const view = ViewText(text);
        Check(view.find("Last training") != std::string::npos && view.find("LATEST") != std::string::npos
                && view.find("Curriculum") != std::string::npos,
            "the Overview draws the last training and the curriculum line: " + view);

        // Run: the run in one sentence, the viewer, the health line, four tabs, the last console line.
        window.Show(Section::Run);
        Frame(window);
        Frame(window, &text);
        std::string const run = ViewText(text);
        Check(run.find("Update 3 \xC2\xB7 trained") != std::string::npos && run.find("[ Open viewer ]") != std::string::npos,
            "the header of Run sums the run up and offers the viewer: " + run);
        Check(run.find("\nStage 1 of 2: near \xC2\xB7 ") != std::string::npos && run.find(", moves on at 80 %\n") != std::string::npos
                && run.find("curriculum stage") == std::string::npos,
            "the stage of the curriculum has a line of its own under the run, which no width cuts: " + run);
        Check(run.find("Rewards") != std::string::npos && run.find("Learning") != std::string::npos
                && run.find("Probes") != std::string::npos && run.find("Settings") != std::string::npos
                && run.find("Reward weights") == std::string::npos && run.find("PPO \\") == std::string::npos,
            "Run has four tabs: Rewards, Learning, Probes, Settings: " + run);
        Check(run.find("Return per episode") != std::string::npos && run.find("Where the return comes from") != std::string::npos,
            "Rewards opens on the return and where it comes from");
        std::vector<std::string> const written = window.ConsoleLines();
        Check(written.size() > 1 && written.back() == "< exit code 0" && run.find("< exit code") == std::string::npos
                && run.find(written[written.size() - 2].substr(0, 12)) != std::string::npos && run.find("Open console") != std::string::npos,
            "the last line the program wrote closes the page, with the link that opens it: " + run);
        window.Dashboard().SelectTab(studio::TrainingDashboardView::Tab::Learning);
        Frame(window);
        Frame(window, &text);
        Check(ViewText(text).find("Is the policy changing at a safe pace?") != std::string::npos,
            "Learning asks its questions on the journal of the project: " + ViewText(text));
        window.Dashboard().SelectTab(studio::TrainingDashboardView::Tab::Rewards);
        window.OpenTrainingSetting("critic_learning_rate");
        Check(window.Shown() == Section::Training && window.Training() != nullptr && window.Training()->AdvancedShown()
                && window.Training()->Focused() == std::optional<core::PpoParameter>(core::PpoParameter::CriticLearningRate),
            "a verdict link opens Training on its setting, advanced settings open");
        Frame(window);
        window.Training()->SetAdvancedShown(false);

        // Console: every line, those about evaluations, the warnings; a search; Clear.
        using Filter = studio::ProjectWindow::ConsoleFilter;
        Check(window.Launch(schema::ProjectCommand::Evaluate), "Evaluate starts the program: " + window.Status());
        WaitForProgram(window);
        std::vector<std::string> const lines = window.ConsoleLines();
        std::vector<std::size_t> const evaluations = window.ConsoleShown(Filter::Evaluations, "");
        Check(window.ConsoleShown(Filter::All, "").size() == lines.size() && !evaluations.empty()
                && evaluations.size() < lines.size(),
            "the console has the lines of the training and of the evaluation; some are about evaluations");
        bool about = true;
        for (std::size_t const line : evaluations)
        {
            about = about && (lines[line].find("evaluation") != std::string::npos || lines[line].find("BEST") != std::string::npos);
        }
        Check(about, "the Evaluations tab keeps the lines about campaigns and the BEST");
        std::vector<std::size_t> const exits = window.ConsoleShown(Filter::All, "EXIT CODE");
        Check(exits.size() == 2 && lines[exits.front()].find("< exit code") == 0,
            "the search keeps the lines that hold the text, whatever the case");
        window.Show(Section::Console);
        Frame(window);
        Frame(window, &text);
        std::string const console = ViewText(text);
        Check(console.find("Console") != std::string::npos && console.find("[ Copy ]") != std::string::npos && console.find("[ Clear ]") != std::string::npos
                && console.find("[x] Follow the end") != std::string::npos
                && console.find("All \xC2\xB7 " + std::to_string(lines.size())) != std::string::npos
                && console.find("Evaluations \xC2\xB7 " + std::to_string(evaluations.size())) != std::string::npos
                && console.find("Warnings \xC2\xB7 " + std::to_string(window.ConsoleShown(Filter::Warnings, "").size()))
                    != std::string::npos,
            "the Console page has its actions and its three tabs with their counts: " + console);
        Check(console.find(lines[evaluations.front()]) != std::string::npos && console.find(lines.front()) != std::string::npos,
            "All lists every line");
        window.FilterConsole(Filter::Evaluations, "");
        Frame(window, &text);
        Check(ViewText(text).find(lines[evaluations.front()]) != std::string::npos
                && ViewText(text).find(lines.front()) == std::string::npos,
            "Evaluations leaves the other lines out: " + ViewText(text));
        window.FilterConsole(Filter::All, "no such text anywhere");
        Frame(window, &text);
        Check(ViewText(text).find("No line matches this filter and this search.") != std::string::npos,
            "a search without match says so");
        window.FilterConsole(Filter::All, "");
        Frame(window);
        Click(window, studio::ViewActionCenter(1));
        Frame(window, &text);
        Check(window.ConsoleLines().empty() && ViewText(text).find("Nothing yet") != std::string::npos,
            "Clear empties the console");
    }
    {
        schema::Project project = schema::LoadProject(folder);
        schema::SetCurriculumEnabled(project, false);
    }
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(Section::Overview);
    Frame(window);
    std::string text;
    Frame(window, &text);
    Check(window.Overview().trained && !window.Overview().curriculum && ViewText(text).find("Curriculum") == std::string::npos,
        "with its curriculum switched off the Overview has no curriculum line");
}

/** @brief The text of the curriculum page of a project, read again from its files. */
std::string CurriculumPage(std::filesystem::path const& folder)
{
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(studio::ProjectWindow::Section::Curriculum);
    Frame(window);
    std::string rendered;
    Frame(window, &rendered);
    return rendered;
}

/** @brief Select the actual tab by mouse, without relying on fixed font sizes or window coordinates. */
std::string TaskTab(studio::ProjectWindow& window, std::string const& name, ImGuiID* scope = nullptr)
{
    window.Show(studio::ProjectWindow::Section::Task);
    Frame(window);
    Frame(window);
    auto& context = *ImGui::GetCurrentContext();
    for (int i = 0; i < context.TabBars.GetMapSize(); ++i)
    {
        auto* bar = context.TabBars.TryGetMapData(i);
        if (!bar || bar->CurrFrameVisible != context.FrameCount || bar->Tabs.Size != 3
            || std::string(ImGui::TabBarGetTabName(bar, &bar->Tabs[0])) != "Observations"
            || std::string(ImGui::TabBarGetTabName(bar, &bar->Tabs[1])) != "Actions"
            || std::string(ImGui::TabBarGetTabName(bar, &bar->Tabs[2])) != "Rewards") continue;
        for (auto& tab : bar->Tabs)
        {
            if (ImGui::TabBarGetTabName(bar, &tab) != name) continue;
            if (scope) *scope = tab.ID;
            if (bar->VisibleTabId != tab.ID)
                Click(window, ImVec2(bar->BarRect.Min.x + tab.Offset - bar->ScrollingAnim + tab.Width * 0.5F,
                    bar->BarRect.GetCenter().y));
            std::string page;
            Frame(window, &page);
            return page;
        }
    }
    Check(false, "Task offers Observations, Actions and Rewards in order: " + name);
    return {};
}

/**
 * @brief The Task page changes the kind of an action: task.json is rewritten, the project is
 *        reloaded with the new kind, and the confirmation names the saved models it invalidates.
 */
void ActionKindEditing(std::filesystem::path const& folder)
{
    CopyReach(folder);
    std::filesystem::create_directories(folder / "checkpoints");
    std::ofstream(folder / "checkpoints" / "latest.ppokit") << "a model saved for the continuous action";
    studio::ProjectWindow window(folder, {RunnerProgram()});
    ImGuiID scope = 0;
    auto const observations = TaskTab(window, "Observations", &scope);
    auto const original = ReadText(window.Project().Task());
    auto& io = ImGui::GetIO();
    auto const size = io.DisplaySize;
    io.DisplaySize = ImVec2(640.F, 480.F);
    Frame(window);
    Frame(window);
    ImVec2 const add = FindItem(window, "+ Add observation", scope);
    Check(add.x >= 0.F, "an observation can be added from a compact window");
    if (add.x >= 0.F)
    {
        Click(window, add);
        Check(!ImGui::GetCurrentContext()->OpenPopupStack.empty(), "adding opens an editor");
        io.AddKeyEvent(ImGuiKey_Escape, true);
        Frame(window);
        io.AddKeyEvent(ImGuiKey_Escape, false);
        Frame(window);
        Check(ImGui::GetCurrentContext()->OpenPopupStack.empty() && ReadText(window.Project().Task()) == original
                && !window.Unsaved(), "Escape cancels the draft without changing a byte");
    }
    io.DisplaySize = size;
    auto const rewards = TaskTab(window, "Rewards");
    auto page = TaskTab(window, "Actions");
    Check(observations.find("The agent sees") != std::string::npos && observations.find("+ Add observation") != std::string::npos
            && rewards.find("It is rewarded for") != std::string::npos && rewards.find("+ Add reward") != std::string::npos
            && page.find("The agent controls") != std::string::npos && page.find("+ Add action") != std::string::npos
            && page.find("(read-only)") == std::string::npos && page.find("Continuous") != std::string::npos
            && page.find("Edit") != std::string::npos && page.find("Validated schema") == std::string::npos,
        "the three Task tabs offer editing, 'move' being continuous: " + page);
    for (auto const* tab : std::initializer_list<std::string const*>{&observations, &rewards, &page})
        Check(tab->find("Check environment") != std::string::npos && tab->find("Open task.json") != std::string::npos
                && InOrder(*tab, {"It is judged on", "Evaluation", "Show details"}),
            "common Task controls remain available from every tab: " + *tab);

    auto const manifest = window.Project().Manifest();
    auto const savedManifest = ReadText(manifest);
    std::ofstream(manifest, std::ios::binary) << savedManifest << '\n';
    Check(!window.ChangeActionMap({"move"}, "none") && window.Status().find("project changed") != std::string::npos
            && ReadText(window.Project().Task()) == original, "a changed project prevents writing the previous task");
    std::ofstream(manifest, std::ios::binary) << savedManifest;

    Check(!window.ChangeActionKind("flaps", ppokit::editor::ActionKind{schema::ActionHead::Bernoulli})
            && window.Status().find("no action group 'flaps'") != std::string::npos,
        "an unknown action is refused with the reason, and task.json is kept");
    std::string const before = ReadOrderedJson(folder / "task.json").dump();
    Check(ReadOrderedJson(folder / "task.json").at("actions").at("move").at("head") == "gaussian",
        "the refused change left the action continuous");

    Check(window.ChangeActionKind("move", ppokit::editor::ActionKind{schema::ActionHead::Bernoulli})
            && window.Status().find("'move' is now on/off") != std::string::npos
            && window.Status().find("Rebuild the environment library") != std::string::npos,
        "a change of kind is saved and says what to do next: " + window.Status());
    auto const saved = ReadOrderedJson(folder / "task.json");
    Check(saved.at("actions").at("move").at("head") == "bernoulli" && !saved.at("actions").at("move").contains("bounds")
            && saved.dump() != before,
        "task.json holds the on/off action, without the bounds of the continuous one");
    Frame(window, &page);
    Check(page.find("On/off") != std::string::npos && page.find("+ Add action") != std::string::npos,
        "the reloaded Task page stays on Actions and shows the new kind: " + page);
    auto const models = ppokit::editor::ModelsBoundToTask(window.Project());
    Check(models.size() == 1 && models.front().filename() == "latest.ppokit",
        "the confirmation can name the saved model the change invalidates");

    // The actor still has its Gaussian head: Train starts nothing and names the block to change.
    bool const started = window.Launch(schema::ProjectCommand::Train);
    Check(!started && !window.Running() && window.Shown() == studio::ProjectWindow::Section::Network
            && window.Status().rfind("Nothing was started: the network has a problem. Block ", 0) == 0
            && window.Status().find("the task has no Gaussian action") != std::string::npos,
        "training with the head of the former kind is refused, and the block to change is named: " + window.Status());
    Check(!std::filesystem::exists(folder / "checkpoints" / "policy.ppokit"), "and no policy was written");
}

/**
 * @brief "Find good settings" from end to end: the search started from the window on a tiny
 *        budget, its progress and its leaderboard on the Training page, then Apply, which
 *        writes the winner into training.json, keeps the former file and shows the new values.
 */
void FindGoodSettings(std::filesystem::path const& folder, std::vector<std::filesystem::path> const& programs)
{
    using Section = studio::ProjectWindow::Section;
    using State = studio::TuneModel::State;
    constexpr std::uint64_t TinyBudget = 3;
    CopyReach(folder);
    studio::ProjectWindow window(folder, programs);
    window.Show(Section::Training);
    std::string page;
    Frame(window);
    Frame(window, &page);
    Check(window.Training() != nullptr && window.Training()->Tune() != nullptr
            && window.Training()->Tune()->Model().state == State::NotSearched
            && page.find("Find good settings") != std::string::npos,
        "the Training page offers to find good settings: " + page);
    Check(!window.ApplyTune() && window.Status().find("no search yet") != std::string::npos,
        "nothing is applied before a search: " + window.Status());

    std::string const before = ReadText(folder / "training.json");
    // Stopped by the user: the top bar says Stop, and the end is no error whatever the exit code.
    constexpr std::uint64_t LongBudget = 100000;
    Check(window.LaunchTune(LongBudget), "a long search starts: " + window.Status());
    Frame(window);
    Frame(window, &page);
    Check(page.find("[ Stop ]") != std::string::npos && page.find("[ Kill ]") == std::string::npos,
        "the top bar offers Stop for a search: " + page);
    window.Kill();
    WaitForProgram(window);
    Check(!window.SearchingSettings() && window.Status() == "Search stopped; your settings are unchanged."
            && !window.StatusIsError() && ReadText(folder / "training.json") == before,
        "a search stopped by the user is not reported as an error: " + window.Status());
    std::filesystem::remove_all(folder / "checkpoints" / "tune");
    // One change on several seeds: the same way, on copies, with a verdict at the end.
    editor::SeedTrial trial;
    trial.current = window.Training()->Document().Values()[trial.parameter];
    trial.tried = 2.0 * trial.current;
    trial.updates = 1;
    trial.seeds = 6;
    trial.suite = window.Evaluation()->Document().Suites().front().name;
    Check(window.LaunchTrial(trial) && window.TryingChange() && !window.SearchingSettings(),
        "a trial starts ppokit-run sweep: " + window.Status());
    Check(!window.LaunchTrial(trial) && window.TryingChange(), "a second trial is refused and the first goes on");
    WaitForProgram(window);
    Frame(window);
    Frame(window, &page);
    editor::SeedTrialResult const& tried = window.Training()->Trial()->LastResult();
    Check(!window.TryingChange() && window.Status() == "The trial finished." && tried.better + tried.worse + tried.equal == 6
            && page.find(editor::DescribeSeedTrial(tried, "Learning rate").headline) != std::string::npos,
        "the Training page gives the verdict of the trial: " + window.Status() + " / " + page);
    Check(ReadText(folder / "training.json") == before, "a trial leaves training.json as it was");
    Check(window.LaunchTune(TinyBudget) && window.SearchingSettings(), "the search starts ppokit-run tune: " + window.Status());
    Check(!window.CanLaunch(schema::ProjectCommand::Train), "nothing else starts while the search runs");
    Frame(window);
    Frame(window, &page);
    Check(window.Training()->Tune()->Model().state == State::Searching && page.find("Searching") != std::string::npos,
        "the Training page shows the search in progress: " + page);
    WaitForProgram(window);
    Check(!window.SearchingSettings() && window.Status() == "The search of settings finished.",
        "the end of the search is said: " + window.Status());
    bool asked = false;
    bool ranked = false;
    for (std::string const& line : window.ConsoleLines())
    {
        asked = asked || (line.rfind("> ", 0) == 0 && line.find(" tune --project ") != std::string::npos
            && line.find("--budget-updates 3") != std::string::npos);
        ranked = ranked || line.find("Rung 3/3") != std::string::npos;
    }
    Check(asked && ranked, "the Console holds the command and its three rungs");
    Check(ReadText(folder / "training.json") == before && !std::filesystem::exists(folder / "training.json.before-tune"),
        "the search leaves training.json as it was");

    Frame(window);
    Frame(window, &page);
    studio::TuneModel const model = window.Training()->Tune()->Model();
    Check((model.state == State::WinnerReady || model.state == State::CurrentWon || model.state == State::NoClearWinner)
            && model.rows.size() > 3
            && model.columns.size() == 3 && page.find("Ranked by") != std::string::npos,
        "the page then shows the outcome and the leaderboard: " + page);
    editor::TuneDocument const document = editor::ReadTuneDocument(folder / "checkpoints");
    if (model.state != State::WinnerReady)
    {
        Check(!window.ApplyTune() && window.Status().find("nothing to apply") != std::string::npos
                && ReadText(folder / "training.json") == before,
            "when the current settings won, Apply changes nothing: " + window.Status());
        return;
    }
    editor::TuneChange const change = editor::TuneWinner(document)->candidate.changes.front();
    Check(window.ApplyTune() && window.Status().find("Applied the settings of '" + document.winner + "'") == 0,
        "Apply writes the winner: " + window.Status());
    Check(ReadText(folder / "training.json.before-tune") == before, "the former training.json is kept beside it");
    Check(window.Training()->Document().Values()[change.parameter] == change.to && !window.Training()->Dirty(),
        "the Training page shows the applied value, saved");
    Check(!window.ApplyTune() && window.Status().find("already holds") != std::string::npos,
        "applying twice is refused: " + window.Status());
    Check(window.CanLaunch(schema::ProjectCommand::Train), "the project trains with the applied settings");
}

/**
 * @brief The Time machine from end to end: "Keep learning history", Train, then Build timeline;
 *        the page goes from "no history" to the snapshots kept, then to their scores.
 */
void TimeMachineFromTraining(std::filesystem::path const& folder, std::vector<std::filesystem::path> const& programs)
{
    using Section = studio::ProjectWindow::Section;
    using State = studio::TimeMachineModel::State;
    CopyReach(folder);
    studio::ProjectWindow window(folder, programs);
    window.Show(Section::TimeMachine);
    std::string page;
    Frame(window);
    Frame(window, &page);
    Check(window.TimeMachine().Model().state == State::NoHistory && page.find("No learning history yet.") != std::string::npos
            && page.find("Keep learning history") != std::string::npos,
        "before any training the Time machine says how to get a history: " + page);

    window.Launching().keepHistory = true;
    window.Launching().historyEvery = 1;
    Check(window.Launch(schema::ProjectCommand::Train), "Train starts the program: " + window.Status());
    WaitForProgram(window);
    bool asked = false;
    for (std::string const& line : window.ConsoleLines())
    {
        asked = asked || (line.rfind("> ", 0) == 0 && line.find("--history-every 1") != std::string::npos);
    }
    Check(asked, "with the box checked, Train asks ppokit-run for the learning history");
    window.Show(Section::TimeMachine);
    Frame(window);
    Frame(window, &page);
    Check(window.TimeMachine().Model().state == State::NoTimeline
            && page.find("4 snapshots kept, from update 0 to update 3") != std::string::npos
            && page.find("No timeline of 'reach_smoke' yet.") != std::string::npos,
        "after the training the page says which snapshots were kept: " + page);

    Check(window.LaunchTimeline(window.TimeMachine().Model().SuiteName()) && window.BuildingTimeline(),
        "Build timeline starts ppokit-run timeline: " + window.Status());
    Check(!window.CanLaunch(schema::ProjectCommand::Train), "nothing else starts while the timeline is built");
    Check(window.Shown() == Section::TimeMachine, "the page stays shown while the timeline is built");
    WaitForProgram(window);
    Check(!window.BuildingTimeline() && window.Status() == "The timeline build finished.",
        "the end of the build is said: " + window.Status());
    Frame(window);
    Frame(window, &page);
    studio::TimeMachineModel const& model = window.TimeMachine().Model();
    Check(model.state == State::Ready && model.points.size() == 4 && model.points.front().update == 0
            && model.points.back().update == 3 && !model.Outdated() && model.problems.empty(),
        "the page then shows one point per snapshot, and the timeline matches the suite and the task as the Studio "
        "has them: " + page);
    Check(page.find("4 snapshots played on 'reach_smoke'") != std::string::npos,
        "and what was played: " + page);

    // A gate tightened in Evaluation: the scores and pass marks shown are the former suite's.
    editor::EvaluationDocument& suites = window.Evaluation()->Document();
    for (std::size_t index = 0; index < suites.Suites().size(); ++index)
    {
        if (suites.Suites()[index].name == "reach_smoke") suites.Suite(index).gates.front().threshold += 1.0;
    }
    Frame(window);
    Frame(window, &page);
    Check(window.TimeMachine().Model().staleness == editor::TimelineStaleness::SuiteChanged
            && page.find("The suite 'reach_smoke' changed since this timeline was built") != std::string::npos,
        "an edited suite makes the timeline outdated, and the page says why: " + page);
    suites.Revert();
    Frame(window);
    Check(!window.TimeMachine().Model().Outdated(), "the suite as it was: the timeline is current again");
    Check(std::filesystem::exists(folder / "checkpoints" / "timeline" / "reach_smoke" / "timeline.json"),
        "the timeline is where ppokit-run writes it");
}

/** @brief Polls the window (as frames do) until `done` holds, at most `limit`. */
template<typename Done>
bool PollUntil(studio::ProjectWindow& window, Done done, std::chrono::milliseconds limit)
{
    auto const deadline = std::chrono::steady_clock::now() + limit;
    while (!done() && std::chrono::steady_clock::now() < deadline)
    {
        Frame(window);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return done();
}

#if defined(PPOKIT_TEST_VIEW) && !defined(_WIN32)
/** @brief The lines a fake viewer wrote: one per start, its arguments. */
std::vector<std::string> ViewerStarts(std::filesystem::path const& log)
{
    std::vector<std::string> lines;
    std::ifstream stream(log);
    for (std::string line; std::getline(stream, line);)
    {
        lines.push_back(line);
    }
    return lines;
}

/**
 * @brief Play, then Play again (Flip A/B) while the first viewer is open: the first is ended,
 *        and the second starts once it has exited, never "a program is already running".
 * @details A long-lived shell script stands for ppokit-viewer and writes its arguments at each
 *          start; the project gets an observer of the test Visualiseur so that Play has a view.
 */
void ReplayViewerRelaunch(std::filesystem::path const& folder)
{
    CopyReach(folder);
    // The test view draws points ({N, 2}): the world of the copy is a set of two points.
    auto task = ReadOrderedJson(folder / "task.json");
    task["world"] = nlohmann::ordered_json::parse(R"({"dots": {"set": {"capacity": 2, "fields": ["x", "y"]}}})");
    WriteOrderedJson(folder / "task.json", task);
    auto network = ReadOrderedJson(folder / "network.json");
    network["components"] = {PPOKIT_TEST_VIEW};
    network["observers"] = nlohmann::ordered_json::parse(R"({"nodes": {
        "target": {"type": "input", "from": "world.dots"},
        "watch": {"type": "component:dots@1", "config": {"port": 47000, "rate": 30}}},
        "edges": [["target", "watch.points"]]})");
    WriteOrderedJson(folder / "network.json", network);
    std::filesystem::path const log = folder / "viewer-starts.txt";
    std::filesystem::path const fakeViewer = folder / "ppokit-viewer";
    std::ofstream(fakeViewer) << "#!/bin/sh\necho \"$@\" >> '" << log.string() << "'\nexec sleep 30\n";
    std::filesystem::permissions(fakeViewer, std::filesystem::perms::owner_all, std::filesystem::perm_options::add);

    studio::ProjectWindow window(folder, {RunnerProgram(), fakeViewer});
    studio::ReplayRequest first;
    first.replays = {{folder / "a.ppkr", "update 0"}, {folder / "b.ppkr", "update 10"}};
    studio::ReplayRequest flipped = first;
    flipped.first = 1;
    Check(window.OpenReplayViewer(first) && window.ViewerRunning() && !window.ReplayViewerPending(),
        "Play opens the viewer: " + window.Status());
    Check(PollUntil(window, [&] { return ViewerStarts(log).size() == 1; }, std::chrono::seconds(5)),
        "the first viewer started");
    Check(window.OpenReplayViewer(flipped) && window.Status().find("already running") == std::string::npos,
        "Play again while a viewer is open is accepted: " + window.Status());
    Check(PollUntil(window, [&] { return !window.ReplayViewerPending(); }, std::chrono::seconds(5))
            && window.ViewerRunning(),
        "the new viewer starts once the previous one has exited: " + window.Status());
    Check(window.Status().find("Replay of update 10 opened.") != std::string::npos,
        "the status names the replay shown first: " + window.Status());
    Check(PollUntil(window, [&] { return ViewerStarts(log).size() == 2; }, std::chrono::seconds(5))
            && ViewerStarts(log).back().find("--replay-start 1") != std::string::npos,
        "the second viewer got the second request");
    // Two requests in a row while one waits: the last one wins, and a single viewer starts.
    Check(window.OpenReplayViewer(first) && window.OpenReplayViewer(flipped), "two quick requests are accepted");
    Check(PollUntil(window, [&] { return !window.ReplayViewerPending(); }, std::chrono::seconds(5)),
        "the waiting request starts");
    Check(PollUntil(window, [&] { return ViewerStarts(log).size() == 3; }, std::chrono::seconds(5))
            && ViewerStarts(log).back().find("--replay-start 1") != std::string::npos,
        "only the last request started a viewer");
    window.ReadyToClose();
    PollUntil(window, [&] { return !window.ViewerRunning(); }, std::chrono::seconds(5));
}
#endif

/**
 * @brief The curriculum ppokit-run executes is a list of stages; the page says where the
 *        training stands in it, and nothing about the file but the link that opens it.
 */
void CommonCurriculumPage(std::filesystem::path const& folder)
{
    CopyReach(folder);
    auto project = schema::LoadProject(folder);
    project.externalCurriculumProgress = "checkpoints/curriculum-status.json";
    schema::SaveProject(project);

    std::string page = CurriculumPage(folder);
    Check(InOrder(page, {"[ 1  near ]", "[ 2  far ]", "Stage 1 \xC2\xB7 near"})
            && page.find(" \xC2\xB7 now") == std::string::npos,
        "the stages are listed in training order; before a training none is marked: " + page);
    Check(page.find("Moves on when { 80 } % of { 50 } episodes succeed.") != std::string::npos
            && page.find("This stage sets") != std::string::npos
            && page.find("| Start distance | from { 0.2 } to { 0.5 } |") != std::string::npos
            && page.find("{ 1.5 }") == std::string::npos && page.find("| Source |") == std::string::npos,
        "the selected stage says its promotion rule as a sentence and shows only what it sets: the two ends of a "
        "range the task declares read \"from\" and \"to\": " + page);
    Check(page.find("For every stage") == std::string::npos && page.find("Schema") == std::string::npos
            && page.find("ppokit.curriculum/1") == std::string::npos && page.find("| Id |") == std::string::npos
            && page.find("reach-distance") == std::string::npos,
        "what only the file format needs (its schema, its id) is not on the page: " + page);
    Check(page.find("Not started yet.") != std::string::npos, "before a training, the page says nothing has progressed");
    Check(page.find("[x] Use a curriculum") != std::string::npos && page.find("[ Revert ] [ Save ]") != std::string::npos,
        "the page has its header, with Revert and Save, and its switch: " + page);
    Check(page.find("Open the file") != std::string::npos && page.find("curriculum.json") == std::string::npos
            && page.find("Copy the path") == std::string::npos && page.find("Read the file again") == std::string::npos
            && page.find("\nFile") == std::string::npos,
        "of the file the page keeps one link, at its end, and no section: " + page);

    // Curriculum switched off: the header, the switch and the explanation; the stages are kept but not shown.
    {
        auto switched = schema::LoadProject(folder);
        schema::SetCurriculumEnabled(switched, false);
    }
    page = CurriculumPage(folder);
    Check(page.find("[ ] Use a curriculum") != std::string::npos
            && page.find("1  near") == std::string::npos && page.find("Moves on") == std::string::npos,
        "a curriculum switched off shows only its switch: " + page);
    {
        auto switched = schema::LoadProject(folder);
        schema::SetCurriculumEnabled(switched, true);
    }

    std::filesystem::create_directories(folder / "checkpoints");
    WriteOrderedJson(folder / "checkpoints" / "curriculum-status.json", nlohmann::ordered_json::parse(R"({
        "schema": "ppokit.curriculum-status/1", "plan": "reach-distance", "stage": "far", "active_stage": "far",
        "index": 1, "count": 2, "completed": false, "window": {"episodes": 31, "successes": 22},
        "updates": {"stage_start": 40, "last": 52},
        "criterion": {"source": "episode", "threshold": 0.8, "window": 50, "updates": 0, "suite": "", "metric": "success",
            "auto_advance": true, "max_seconds": 0.0},
        "last_evaluation": "", "reason": "Maintained: 22/31 successes; validation requires 80% over 50 episodes."})"));
    page = CurriculumPage(folder);
    Check(page.find("Stage 2 of 2: far 71 % success over 31 of 50 episodes\n") != std::string::npos
            && page.find("Current window") == std::string::npos && page.find("Last decision") == std::string::npos
            && page.find("Show the progress file") == std::string::npos,
        "where the training stands is one line: the stage and the share of its episodes that succeed: " + page);
    Check(page.find("The curriculum is completed when { 80 } % of { 50 } episodes succeed.") != std::string::npos
            && page.find("Moves on") == std::string::npos,
        "nothing follows the last stage: its rule says what completes the curriculum: " + page);
    Check(InOrder(page, {"[ 1  near ]", "[ 2  far \xC2\xB7 now ]"})
            && page.find("Stage 2 \xC2\xB7 far training is at this stage") != std::string::npos
            && page.find("| Start distance | from { 0.5 } to { 1.5 } |") != std::string::npos && page.find("{ 0.2 }") == std::string::npos,
        "the stage training is at is marked in the list and shown first: " + page);
    {
        studio::ProjectWindow window(folder, {RunnerProgram()});
        window.Show(studio::ProjectWindow::Section::Curriculum);
        Frame(window);
        ImVec2 const first = FindItem(window, "###stage-0");
        ImVec2 const second = FindItem(window, "###stage-1");
        Check(first.x >= 0.F && first.x == second.x && first.y < second.y, "wide windows offer a vertical list of stages");
        if (first.x >= 0.F) Click(window, first);
        std::string chosen;
        Frame(window, &chosen);
        Check(chosen.find("Stage 1 \xC2\xB7 near") != std::string::npos
                && chosen.find("[ 2  far \xC2\xB7 now ]") != std::string::npos
                && chosen.find("| Start distance | from { 0.2 } to { 0.5 } |") != std::string::npos
                && chosen.find("Moves on when { 80 } % of { 50 } episodes succeed.") != std::string::npos
                && chosen.find("training is at this stage") == std::string::npos,
            "another stage can be looked at: " + chosen);
        Check(!window.Unsaved(), "looking at a stage changes nothing");
    }

    // Every stage passed: the page says so, and no stage is marked as the one being trained.
    {
        auto status = ReadOrderedJson(folder / "checkpoints" / "curriculum-status.json");
        status["completed"] = true;
        status["window"] = {{"episodes", 0}, {"successes", 0}};
        WriteOrderedJson(folder / "checkpoints" / "curriculum-status.json", status);
        page = CurriculumPage(folder);
        Check(page.find("Completed: all 2 stages passed\n") != std::string::npos && page.find(" \xC2\xB7 now") == std::string::npos
                && page.find("Stage 2 of 2") == std::string::npos && page.find("training is at this stage") == std::string::npos,
            "a completed curriculum says it is completed, not that a stage is in progress: " + page);

        status["plan"] = "another-plan";
        WriteOrderedJson(folder / "checkpoints" / "curriculum-status.json", status);
        page = CurriculumPage(folder);
        Check(page.find("does not match this curriculum") != std::string::npos
                && page.find("Completed:") == std::string::npos && page.find("2 / 2 passed") == std::string::npos,
            "a different plan with the same length cannot mark the stages passed: " + page);
        status["plan"] = "reach-distance";
        status["completed"] = false;
        status["count"] = 3;
        WriteOrderedJson(folder / "checkpoints" / "curriculum-status.json", status);
        page = CurriculumPage(folder);
        Check(page.find("does not match this curriculum") != std::string::npos && page.find(" \xC2\xB7 now") == std::string::npos,
            "a status with another stage count cannot select a current stage: " + page);

        status["count"] = 2;
        status["index"] = 0;
        status["stage"] = status["active_stage"] = "near";
        status["completed"] = true;
        WriteOrderedJson(folder / "checkpoints" / "curriculum-status.json", status);
        page = CurriculumPage(folder);
        Check(page.find("does not match this curriculum") != std::string::npos
                && page.find("Completed:") == std::string::npos && page.find("2 / 2 passed") == std::string::npos,
            "only the final stage can complete a plan: " + page);
    }

    WriteOrderedJson(folder / "checkpoints" / "curriculum-status.json",
        nlohmann::ordered_json::parse(R"({"schema": "another/1", "stage": 3})"));
    page = CurriculumPage(folder);
    Check(page.find("not a curriculum status") != std::string::npos && page.find(" of 2: ") == std::string::npos
            && page.find(" \xC2\xB7 now") == std::string::npos
            && page.find("[ 1  near ]") != std::string::npos,
        "an unknown progress file is said to be unknown, never read as a stage; the stages stay shown: " + page);

    // A file that reads but that ppokit-run would refuse: the page and the menu say so, with its message.
    auto refused = ReadOrderedJson(folder / "curriculum.json");
    refused["stages"][0]["promotion"]["window"] = 0;
    WriteOrderedJson(folder / "curriculum.json", refused);
    {
        studio::ProjectWindow window(folder, {RunnerProgram()});
        window.Show(studio::ProjectWindow::Section::Curriculum);
        Frame(window);
        std::string text;
        Frame(window, &text);
        Check(text.find("ppokit-run would refuse this curriculum.") != std::string::npos
                && text.find("invalid episode criterion of stage 'near'") != std::string::npos
                && text.find("[ 1  near ]") == std::string::npos,
            "a curriculum ppokit-run would refuse is reported with its message: " + text);
        Check(window.IssueText(studio::ProjectWindow::Section::Curriculum).find("ppokit-run would refuse this curriculum.") == 0,
            "and the Curriculum entry of the menu carries the problem");
    }
}

/**
 * @brief The values a stage sets and the numbers of its rule are changed in the page. Save
 *        checks the file as a training would find it, and writes nothing it would refuse.
 */
void CommonCurriculumEditing(std::filesystem::path const& folder)
{
    using Section = studio::ProjectWindow::Section;
    CopyReach(folder);
    std::filesystem::path const file = folder / "curriculum.json";
    nlohmann::ordered_json const original = ReadOrderedJson(file);
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(Section::Curriculum);
    Frame(window);
    studio::ScenarioView& view = window.Scenario();
    Check(view.CurriculumEditable() && view.CanEditExternal("/stages/0/payload/start_distance/1")
            && view.CanEditExternal("/stages/0/promotion/threshold") && view.CanEditExternal("/stages/1/promotion/window"),
        "what a stage sets and the numbers of its rule can be changed in the page");
    Check(!view.CanEditExternal("/stages/0/name") && !view.CanEditExternal("/id")
            && !view.CanEditExternal("/stages/0/promotion/metric") && !view.SetExternalScalar("/stages/0/name", "close"),
        "names and what the rule counts stay with the file");

    // A value that cannot be one is refused as it is typed, in plain words.
    Check(!view.SetExternalScalar("/stages/0/promotion/threshold", 1.5)
            && view.Status() == "The share of episodes that must succeed is between 1 and 100 %.",
        "a share of episodes above 100 % is refused: " + view.Status());
    Check(!view.SetExternalScalar("/stages/0/promotion/threshold", 0.0)
            && view.Status() == "The share of episodes that must succeed is between 1 and 100 %." && !window.Unsaved(),
        "a share of 0 %, which every episode passes, is never taken: " + view.Status());
    Check(!view.SetExternalScalar("/stages/0/promotion/window", std::uint64_t{0}) && view.Status() == "At least 1 episode is counted.",
        "a window without episode is refused: " + view.Status());
    Check(!view.SetExternalScalar("/stages/0/payload/start_distance/1", "far") && view.Status() == "A number is expected."
            && !window.Unsaved(),
        "a text is not taken for a number, and a refused value changes nothing: " + view.Status());

    Check(view.SetExternalScalar("/stages/0/promotion/threshold", 0.9)
            && view.SetExternalScalar("/stages/0/promotion/window", std::uint64_t{40})
            && view.SetExternalScalar("/stages/0/payload/start_distance/1", 0.6) && window.Unsaved(),
        "the threshold, the window and a value of the list a stage sets are changed: " + view.Status());
    std::string page;
    Frame(window, &page);
    Check(page.find("Moves on when { 90 } % of { 40 } episodes succeed.") != std::string::npos
            && page.find("| Start distance | from { 0.2 } to { 0.6 } |") != std::string::npos,
        "the page shows the changed values, the threshold in percent: " + page);
    Check(ReadOrderedJson(file) == original, "nothing is written before Save");
    Click(window, studio::ViewActionCenter(1));
    Check(!window.Unsaved() && view.Status() == "Curriculum saved.", "Save, in the header of the page, writes the curriculum: " + view.Status());
    nlohmann::ordered_json expected = original;
    expected["stages"][0]["promotion"]["threshold"] = 0.9;
    expected["stages"][0]["promotion"]["window"] = 40U;
    expected["stages"][0]["payload"]["start_distance"][1] = 0.6;
    Check(ReadOrderedJson(file) == expected, "the file holds the changed values, and the rest as it was");
    runtime::OrchestrationPlan const plan = runtime::LoadOrchestrationPlan(file);
    Check(plan.stages.size() == 2 && plan.stages[0].promotion.window == 40 && std::fabs(plan.stages[0].promotion.threshold - 0.9) < 1e-12,
        "ppokit-run reads the saved file with its new rule");

    // A value the task does not let a stage set: Save says why and leaves the file alone.
    Check(view.SetExternalScalar("/stages/1/payload/start_distance/1", 9.), "a number is taken as typed");
    Check(!window.SaveAll() && window.Unsaved()
            && view.Status() == "Not saved: Stage 'far' sets Start distance from 0.5 to 9: the task allows 0.2 to 1.5.",
        "a value outside what task.json allows is not saved, and the reason is said in plain words: " + view.Status());
    Check(window.Status() == view.Status() && window.StatusIsError(), "the status line of the window says the same: " + window.Status());
    Check(ReadOrderedJson(file) == expected, "a refused curriculum is not written");
    window.Scenario().SelectCurriculumStage(1);
    Frame(window, &page);
    Check(page.find("Not saved: Stage 'far' sets Start distance from 0.5 to 9") != std::string::npos
            && page.find("| Start distance | from { 0.5 } to { 9 } |") != std::string::npos,
        "the page says why, with the value still there to correct: " + page);
    Check(!window.Launch(schema::ProjectCommand::Train) && !window.Running()
            && window.Status().find("Not saved: Stage 'far' sets Start distance") == 0,
        "Train does not start on a curriculum that was refused: " + window.Status());
    Click(window, studio::ViewActionCenter(0));
    Frame(window, &page);
    Check(!window.Unsaved() && page.find("| Start distance | from { 0.5 } to { 1.5 } |") != std::string::npos
            && ViewText(page).find("Not saved") == std::string::npos,
        "Revert, in the header of the page, comes back to the saved file: " + page);
    Check(window.Status().empty(), "and the status line no longer says \"Not saved\": " + window.Status());

    // The same line goes when the page answers something else: a Save that passes.
    Check(view.SetExternalScalar("/stages/1/payload/start_distance/1", 9.) && !window.SaveAll()
            && window.Status().find("Not saved: ") == 0,
        "refused again: " + window.Status());
    Check(view.SetExternalScalar("/stages/1/payload/start_distance/1", 1.5), "the value is corrected");
    Check(view.SetExternalScalar("/stages/1/promotion/window", std::uint64_t{45}), "and another one changed");
    Click(window, studio::ViewActionCenter(1));
    Frame(window, &page);
    Check(!window.Unsaved() && view.Status() == "Curriculum saved." && window.Status().empty()
            && page.find("Not saved") == std::string::npos,
        "a Save that passes leaves no \"Not saved\" beside \"Curriculum saved.\": [" + window.Status() + "] " + page);
    expected["stages"][1]["promotion"]["window"] = 45U;

    // A value written by hand that the environment alone reads (a list, largest first) never
    // blocks the save of another value: only what the page changed is compared with the task.
    {
        nlohmann::ordered_json byHand = expected;
        byHand["stages"][0]["payload"]["start_distance"] = nlohmann::ordered_json::parse("[0.6, 0.2]");
        byHand["stages"][1]["payload"]["start_distance"] = nlohmann::ordered_json::parse("[1, 1]");
        WriteOrderedJson(file, byHand);
        std::filesystem::last_write_time(file, std::filesystem::last_write_time(file) + std::chrono::seconds(4));
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
        Frame(window);
        Frame(window);
        Check(view.SetExternalScalar("/stages/1/promotion/window", std::uint64_t{50}) && window.SaveAll()
                && view.Status() == "Curriculum saved.",
            "the rule of a stage is saved beside a value written by hand: " + view.Status());
        Check(view.SetExternalScalar("/stages/1/payload/start_distance/1", 1.2),
            "a number that the task declares with decimals takes them, also written \"1\" by hand: " + view.Status());
        Check(view.SetExternalScalar("/stages/0/payload/start_distance/0", 0.7) && !window.SaveAll()
                && view.Status() == "Not saved: Stage 'near' sets Start distance from 0.7 to 0.2: the first number cannot be above the second.",
            "that value is checked once the page changes it: " + view.Status());
        Click(window, studio::ViewActionCenter(0));
        WriteOrderedJson(file, expected);
        std::filesystem::last_write_time(file, std::filesystem::last_write_time(file) + std::chrono::seconds(6));
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
        Frame(window);
        Frame(window);
    }

    // The file changed under unsaved changes: nothing is overwritten, and the line says what to press.
    {
        Check(view.SetExternalScalar("/stages/0/promotion/window", std::uint64_t{35}), "a change waits to be saved");
        nlohmann::ordered_json other = expected;
        other["stages"][0]["promotion"]["window"] = 60U;
        WriteOrderedJson(file, other);
        Check(!window.SaveAll() && view.Status() == "Not saved: the file changed on disk. Press Revert, then change it again."
                && ReadOrderedJson(file) == other,
            "a file changed by another program is not overwritten, and the way out is said: " + view.Status());
        Click(window, studio::ViewActionCenter(0));
        window.Scenario().SelectCurriculumStage(0);
        Frame(window, &page);
        Check(!window.Unsaved() && page.find("Moves on when { 90 } % of { 60 } episodes succeed.") != std::string::npos
                && window.Status().empty(),
            "Revert reads the file as it is now: " + page);
        WriteOrderedJson(file, expected);
        std::filesystem::last_write_time(file, std::filesystem::last_write_time(file) + std::chrono::seconds(8));
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
        Frame(window);
        Frame(window);
        window.Scenario().SelectCurriculumStage(1);
    }

    // Changed by another program while the page is shown: read again within a second.
    expected["stages"][1]["promotion"]["window"] = 30U;
    WriteOrderedJson(file, expected);
    std::filesystem::last_write_time(file, std::filesystem::last_write_time(file) + std::chrono::seconds(2));
    std::this_thread::sleep_for(std::chrono::milliseconds(1100));
    Frame(window);
    Frame(window, &page);
    Check(page.find("The curriculum is completed when { 80 } % of { 30 } episodes succeed.") != std::string::npos,
        "a file written by another program is read again without leaving the page: " + page);

    // A run reads the file: the values are shown, not offered.
    struct RunningHost final
    {
        studio::ScenarioView view;
        void Draw()
        {
            view.DrawCurriculumHeader();
            view.DrawCurriculum();
        }
    };
    schema::Project const project = schema::LoadProject(folder);
    RunningHost running{studio::ScenarioView(project)};
    running.view.SetEditingAllowed(false);
    running.view.SelectCurriculumStage(1);
    Frame(running);
    Frame(running, &page);
    Check(!running.view.CanEditExternal("/stages/1/promotion/window")
            && !running.view.SetExternalScalar("/stages/1/promotion/window", std::uint64_t{20})
            && page.find("The curriculum is completed when 80 % of 30 episodes succeed.") != std::string::npos
            && page.find("{ 30 }") == std::string::npos && page.find("| Start distance | from 0.5 to 1.5 |") != std::string::npos,
        "while a program runs the rule is a plain sentence and nothing can be changed: " + page);
    Check(page.find("Read only while a program runs.") != std::string::npos && page.find("process") == std::string::npos,
        "the page says why in plain words: " + page);
    running.view.SetEditingAllowed(false, true);
    Frame(running, &page);
    Check(page.find("Read only while a program runs.") != std::string::npos, "in the same words during a training: " + page);

    // At a narrow width, the stage selector is still usable during a run.
    auto& io = ImGui::GetIO();
    ImVec2 const originalSize = io.DisplaySize;
    io.DisplaySize = ImVec2(480.F, 720.F);
    Frame(running);
    ImVec2 const picker = FindItem(running, "##stage-picker");
    Check(picker.x >= 0.F, "a compact stage picker fits the narrow window");
    if (picker.x >= 0.F)
    {
        Click(running, picker);
        ImVec2 const first = FindItem(running, "###stage-0");
        Check(first.x >= 0.F, "the first stage can be inspected during training");
        if (first.x >= 0.F) Click(running, first);
        Frame(running, &page);
        Check(page.find("Stage 1 \xC2\xB7 near") != std::string::npos && page.find("Add stage") == std::string::npos
                && page.find("Duplicate") == std::string::npos && !running.view.Dirty(),
            "inspecting another stage during training cannot edit it: " + page);
    }
    io.DisplaySize = originalSize;

    // Hovering the name of a value says what the task allows, never where the value is in the file.
    RunningHost hovered{studio::ScenarioView(project)};
    hovered.view.SelectCurriculumStage(1);
    Frame(hovered);
    float const fieldX = FindItem(hovered, "Add stage").x + 45.F;
    std::string tips;
    for (float y = 0.F; y < 420.F; y += 6.F)
    {
        ImGui::GetIO().AddMousePosEvent(fieldX, y);
        // A tooltip waits a little.
        for (int frame = 0; frame < 30; ++frame)
        {
            std::string shown;
            Frame(hovered, &shown);
            if (frame == 29) tips += shown;
        }
    }
    ImGui::GetIO().AddMousePosEvent(-1.F, -1.F);
    Frame(hovered);
    Check(tips.find("The task allows 0.2 to 1.5.") != std::string::npos && tips.find("/stages/") == std::string::npos
            && tips.find("/payload") == std::string::npos,
        "the tooltip of a value a stage sets is what the task allows, not its place in the file: " + tips.substr(0, 4000));
}

/** @brief The command of the last program the window started, as its console shows it. */
std::string LastCommand(studio::ProjectWindow const& window)
{
    std::string command;
    for (std::string const& line : window.ConsoleLines())
    {
        if (line.rfind("> ", 0) == 0) command = line;
    }
    return command;
}

/**
 * @brief True when the status says that the curriculum ended at `update` with its test still failing,
 *        and how to train further: the test project learns too little to pass it.
 */
bool CompletedShortOfItsGoal(studio::ProjectWindow const& window, std::string const& update)
{
    return window.Status().rfind("Curriculum completed at update " + update + ", goal not reached: 'reach_smoke' at ", 0) == 0
        && window.Status().find("To train further, change a stage or switch off \"Use a curriculum\".") != std::string::npos;
}

/**
 * @brief A training started from a terminal is followed and steered whatever its program is, as
 *        long as project.json says that it takes orders.
 */
void TerminalRunOfAnyProgram(std::filesystem::path const& into)
{
    struct Case final
    {
        char const* executable;
        char const* protocol;
        bool offered;
    };
    for (Case const& given : {Case{"ppokit-run", "udp/1", true}, Case{"my_game", "udp/1", true}, Case{"my_game", "", false}})
    {
        std::filesystem::path const folder = CopyReach(into);
        schema::Project project = schema::LoadProject(folder);
        project.program.executable = given.executable;
        project.controlProtocol = given.protocol;
        schema::SaveProject(project);
        studio::ProjectWindow window(folder, {RunnerProgram()});
        window.Show(studio::ProjectWindow::Section::Run);
        std::string text;
        Frame(window);
        Frame(window, &text);
        Check((text.find(studio::ConnectRunLabel) != std::string::npos) == given.offered,
            std::string("the connection of a terminal run, for ") + given.executable + " with \"" + given.protocol + "\": " + ViewText(text));
    }
}

/**
 * @brief The Progress page names the stage of the curriculum on a line of its own, without a
 *        visit to the Overview, and follows what the run publishes: a completed curriculum
 *        is said to be completed there too.
 */
void StageOnProgress(std::filesystem::path const& into)
{
    using Section = studio::ProjectWindow::Section;
    std::filesystem::path const folder = CopyReach(into);
    {
        schema::Project project = schema::LoadProject(folder);
        project.externalCurriculumProgress = "checkpoints/curriculum-status.json";
        schema::SaveProject(project);
    }
    std::filesystem::path const status = folder / "checkpoints" / "curriculum-status.json";
    studio::ProjectWindow window(folder, {RunnerProgram()});
    Check(window.Launch(schema::ProjectCommand::Train), "Train starts the program: " + window.Status());
    WaitForProgram(window);
    Check(window.Shown() == Section::Run, "Train opens Progress");
    std::string text;
    Frame(window, &text);
    std::string run = ViewText(text);
    Check(run.find("\nStage 1 of 2: near \xC2\xB7 ") != std::string::npos && run.find(" % success, moves on at 80 %\n") != std::string::npos
            && run.find(" episodes, moves on") == std::string::npos,
        "Progress names the stage and its rule on one short line, without a visit to the Overview: " + run);

    // The run publishes its last stage, then that every stage is passed: the page follows within a second.
    nlohmann::ordered_json published = ReadOrderedJson(status);
    published["stage"] = "far";
    published["active_stage"] = "far";
    published["index"] = 1;
    published["window"] = {{"episodes", 25}, {"successes", 11}};
    WriteOrderedJson(status, published);
    std::this_thread::sleep_for(std::chrono::milliseconds(1100));
    Frame(window);
    Frame(window, &text);
    run = ViewText(text);
    Check(run.find("\nStage 2 of 2: far \xC2\xB7 44 % success, completes at 80 %\n") != std::string::npos
            && run.find("moves on") == std::string::npos && run.find("next stage") == std::string::npos,
        "the last stage moves on to nothing: Progress says what completes the curriculum: " + run);
    published["completed"] = true;
    WriteOrderedJson(status, published);
    std::this_thread::sleep_for(std::chrono::milliseconds(1100));
    Frame(window);
    Frame(window, &text);
    run = ViewText(text);
    Check(run.find("\nCurriculum completed: all 2 stages passed\n") != std::string::npos
            && run.find("Stage 2 of 2") == std::string::npos && run.find("completes at 80 %") == std::string::npos,
        "a completed curriculum is said to be completed on Progress, with no stage left to pass: " + run);
    window.Show(Section::Overview);
    Frame(window);
    Frame(window, &text);
    Check(ViewText(text).find("Completed: all 2 stages passed") != std::string::npos
            && ViewText(text).find("Stage 2 of 2") == std::string::npos,
        "and on the Overview: " + ViewText(text));

    // Switched off: the curriculum is no longer part of where the run stands.
    {
        schema::Project project = schema::LoadProject(folder);
        schema::SetCurriculumEnabled(project, false);
    }
    studio::ProjectWindow without(folder, {RunnerProgram()});
    without.Show(Section::Run);
    Frame(without);
    Frame(without, &text);
    Check(ViewText(text).find("Update 3") != std::string::npos && ViewText(text).find("Curriculum completed") == std::string::npos
            && ViewText(text).find("Stage ") == std::string::npos,
        "with its curriculum switched off Progress has no stage line: " + ViewText(text));
}

/**
 * @brief Train after the curriculum changed: ppokit-run refuses the progress saved for the
 *        curriculum as it was. The Studio asks it to keep the agent and to start again the
 *        stage the training had reached, and says so; a Train never ends on that refusal.
 *        A curriculum whose stages are all passed is not started again for nothing.
 */
void TrainAfterCurriculumChange(std::filesystem::path const& into)
{
    using Section = studio::ProjectWindow::Section;
    std::filesystem::path const folder = CopyReach(into);
    {
        schema::Project project = schema::LoadProject(folder);
        project.externalCurriculumProgress = "checkpoints/curriculum-status.json";
        schema::SaveProject(project);
    }
    // Two short stages: the second one is reached after one update, and passed after a second one.
    nlohmann::ordered_json curriculum = ReadOrderedJson(folder / "curriculum.json");
    curriculum["stages"][0]["promotion"] = {{"source", "updates"}, {"updates", 1}};
    curriculum["stages"][1]["promotion"] = {{"source", "updates"}, {"updates", 50}};
    WriteOrderedJson(folder / "curriculum.json", curriculum);
    auto const trained = [&folder] { return artifacts::ReadArtifactHeader(folder / "checkpoints" / "latest.ppokit").updates; };

    studio::ProjectWindow window(folder, {RunnerProgram()});
    Check(window.Launch(schema::ProjectCommand::Train) && window.Status() == "Training.", "Train starts: " + window.Status());
    WaitForProgram(window);
    Check(ConsoleHas(window, "< exit code 0") && trained() == 3 && LastCommand(window).find("--restart-curriculum") == std::string::npos,
        "a first training runs the curriculum as it is: " + ConsoleText(window));
    std::string text;
    Frame(window, &text);
    Check(ViewText(text).find("\nStage 2 of 2: far \xC2\xB7 completes after 50 updates\n") != std::string::npos,
        "Progress names the stage the training reached: " + ViewText(text));

    // The rule of the stage is changed in the page: the save says what the next Train does.
    window.Show(Section::Curriculum);
    Frame(window);
    // A training from scratch continues nothing: the save then promises nothing about a stage.
    window.Launching().start = studio::LaunchSettings::Start::Fresh;
    Check(window.Scenario().SetExternalScalar("/stages/1/promotion/updates", std::uint64_t{3}) && window.SaveAll()
            && window.Scenario().Status() == "Curriculum saved.",
        "with \"From scratch\" in the launch settings the save says nothing of a stage to start again: "
            + window.Scenario().Status());
    Frame(window, &text);
    Check(ViewText(text).find("Train restarts") == std::string::npos, "nor does the page: " + ViewText(text));
    window.Launching().start = studio::LaunchSettings::Start::Project;
    Check(window.Scenario().SetExternalScalar("/stages/1/promotion/updates", std::uint64_t{2}) && window.SaveAll()
            && window.Scenario().Status() == "Saved. Train restarts at stage 2 (far).",
        "saving a curriculum a training has progress in says what Train will do: " + window.Scenario().Status());
    // The answer stays true when the launch settings change what Train does, within a second.
    window.Launching().start = studio::LaunchSettings::Start::Fresh;
    std::this_thread::sleep_for(std::chrono::milliseconds(1100));
    Frame(window);
    Frame(window, &text);
    Check(window.Scenario().Status() == "Curriculum saved." && ViewText(text).find("Train restarts") == std::string::npos,
        "\"Train restarts at stage 2\" is not left on the page once Train starts from scratch: " + ViewText(text));
    window.Launching().start = studio::LaunchSettings::Start::Project;
    std::this_thread::sleep_for(std::chrono::milliseconds(1100));
    Frame(window);
    Frame(window, &text);
    Check(window.Scenario().Status() == "Saved. Train restarts at stage 2 (far).", "and it comes back with the setting: "
        + window.Scenario().Status());
    Check(ViewText(text).find("Saved. Train restarts at stage 2 (far).") != std::string::npos
            && ViewText(text).find("The curriculum changed.") == std::string::npos
            && ViewText(text).find(" \xC2\xB7 now") == std::string::npos && ViewText(text).find("Stage 2 of 2: far") == std::string::npos
            && ViewText(text).find("Stage 2 \xC2\xB7 far") != std::string::npos,
        "the page says it once, shows that stage, and no longer the standing of the curriculum as it was: " + ViewText(text));
    Check(window.Launch(schema::ProjectCommand::Train)
            && window.Status() == "Training. The curriculum changed: stage 2 (far) starts again with the trained agent.",
        "Train starts on the changed curriculum and says what becomes of the progress: " + window.Status());
    Check(window.Scenario().Status().empty(), "what the save said about the next Train is not left on the page once it started");
    WaitForProgram(window);
    Check(LastCommand(window).find(" --restart-curriculum") != std::string::npos
            && LastCommand(window).find("--curriculum-stage") == std::string::npos
            && ConsoleHas(window, "Resuming from") && ConsoleHas(window, "starts again at stage 'far'")
            && ConsoleHas(window, "< exit code 0") && !ConsoleHas(window, "< exit code 1") && trained() == 5,
        "the agent is kept and ppokit-run starts the stage reached again by itself: the training goes on to the end "
        "of the stage: " + ConsoleText(window));
    Check(CompletedShortOfItsGoal(window, "5") && !window.StatusIsError(),
        "a training that passed the last stage says so, with what to do next: " + window.Status());
    Frame(window);
    Check(window.Overview().latest.note == "Curriculum completed"
            && window.TrainStart().find("Latest checkpoint: update 5. Its curriculum is completed: nothing is left to train.") == 0,
        "and nothing promises that Train resumes: " + window.Overview().latest.note + " / " + window.TrainStart());
    Frame(window, &text);
    Check(ViewText(text).find("\nCurriculum completed: all 2 stages passed\n") != std::string::npos,
        "once the stage is passed Progress says the curriculum is completed: " + ViewText(text));

    // Every stage is passed: ppokit-run would load the agent and end at once.
    std::size_t const lines = window.ConsoleLines().size();
    Check(!window.Launch(schema::ProjectCommand::Train) && !window.Running() && window.ConsoleLines().size() == lines,
        "Train on a completed curriculum starts nothing");
    Check(window.Status() == "Curriculum completed: nothing left to train. Change a stage or switch off \"Use a curriculum\" "
                             "to train further."
            && window.StatusIsError(),
        "and says how to train further, on the line of a refusal: " + window.Status());
    Frame(window);
    Check(window.Status().find("Curriculum completed: nothing left to train.") == 0, "the line stays while it is true");

    // An unchanged curriculum that is not completed simply continues.
    window.Show(Section::Curriculum);
    Frame(window);
    Check(window.Scenario().SetExternalScalar("/stages/1/promotion/updates", std::uint64_t{50}) && window.SaveAll()
            && window.Scenario().Status() == "Saved. Train restarts at stage 2 (far).",
        "the stage is given more updates, and the save says in one short line what Train does: " + window.Scenario().Status());
    Frame(window);
    // The status on disk still says "completed": the other pages say what is true now.
    std::string const restarts = "hanged: Train restarts at stage 2 (far).";
    std::optional<studio::OverviewCurriculum> const shown = window.Overview().curriculum;
    Check(shown && shown->stage == "C" + restarts && !shown->progress,
        "the Overview no longer calls it completed: " + (shown ? shown->stage : std::string("no line")));
    window.Show(Section::Run);
    Frame(window);
    Frame(window, &text);
    Check(ViewText(text).find("Curriculum c" + restarts) != std::string::npos && ViewText(text).find("Curriculum completed") == std::string::npos,
        "nor does Progress: " + ViewText(text));
    window.Show(Section::Curriculum);
    Frame(window);
    Check(window.Status().empty(), "the refusal of the Train before is no longer true, and no longer shown: " + window.Status());
    Check(window.Launch(schema::ProjectCommand::Train), "Train starts again: " + window.Status());
    WaitForProgram(window);
    Check(window.Launch(schema::ProjectCommand::Train) && window.Status() == "Training."
            && LastCommand(window).find("--restart-curriculum") == std::string::npos,
        "a Train on the curriculum the progress belongs to asks for nothing more: " + LastCommand(window));
    WaitForProgram(window);
    Check(ConsoleHas(window, "< exit code 0") && trained() == 11, "and it continues: " + ConsoleText(window));
}

/**
 * @brief The progress of a curriculum is kept while it is switched off. Switched on again,
 *        Train finds it as it would have without the pause: a curriculum that changed
 *        meanwhile starts again at the stage reached, and it is said; one whose stages are
 *        all passed starts nothing, instead of a Train that ends at once on "finished".
 */
void CurriculumSwitchedOffAndOn(std::filesystem::path const& into)
{
    using Section = studio::ProjectWindow::Section;
    std::filesystem::path const folder = CopyReach(into);
    {
        schema::Project project = schema::LoadProject(folder);
        project.externalCurriculumProgress = "checkpoints/curriculum-status.json";
        schema::SaveProject(project);
    }
    nlohmann::ordered_json curriculum = ReadOrderedJson(folder / "curriculum.json");
    curriculum["stages"][0]["promotion"] = {{"source", "updates"}, {"updates", 1}};
    curriculum["stages"][1]["promotion"] = {{"source", "updates"}, {"updates", 50}};
    WriteOrderedJson(folder / "curriculum.json", curriculum);
    auto const trained = [&folder] { return artifacts::ReadArtifactHeader(folder / "checkpoints" / "latest.ppokit").updates; };
    auto const use = [&folder](bool curriculumOn) {
        schema::Project project = schema::LoadProject(folder);
        schema::SetCurriculumEnabled(project, curriculumOn);
    };
    auto const train = [&](char const* what) {
        studio::ProjectWindow window(folder, {RunnerProgram()});
        Check(window.Launch(schema::ProjectCommand::Train) && window.Status() == "Training.", std::string(what) + ": " + window.Status());
        WaitForProgram(window);
        Check(ConsoleHas(window, "< exit code 0"), std::string(what) + " ends well: " + ConsoleText(window));
    };

    train("a first training reaches the second stage");
    use(false);
    train("a training with the curriculum switched off");
    Check(trained() == 6, "both trained");
    use(true);
    {
        // (a) The rule of the stage reached is changed while the progress is the one kept since the pause.
        studio::ProjectWindow window(folder, {RunnerProgram()});
        window.Show(Section::Curriculum);
        Frame(window);
        Check(window.Scenario().SetExternalScalar("/stages/1/promotion/updates", std::uint64_t{2}) && window.SaveAll()
                && window.Scenario().Status() == "Saved. Train restarts at stage 2 (far).",
            "the save knows the stage the training had reached before the pause: " + window.Scenario().Status());
        Check(window.Launch(schema::ProjectCommand::Train)
                && window.Status() == "Training. The curriculum changed: stage 2 (far) starts again with the trained agent.",
            "Train says that the curriculum starts again, and where: " + window.Status());
        WaitForProgram(window);
        Check(LastCommand(window).find(" --restart-curriculum") != std::string::npos
                && ConsoleHas(window, "The curriculum changed while it was switched off")
                && ConsoleHas(window, "starts again at stage 'far'") && !ConsoleHas(window, "Curriculum stage 1/2 'near'")
                && ConsoleHas(window, "< exit code 0") && trained() == 8,
            "ppokit-run starts the stage reached again, not the first one without a word: " + ConsoleText(window));
        Check(CompletedShortOfItsGoal(window, "8"),
            "the two updates the stage now asks for complete the curriculum: " + window.Status());
    }
    // (b) Completed, switched off, trained, switched on: Train has nothing left to train.
    use(false);
    train("a training without the completed curriculum");
    Check(trained() == 11, "it trained three more updates");
    use(true);
    {
        studio::ProjectWindow window(folder, {RunnerProgram()});
        Frame(window);
        Check(window.Overview().latest.note == "Curriculum completed"
                && window.TrainStart().find("Its curriculum is completed: nothing is left to train.") != std::string::npos,
            "before any click, nothing promises that Train resumes: " + window.Overview().latest.note + " / " + window.TrainStart());
        std::size_t const lines = window.ConsoleLines().size();
        Check(!window.Launch(schema::ProjectCommand::Train) && !window.Running() && window.ConsoleLines().size() == lines,
            "Train starts nothing: no program that ends at once on \"Train finished.\"");
        Check(window.Status() == "Curriculum completed: nothing left to train. Change a stage or switch off \"Use a curriculum\" "
                                 "to train further."
                && window.StatusIsError(),
            "and says why, with the two ways out: " + window.Status());
        // From scratch the curriculum starts again with the training: nothing is refused.
        window.Launching().start = studio::LaunchSettings::Start::Fresh;
        Frame(window);
        Check(window.Status().empty(), "the refusal goes once the launch settings make it untrue: " + window.Status());
        Check(window.Launch(schema::ProjectCommand::Train), "a training from scratch starts: " + window.Status());
        WaitForProgram(window);
        Check(ConsoleHas(window, "Curriculum stage 1/2 'near'") && trained() == 3, "at the first stage: " + ConsoleText(window));
        Check(window.Launching().start == studio::LaunchSettings::Start::Project,
            "the next Train continues that new training: from scratch is chosen for one Train");
        // Trained from a terminal now: the bar says so, and says it no longer as soon as that training ends.
        schema::Project const project = schema::LoadProject(folder);
        std::string text;
        {
            runtime::WriterLock const terminal({project.Journal()});
            std::filesystem::last_write_time(project.Journal(), std::filesystem::file_time_type::clock::now() + std::chrono::seconds(2));
            std::this_thread::sleep_for(std::chrono::milliseconds(1100));
            Frame(window, &text);
            Check(text.find("Training elsewhere") != std::string::npos, "a training of a terminal is not \"Idle\": " + ViewText(text));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
        text.clear();
        Frame(window, &text);
        Check(text.find("Training elsewhere") == std::string::npos && text.find("Idle") != std::string::npos, "its end is seen: " + ViewText(text));
    }
}

/**
 * @brief A train command that chooses its curriculum itself (here: its last stage) runs
 *        another plan than the file. The Studio compares nothing with the file then: it
 *        neither announces a restart nor refuses, and ppokit-run decides.
 */
void CurriculumChosenByTheCommand(std::filesystem::path const& into)
{
    using Section = studio::ProjectWindow::Section;
    std::filesystem::path const folder = CopyReach(into);
    {
        schema::Project project = schema::LoadProject(folder);
        project.externalCurriculumProgress = "checkpoints/curriculum-status.json";
        project.program.train->arguments.insert(project.program.train->arguments.end(), {"--curriculum-last-stage", "near"});
        schema::SaveProject(project);
    }
    nlohmann::ordered_json curriculum = ReadOrderedJson(folder / "curriculum.json");
    curriculum["stages"][0]["promotion"] = {{"source", "updates"}, {"updates", 1}};
    WriteOrderedJson(folder / "curriculum.json", curriculum);

    studio::ProjectWindow window(folder, {RunnerProgram()});
    Check(window.Launch(schema::ProjectCommand::Train) && window.Status() == "Training.", "Train starts: " + window.Status());
    WaitForProgram(window);
    Check(ConsoleHas(window, "The curriculum ended the training at update 1")
            && CompletedShortOfItsGoal(window, "1"),
        "the plan of the command, cut at its first stage, is completed: " + window.Status());
    // Against the file, which has two stages, this progress would read as the one of a changed curriculum.
    window.Show(Section::Curriculum);
    Frame(window);
    std::string text;
    Frame(window, &text);
    std::string const page = ViewText(text);
    Check(page.find("Train restarts") == std::string::npos, "the page announces no restart: " + page);
    Check(page.find("does not match") == std::string::npos && page.find("1 / 2 passed") != std::string::npos,
        "only the stage included by the command is marked as passed: " + page);
    Check(window.Scenario().SetExternalScalar("/stages/1/promotion/window", std::uint64_t{40}) && window.SaveAll()
            && window.Scenario().Status() == "Curriculum saved.",
        "nor does a save: " + window.Scenario().Status());
    Check(window.Launch(schema::ProjectCommand::Train) && window.Status() == "Training."
            && LastCommand(window).find(" --restart-curriculum") != std::string::npos,
        "Train lets ppokit-run compare the plan of the command with the training, and announces nothing: "
            + LastCommand(window) + " / " + window.Status());
    WaitForProgram(window);
    Check(ConsoleHas(window, "< exit code 0") && ConsoleHas(window, "nothing is left to train")
            && window.Status() == "Curriculum completed: nothing left to train. Change a stage or switch off \"Use a curriculum\" "
                                  "to train further.",
        "ppokit-run finds its plan completed, and the end says so instead of \"finished\": " + window.Status());

    // The stage the command plays really changed: the agent goes on, no option has to be typed.
    Check(window.Scenario().SetExternalScalar("/stages/0/promotion/updates", std::uint64_t{2}) && window.SaveAll()
            && window.Launch(schema::ProjectCommand::Train),
        "Train starts after a change of the stage it plays: " + window.Status());
    WaitForProgram(window);
    Check(ConsoleHas(window, "The curriculum changed since the checkpoint") && ConsoleHas(window, "starts again at stage 'near'")
            && !window.StatusIsError() && window.Status().rfind("Curriculum completed at update 3", 0) == 0,
        "and trains that stage again instead of failing: " + window.Status());
}

/**
 * @brief A curriculum file that does not read: Train starts nothing and the status says the
 *        file, the line and the page; the page says the reason once, in plain words, and
 *        both go by themselves once the file is repaired.
 */
void BrokenCurriculumFile(std::filesystem::path const& into)
{
    using Section = studio::ProjectWindow::Section;
    std::filesystem::path const folder = CopyReach(into);
    std::filesystem::path const file = folder / "curriculum.json";
    std::string const good = ReadText(file);
    // A comma is lost at the end of the third line.
    std::string broken = good;
    std::size_t const third = broken.find('\n', broken.find('\n', broken.find('\n') + 1) + 1);
    std::size_t const comma = broken.rfind(',', third);
    Check(comma != std::string::npos && third != std::string::npos, "the fixture has a comma to lose");
    broken.erase(comma, 1);
    std::ofstream(file, std::ios::binary) << broken;

    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(Section::Overview);
    Frame(window);
    std::size_t const lines = window.ConsoleLines().size();
    Check(!window.Launch(schema::ProjectCommand::Train) && !window.Running() && window.ConsoleLines().size() == lines,
        "Train starts nothing on a curriculum file that does not read");
    Check(window.Status().find("Nothing was started: curriculum.json cannot be read, line ") == 0
            && window.Status().find(". Fix the file, then press Train (Environment > Curriculum).") != std::string::npos
            && window.Status().find("json.exception") == std::string::npos && window.StatusIsError(),
        "the status names the file, the line and the page: " + window.Status());
    Check(window.Shown() == Section::Curriculum, "and the page that shows the whole reason is opened");
    Frame(window);
    std::string text;
    Frame(window, &text);
    std::string const page = ViewText(text);
    auto const count = [&page](std::string const& part) {
        std::size_t found = 0;
        for (std::size_t at = page.find(part); at != std::string::npos; at = page.find(part, at + 1)) ++found;
        return found;
    };
    Check(count("cannot be read") == 1 && count("parse error") == 1 && page.find("curriculum.json cannot be read.") != std::string::npos
            && page.find("json.exception") == std::string::npos
            && page.find("Fix the file and save it: it is read again at once.") != std::string::npos,
        "the page says it once, without the code of the JSON reader, with what to do: " + page);

    // Repaired in a text editor: the page and the status follow within a second.
    std::ofstream(file, std::ios::binary) << good;
    std::filesystem::last_write_time(file, std::filesystem::last_write_time(file) + std::chrono::seconds(2));
    std::this_thread::sleep_for(std::chrono::milliseconds(1100));
    Frame(window);
    Frame(window, &text);
    Check(ViewText(text).find("cannot be read") == std::string::npos && ViewText(text).find("[ 1  near ]") != std::string::npos
            && window.Status().empty(),
        "once the file reads again, neither the page nor the status says it does not: [" + window.Status() + "] " + ViewText(text));
    Check(window.Launch(schema::ProjectCommand::Train), "and Train starts: " + window.Status());
    WaitForProgram(window);
}

/** @brief A curriculum written after the project was opened is read, whatever the page shown. */
void CurriculumWrittenLater(std::filesystem::path const& into)
{
    using Section = studio::ProjectWindow::Section;
    std::filesystem::path const folder = CopyReach(into);
    std::filesystem::path const file = folder / "curriculum.json";
    std::string const good = ReadText(file);
    std::filesystem::remove(file);
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(Section::Overview);
    Frame(window);
    Check(!window.IssueText(Section::Curriculum).empty(), "a declared curriculum that is not written yet is a problem");
    std::ofstream(file, std::ios::binary) << good;
    std::this_thread::sleep_for(std::chrono::milliseconds(1100));
    Frame(window);
    Check(window.IssueText(Section::Curriculum).empty() && window.Shown() == Section::Overview,
        "once written, its problem goes without opening its page: " + window.IssueText(Section::Curriculum));
}

/**
 * @brief ppokit-run refuses a team whose network.json has no "team_critic": the Network page says it
 *        and Train starts nothing. A project with its own trainer is not asked for it.
 */
void TeamWithoutItsCritic(std::filesystem::path const& into)
{
    using Section = studio::ProjectWindow::Section;
    std::filesystem::path const folder = CopyReach(into);
    std::filesystem::path const team = std::filesystem::path(PPOKIT_FIXTURES) / "team_graph";
    std::filesystem::copy_file(team / "task.json", folder / "task.json", std::filesystem::copy_options::overwrite_existing);
    nlohmann::ordered_json network = ReadOrderedJson(team / "network.json");
    network.erase("team_critic");
    WriteOrderedJson(folder / "network.json", network);
    schema::Project project = schema::LoadProject(folder);
    project.networkLibrary = "ppokit_graph_network";
    schema::SaveProject(project);
    {
        studio::ProjectWindow window(folder, {RunnerProgram()});
        window.Show(Section::Overview);
        Frame(window);
        Check(window.IssueText(Section::Network).find("team_critic: missing") != std::string::npos,
            "a team without its critic is not ready to train: " + window.IssueText(Section::Network));
        // The answer to Train comes from the file, not from the page.
        Check(!window.Launch(schema::ProjectCommand::Train) && !window.Running(), "and Train starts nothing");
    }
    project.program.executable = "own_trainer";
    schema::SaveProject(project);
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(Section::Overview);
    Frame(window);
    Check(window.IssueText(Section::Network).empty(),
        "a project with its own trainer needs no team_critic: " + window.IssueText(Section::Network));
}

void BuildCurriculumInStudio(std::filesystem::path const& folder)
{
    using editor::StageEdit;
    CopyReach(folder);
    auto task = ReadOrderedJson(folder / "task.json");
    task["metrics"]["caught"] = {{"kind", "flag"}};
    WriteOrderedJson(folder / "task.json", task);
    auto const file = folder / "curriculum.json";
    auto const initial = ReadOrderedJson(file);
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(studio::ProjectWindow::Section::Curriculum);
    Frame(window);
    auto& view = window.Scenario();
    std::string text;
    Frame(window, &text);
    for (auto action : {"Add stage", "Duplicate", "More actions", "Rehearsals"})
        Check(text.find(action) != std::string::npos, std::string("stage editor offers ") + action);
    ImVec2 const more = FindItem(window, "More actions");
    Check(more.x >= 0.F, "the stage menu is reachable");
    if (more.x >= 0.F)
    {
        Click(window, more);
        Frame(window, &text);
        for (auto action : {"Rename", "Earlier", "Later", "Remove"})
            Check(text.find(action) != std::string::npos, std::string("stage menu offers ") + action);
        Click(window, ImVec2(1.F, 1.F));
        Check(!window.Unsaved(), "dismissing the stage menu changes nothing");
    }
    Check(view.ChangeStage(StageEdit::Rename, 0, "narrow"), "choose a meaningful name for the first stage");
    ImVec2 const duplicate = FindItem(window, "Duplicate");
    Check(duplicate.x >= 0.F, "the duplicate button is reachable");
    if (duplicate.x >= 0.F) Click(window, duplicate);
    Frame(window, &text);
    Check(text.find("2  narrow-2") != std::string::npos, "the duplicate carries the original stage name");
    Check(view.ChangeStage(StageEdit::Duplicate, 0), "copy the original again");
    Frame(window, &text);
    Check(InOrder(text, {"2  narrow-3", "3  narrow-2"}), "the next copy avoids an existing stage name");
    Check(view.ChangeStage(StageEdit::Remove, 1) && view.ChangeStage(StageEdit::Rename, 1, "middle")
            && view.ChangeStage(StageEdit::Later, 1) && view.ChangeStage(StageEdit::Remove, 1)
            && view.ChangeStage(StageEdit::Add, 1), "edit a stage without leaving Studio");
    Check(window.Unsaved() && ReadOrderedJson(file) == initial, "stages remain a draft until Save");
    Frame(window, &text);
    Check(text.find("2  middle") != std::string::npos && text.find("3  stage1") != std::string::npos,
        "an unsaved stage appears in the list");
    Check(window.SaveAll(), "save edited stages");
    auto const plan = runtime::LoadOrchestrationPlan(file);
    Check(plan.stages.size() == 3 && plan.stages[1].name == "middle"
            && plan.stages[1].payload == plan.stages[0].payload, "runner reads reordered duplicate");
    view.SetEditingAllowed(false, true);
    Check(!view.ChangeStage(StageEdit::Remove, 1) && !window.Unsaved(), "a running program locks structural edits");
    view.SetEditingAllowed(true);
    auto const saved = ReadOrderedJson(file);
    auto draft = saved;
    draft["stages"][1]["promotion"] = {
        {"source", "evaluation"}, {"suite", "reach_smoke"}, {"metric", "success.rate"}, {"threshold", 0.75}};
    draft["stages"][1]["rehearsal_weights"] = {{"narrow", 1}, {"middle", 3}};
    Check(view.SetCurriculumDraft(draft, 1), "inspect a rate criterion with custom rehearsal weights");
    Frame(window, &text);
    Check(InOrder(text, {"success.rate", "{ 0.75 }", "Target  75 %", "Rehearsals", "1 of 4 blocks"})
            && ReadOrderedJson(file) == saved,
        "the percentage explains the editable rate, and the block share counts only earlier stages: " + text);
    draft = saved;
    draft["stages"][0]["promotion"]["metric"] = "caught";
    Check(view.SetCurriculumDraft(draft, 0), "choose a custom success metric");
    Frame(window, &text);
    Check(InOrder(text, {"Success metric", "caught"}) && text.find("Success is measured by") == std::string::npos,
        "the selected success metric has a label and a value");
    draft["stages"][0]["promotion"] = {{"source", "evaluation"}, {"suite", "reach_smoke"}};
    Check(view.SetCurriculumDraft(draft, 0), "choose a training suite without setting a metric");
    Frame(window, &text);
    Check(text.find("when the evaluation passes") != std::string::npos
            && text.find("(as saved)") == std::string::npos && text.find("Set the threshold above") == std::string::npos
            && window.Unsaved() && ReadOrderedJson(file) == saved,
        "the suite rule is a draft with no threshold to set: " + text);
    draft["stages"][0]["promotion"]["threshold"] = 0.0;
    Check(view.SetCurriculumDraft(draft, 0), "accept an existing zero threshold on a suite");
    Frame(window, &text);
    Check(text.find("even a failed evaluation") != std::string::npos && text.find("reach_smoke") != std::string::npos
            && text.find("when the evaluation passes") == std::string::npos && ReadOrderedJson(file) == saved,
        "explain the existing rule without changing the saved curriculum: " + text);
    draft["stages"][0]["promotion"] = {{"source", "evaluation"}, {"suite", "absent"}};
    Check(view.SetCurriculumDraft(draft, 0) && !view.Save() && view.Status().find("during training") != std::string::npos,
        "no promotion on a missing or held-out suite");
    Frame(window);
    Click(window, studio::ViewActionCenter(0));
    Check(!window.Unsaved() && view.CurriculumStageCount() == 3, "revert restores the saved plan");
}

/**
 * @brief ppokit-run runs the curriculum file project.json declares and no other: without one
 *        the page says so, and a training.json that holds stages is refused as ppokit-run
 *        refuses it, with where they go.
 */
void NoCurriculumUnderTheRunner(std::filesystem::path const& folder)
{
    CopyReach(folder);
    {
        auto project = schema::LoadProject(folder);
        project.externalCurriculum.clear();
        schema::SaveProject(project);
    }
    std::string page = CurriculumPage(folder);
    Check(page.find("Curriculum") == std::string::npos && page.find("The agent sees") != std::string::npos,
        "a ppokit-run project without a declared curriculum has no Curriculum page: " + page);
    {
        // The details of the Task page list what a stage could set: the link to the Curriculum
        // page is offered only where that page exists.
        studio::ProjectWindow window(folder, {RunnerProgram()});
        window.Show(studio::ProjectWindow::Section::Task);
        window.ShowTaskDetails(true);
        Frame(window);
        Frame(window, &page);
        Check(InOrder(page, {"Hide details", "+ Add curriculum"}) && page.find("Create curriculum") == std::string::npos,
            "the curriculum link follows the details on a task with scenario parameters");
        Check(page.find("Hide details") != std::string::npos && page.find("Scenario parameters") == std::string::npos
                && page.find("Open the curriculum") == std::string::npos && page.find("curriculum stage") == std::string::npos
                && page.find("start_distance") == std::string::npos,
            "without a curriculum the details of the Task page say nothing of what a stage could set: " + page);
    }

    auto training = ReadOrderedJson(folder / "training.json");
    training["curriculum"] = nlohmann::ordered_json::parse(R"({"window": 4, "promote_at": 0.5,
        "stages": [{"name": "near", "sample": {"start_distance": 0.2}}, {"name": "far", "sample": {"start_distance": 1.5}}]})");
    WriteOrderedJson(folder / "training.json", training);
    {
        studio::ProjectWindow window(folder, {});
        std::string const problem = window.IssueText(studio::ProjectWindow::Section::Training);
        Check(problem.find("curriculum: a curriculum is not declared in this file") != std::string::npos
                && problem.find("\"externalCurriculum\": \"curriculum.json\"") != std::string::npos,
            "a training.json that holds stages is reported in Training, with where they go: " + problem);
        Check(window.Training() == nullptr, "and the file ppokit-run would refuse is not offered for editing");
    }
    Check(ReadOrderedJson(folder / "training.json") == training, "and they are left as they are in the file");
}

void AddCurriculumFromTask(std::filesystem::path const& folder)
{
    using Section = studio::ProjectWindow::Section;
    CopyReach(folder);
    auto project = schema::LoadProject(folder);
    project.externalCurriculum.clear();
    schema::SaveProject(project);
    std::filesystem::remove(folder / "curriculum.json");
    auto const task = ReadOrderedJson(project.Task());
    auto withoutParameters = task;
    withoutParameters.erase("scenario");
    WriteOrderedJson(project.Task(), withoutParameters);
    std::string page = CurriculumPage(folder);
    Check(page.find("The agent sees") != std::string::npos && page.find("Curriculum") == std::string::npos
            && page.find("+ Add curriculum") == std::string::npos && page.find("Create curriculum") == std::string::npos,
        "a task without scenario parameters has no curriculum link or tab");

    WriteOrderedJson(project.Task(), task);
    {
        auto custom = project;
        custom.program.executable = "own_trainer";
        schema::SaveProject(custom);
        studio::ProjectWindow customWindow(folder, {RunnerProgram()});
        ImGuiID scope = 0;
        page = TaskTab(customWindow, "Rewards", &scope);
        Check(FindItem(customWindow, "Progress", scope).x >= 0.F
                && page.find("Change them during a training") == std::string::npos
                && page.find("+ Add curriculum") == std::string::npos,
            "a custom trainer keeps the Progress link without instructions or a runner-only action");
        schema::SaveProject(project);
    }
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(Section::Task);
    Frame(window);
    Frame(window, &page);
    Check(InOrder(page, {"Show details", "+ Add curriculum"}) && page.find("Curriculum") == std::string::npos,
        "the link at the bottom of Task precedes the first curriculum");
    Check(InOrder(page, {"It is judged on", "Evaluation", "Show details"})
            && page.find("Set the values to reach") == std::string::npos,
        "Task keeps the evaluation link and leaves its instructions in help");
    if (page.find("+ Add curriculum") == std::string::npos) return;
    ImVec2 const details = FindItem(window, "Show details###task-details");
    ImVec2 const add = FindItem(window, "+ Add curriculum");
    Check(add.x >= 0.F, "the curriculum link is reachable");
    Check(details.x >= 0.F && details.y == add.y && details.x < add.x,
        "the collapsed footer fits both links on one line");
    if (add.x < 0.F) return;
    Click(window, add);
    Frame(window, &page);
    Check(window.Shown() == Section::Curriculum && page.find("Curriculum") != std::string::npos
            && page.find("1  stage1") != std::string::npos && schema::LoadProject(folder).RunsCommonCurriculum(),
        "one click creates the enabled plan and opens its first stage: " + page);
    window.Show(Section::Task);
    Frame(window, &page);
    Check(page.find("+ Add curriculum") == std::string::npos, "an existing plan hides the creation link");
}

void Launches(studio::ProjectWindow& window)
{
    window.Training()->Document().Set(core::PpoParameter::Epochs, 3.0);
    Check(window.Unsaved(), "a changed parameter is unsaved");
    Check(window.Launch(schema::ProjectCommand::Train), "Train starts the program: " + window.Status());
    Check(window.Status().find("changes saved first") != std::string::npos && !window.Unsaved(),
        "changes are saved before training");
    Check(window.Shown() == studio::ProjectWindow::Section::Run, "training shows its curves");
    Check(!window.Launch(schema::ProjectCommand::Evaluate), "a second program waits for the first");
    WaitForProgram(window);
    Check(ConsoleHas(window, "update 3/3") && window.Status().rfind("Goal not reached: 'reach_smoke' at ", 0) == 0
            && window.Status().find(" % of 90 % (success_rate). Press Train to continue.") != std::string::npos,
        "the console shows the training, and its end: " + window.Status());
    Check(std::filesystem::exists(window.Project().Journal()), "the journal is in the project's checkpoints");
    Frame(window);
    Check(window.TrainStart().find("Latest checkpoint: update 3. Train continues from it by default.") != std::string::npos,
        "after a training, the tooltip of Train says which checkpoint it continues from: " + window.TrainStart());

    Check(window.Launch(schema::ProjectCommand::Inference), "Inference starts: " + window.Status());
    WaitForProgram(window);
    Check(ConsoleHas(window, "episode 1:") && ConsoleHas(window, "episode 2:"),
        "inference prints its episodes in the console");
    // The header names the model the program really loaded: its role, file and verified digest.
    Check(window.LoadedModel() && !window.LoadedModel()->role.empty() && window.LoadedModel()->sha256.size() == 64
            && std::filesystem::is_regular_file(window.LoadedModel()->file),
        "inference reports the model it loaded");

    Check(window.Launch(schema::ProjectCommand::Evaluate), "Evaluate starts: " + window.Status());
    Check(!window.LoadedModel(), "a new program forgets the model of the previous one");
    WaitForProgram(window);
    Check(ConsoleHas(window, "reach_smoke"), "the evaluation report is in the console");
    Check(window.LoadedModel() && window.LoadedModel()->sha256.size() == 64,
        "the evaluation reports the model it loaded");

    Check(window.Launch(schema::ProjectCommand::Evaluate, "reach_smoke"), "one suite can be evaluated: " + window.Status());
    WaitForProgram(window);
    Check(ConsoleHas(window, "--suite reach_smoke") && window.Status().find("Evaluate finished: the conditions are not all met.") == 0,
        "the program is asked for that suite; an agent that misses a condition is a result, not an error: " + window.Status());

    // The project copied to another computer: its models came, the journal did not.
    std::filesystem::remove(window.Project().Journal());
    studio::ProjectWindow copied(window.Project().root, {RunnerProgram()});
    studio::OverviewModel const overview = copied.Overview();
    Check(overview.trained && !overview.journal && overview.latest.value == "3",
        "a model without its journal is a trained project: LATEST " + overview.latest.value);
    copied.Show(studio::ProjectWindow::Section::Run);
    std::string run;
    Frame(copied, &run);
    Check(run.find("No curves yet") != std::string::npos && run.find("Reload") == std::string::npos,
        "Run without a journal says how the curves come: " + run);
}

void StopTraining(std::filesystem::path const& folder, std::vector<std::filesystem::path> const& programs)
{
    schema::Project project = schema::LoadProject(folder);
    project.program.train = schema::ProjectCommandLine{{}, {"train", "--project", "{project}", "--updates", "100000"}};
    project.externalCurriculum.clear(); // completed in a fraction of a second: the training would end before it is stopped
    schema::SaveProject(project);
    studio::ProjectWindow window(folder, programs);
    Check(window.Launch(schema::ProjectCommand::Train), "a long training starts");
    for (int frame = 0; frame < 6000 && !ConsoleHas(window, "update "); ++frame)
    {
        Frame(window);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    Frame(window);
    Click(window, window.StopButtonCenter());
    WaitForProgram(window);
    Check(ConsoleHas(window, "Stopped on request") && window.Status() == "Train stopped, as you asked.",
        "Stop ends training after an update, with a checkpoint: " + window.Status());
}

/** @brief A minimised window draws nothing: the end of its run, its journal and a close asked meanwhile are followed all the same. */
void MinimisedWindow(std::filesystem::path const& folder, std::vector<std::filesystem::path> const& programs)
{
    schema::Project project = schema::LoadProject(CopyReach(folder));
    project.externalCurriculum.clear();
    schema::SaveProject(project);
    studio::StudioApp app(folder / "recent.txt", programs);
    Check(app.OpenProject(folder), "a project opens before the window is minimised");
    Frame(app);
    studio::ProjectWindow& window = *app.Project();
    auto const followUntil = [&](std::function<bool()> const& done) {
        for (int turn = 0; turn < 6000 && !done(); ++turn)
        {
            app.Follow();
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return done();
    };
    Check(window.Launch(schema::ProjectCommand::Train), "a short training starts: " + window.Status());
    Check(followUntil([&] { return ConsoleHas(window, "< exit code 0"); }), "the end of a run is seen without a frame: " + ConsoleText(window));
    Check(followUntil([&] { return window.Dashboard().Log() != nullptr && window.Dashboard().Log()->updates.size() == 3; }),
        "its journal is read without a frame");

    window.Launching().budget = studio::LaunchSettings::Budget::Absolute;
    window.Launching().updates = 1000000;
    Check(window.Launch(schema::ProjectCommand::Train), "a long training starts: " + window.Status());
    Check(!app.RequestQuit(), "closing the window waits for the training to save");
    Check(!app.QuitWaitsForWindow(), "and needs no window for that");
    Check(followUntil([&] { return app.QuitConfirmed(); }) && ConsoleHas(window, "Stopped on request"),
        "once the training has stopped, the studio closes without a frame: " + ConsoleText(window));
}

/** @brief Click both buttons without racing the end of a real game. */
void EnvironmentCheckOnTask()
{
    struct Header final
    {
        bool runner = true;
        bool checking = false;
        std::optional<editor::EnvironmentReport> report;
        void Draw()
        {
            auto const action = studio::DrawTaskHeader(runner, checking, report);
            if (action == studio::TaskAction::Check) checking = true;
            if (action == studio::TaskAction::Stop) checking = false;
        }
    } page;
    std::string text;
    Frame(page);
    Click(page, studio::ViewActionCenter(0));
    Frame(page, &text);
    Check(page.checking && text.find("[ Stop ]") != std::string::npos, "Stop replaces Check environment: " + text);
    Click(page, studio::ViewActionCenter(0));
    Check(!page.checking, "Stop ends the check");
    auto& report = page.report.emplace();
    report.episodes = 123;
    Frame(page, &text);
    Check(text.find("No problem found") != std::string::npos && text.find("Details") != std::string::npos
            && text.find("123") == std::string::npos, "a clean check keeps the figures in Details: " + text);
    report.findings.push_back({false, "throttle", "Check the motor."});
    Frame(page, &text);
    Check(text.find("Watch") != std::string::npos && text.find("throttle") != std::string::npos
            && text.find("No problem found") == std::string::npos, "a warning replaces the green verdict: " + text);
    report.insufficient = true;
    report.findings = {{true, "velocity", "Check the sensor."}};
    Frame(page, &text);
    Check(text.find("No problem found") == std::string::npos && text.find("Not enough play to tell") != std::string::npos
            && text.find("velocity") != std::string::npos && text.find("Check the sensor.") != std::string::npos,
        "short play keeps a named problem and its advice: " + text);
    page.runner = false;
    Frame(page, &text);
    Check(text.find("Check environment") == std::string::npos && text.find("velocity") == std::string::npos,
        "a custom training program has no runner check");
}

/** @brief A click directly into the next weight must still commit against the first field's snapshot. */
void SwitchingRewardRows(studio::ProjectWindow& window)
{
    ImGuiID scope = 0;
    TaskTab(window, "Rewards", &scope);
    ImGuiID const tableId = ImHashStr("rewards", 0, scope);
    auto const* table = ImGui::TableFindByID(tableId);
    Check(table && table->ColumnsCount > 1, "the reward table has a weight column");
    if (!table || table->ColumnsCount < 2) return;
    ImRect const bounds = table->OuterRect;
    float const x = table->Columns[1].WorkMinX + 5.F;
    auto& io = ImGui::GetIO();
    auto const weight = [&](char const* channel) {
        ImGuiID const id = ImHashStr("##weight", 0, ImHashStr(channel, 0, tableId));
        for (float y = bounds.Min.y; y < std::min(bounds.Max.y, io.DisplaySize.y); y += 6.F)
        {
            io.AddMousePosEvent(x, y);
            Frame(window);
            if (ImGui::GetCurrentContext()->HoveredId == id) return ImVec2(x, y);
        }
        Check(false, std::string("weight field for ") + channel);
        return ImVec2(-1.F, -1.F);
    };
    auto const first = weight("Progress");
    auto const next = weight("Time");
    if (first.x < 0.F || next.x < 0.F) return;
    // Ctrl+S takes the weight being typed, as it does on the other pages.
    Click(window, next);
    io.AddInputCharactersUTF8("0.375");
    Frame(window);
    Frame(window);
    for (bool const down : {true, false})
    {
        io.AddKeyEvent(ImGuiMod_Ctrl, down);
        io.AddKeyEvent(ImGuiKey_S, down);
        Frame(window);
    }
    Frame(window);
    Check(ReadOrderedJson(window.Project().Task())["rewards"]["Time"]["weight"] == 0.375 && !io.WantTextInput,
        "Ctrl+S saves the weight being typed: " + ReadOrderedJson(window.Project().Task())["rewards"]["Time"].dump());
    Check(window.ChangeRewardWeight("Time", 1.0), "and it is put back: " + window.Status());
    Click(window, first);
    io.AddInputCharactersUTF8("0.8125");
    std::string text;
    Frame(window);
    Frame(window, &text);
    Check(text.find("0.8125") != std::string::npos, "the first weight is being edited");
    auto const file = window.Project().Task();
    auto const original = ReadText(file);
    auto const stamp = std::filesystem::last_write_time(file);
    auto external = ReadOrderedJson(file);
    external["rewards"]["Progress"]["weight"] = 7.5;
    WriteOrderedJson(file, external);
    std::filesystem::last_write_time(file, stamp);
    std::this_thread::sleep_for(std::chrono::milliseconds(1100)); // allow the once-a-second refresh
    Frame(window);
    Click(window, next);
    Check(ReadOrderedJson(file) == external && window.StatusIsError(),
        "switching rows cannot overwrite another editor's change: " + window.Status());
    Click(window, ImVec2(1.F, 1.F));
    Frame(window, &text);
    Check(text.find("7.5") != std::string::npos, "the current weight is shown even after a same-timestamp edit: " + text);
    std::ofstream(file, std::ios::binary) << original;
}

/** @brief A weight changed on the Task page: the next Train takes it, resumed, and the run after keeps it. */
void RewardWeightsOnTheTaskPage(std::filesystem::path const& folder, std::vector<std::filesystem::path> const& programs)
{
    CopyReach(folder);
    studio::ProjectWindow window(folder, programs);
    auto const train = [&] {
        Check(window.Launch(schema::ProjectCommand::Train), "Train starts: " + window.Status());
        WaitForProgram(window);
    };
    auto const inForce = [&] {
        auto const log = runtime::LoadRunLog(window.Project().Journal());
        return log.weightChanges.empty() ? log.header.channels.at(1).weight : log.weightChanges.back().weights.at(1);
    };
    auto const page = [&] { return TaskTab(window, "Rewards"); };
    // Whether the last Train was given weights.
    auto const given = [&] {
        for (std::size_t line = window.ConsoleLines().size(); line-- > 0;)
        {
            std::string const& text = window.ConsoleLines()[line];
            if (text.rfind("> ", 0) == 0) return text.find("--reward-weights") != std::string::npos;
        }
        return false;
    };
    // Before any training: the game is played at random, and each reward has its estimate.
    std::string before = page();
    Check(before.find("Check environment") != std::string::npos, "the check is on the Task page: " + before);
    for (int wait = 0; wait < 500 && before.find("Seen from the start") == std::string::npos; ++wait)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        before = page();
    }
    Check(before.find("Seen from the start") != std::string::npos && before.find("Longest episode") != std::string::npos,
        "the rewards of an episode are estimated before any training: " + before);
    Check(!std::filesystem::exists(folder / "checkpoints"), "and nothing is written in the project");
    SwitchingRewardRows(window);
    {
        // The order of the rewards is the order of their values: another one is another task, shown at once.
        auto const original = ReadOrderedJson(folder / "task.json");
        auto reordered = original;
        reordered["rewards"] = nlohmann::ordered_json::object();
        std::vector<std::string> names;
        for (auto const& reward : original["rewards"].items()) names.push_back(reward.key());
        for (auto name = names.rbegin(); name != names.rend(); ++name) reordered["rewards"][*name] = original["rewards"][*name];
        auto const written = [&](nlohmann::ordered_json const& task) {
            WriteOrderedJson(folder / "task.json", task);
            std::string text;
            // The files of the project are looked at once a second.
            for (int wait = 0; wait < 60; ++wait)
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                text = page();
            }
            return text;
        };
        // Confirming an unchanged weight must not adopt a new on-disk order without reloading it.
        WriteOrderedJson(folder / "task.json", reordered);
        (void)window.ChangeRewardWeight("Time", 1.0);
        std::string const other = written(reordered);
        Check(other.find("Time spent") < other.find("Progress to the target") && other.find("Seen from the start") == std::string::npos,
            "rewards in another order: the page follows, without the measure of the former task: " + other);
        std::string const back = written(original);
        Check(back.find("Seen from the start") != std::string::npos, "and the measure is back with the task it is of: " + back);
    }
    train();
    Check(inForce() == 1.0 && page().find("At the next Train") == std::string::npos, "the first training has the weights of the task");
    train();
    Check(!given() && inForce() == 1.0, "a resumed training keeps them by itself");
    Check(window.ChangeRewardWeight("Time", 0.25), "a weight is changed: " + window.Status());
    Check(page().find("At the next Train: Time spent 0.25 (now 1).") != std::string::npos, "the page says when it applies: " + page());
    Check(window.TrainStart().find("Time spent 0.25") != std::string::npos, "and so does Train: " + window.TrainStart());
    train();
    Check(given() && inForce() == 0.25, "the resumed training takes it: " + window.Status());
    Check(page().find("At the next Train") == std::string::npos, "then it no longer waits: " + page());
    train();
    Check(!given() && inForce() == 0.25, "the training after keeps it by itself");
    // Edited outside, the file is read again; the training keeps its weight, and the page says which.
    auto task = ReadOrderedJson(folder / "task.json");
    task["rewards"]["Time"]["weight"] = 0.75;
    WriteOrderedJson(folder / "task.json", task);
    std::filesystem::last_write_time(folder / "task.json", std::filesystem::file_time_type::clock::now() + std::chrono::seconds(5));
    studio::ProjectWindow opened(folder, programs);
    std::string const text = TaskTab(opened, "Rewards");
    Check(text.find("The training keeps Time spent 0.25.") != std::string::npos, "a hand edit is not mistaken for a taken weight: " + text);
    // The checkpoints deleted to start over: the first training has the weights the page shows.
    std::filesystem::remove_all(folder / "checkpoints");
    train();
    Check(given() && inForce() == 0.75, "a training from zero takes the weights of the page, also after an edit in another editor");

    // The network changed since: the agent no longer fits it, and the way out is next to the reason.
    std::uint64_t const updates = artifacts::ReadArtifactHeader(window.Project().LatestCheckpoint()).updates;
    window.Network()->Change("a wider block", [](editor::GraphDocument& network) {
        for (editor::EditorNode const& node : network.At(editor::Network::Actor).nodes)
        {
            if (!node.parameters.contains("width")) continue;
            network.SetParameter(editor::Network::Actor, node.name, "width", node.parameters.at("width").get<int>() + 8);
            return;
        }
        Check(false, "the actor has a block with a width");
    });
    Check(window.Network()->Dirty() && !window.Launch(schema::ProjectCommand::Train) && window.StatusIsError(),
        "a training cannot go on with another network: " + window.Status());
    ImVec2 const fresh = FindItem(window, "From scratch");
    Check(fresh.x > 0.F, "the refusal offers to start from scratch");
    Click(window, fresh);
    train();
    Check(artifacts::ReadArtifactHeader(window.Project().LatestCheckpoint()).updates <= updates && !window.StatusIsError(),
        "and the next Train does: " + window.Status());
}

/** @brief A training that stops when a suite passes: Studio says so, and trains without it once the suite is off. */
void GoalOfTheTraining(std::filesystem::path const& folder, std::vector<std::filesystem::path> const& programs)
{
    CopyReach(folder);
    std::filesystem::path const file = folder / "eval" / "smoke.json";
    auto suite = ReadOrderedJson(file);
    std::string const name = suite.at("suite");
    suite["gates"] = {{"mean_length", ">= 0"}};
    suite["during_training"] = {{"every_updates", 1}};
    WriteOrderedJson(file, suite);
    schema::Project project = schema::LoadProject(folder);
    project.program.train = schema::ProjectCommandLine{{}, {"train", "--project", "{project}", "--updates", "2", "--until-passed", name}};
    schema::SaveProject(project);
    {
        studio::ProjectWindow window(folder, programs);
        Check(window.Launch(schema::ProjectCommand::Train), "a training with a goal starts: " + window.Status());
        WaitForProgram(window);
        Check(window.Status() == "Goal reached at update 1. Press Play to watch it.",
            "the goal reached is said, with what to do next: " + window.Status());
    }
    suite["gates"] = {{"mean_length", ">= 1000000000"}};
    WriteOrderedJson(file, suite);
    {
        studio::ProjectWindow window(folder, programs);
        Check(window.Launch(schema::ProjectCommand::Train), "a training with a goal out of reach starts: " + window.Status());
        WaitForProgram(window);
        std::string const start = "Goal not reached: '" + name + "' at ";
        std::string const end = " of 1000000000. Press Train to continue, or Play to watch BEST (update 1).";
        Check(window.Status().rfind(start, 0) == 0 && window.Status().size() > start.size() + end.size()
                && window.Status().compare(window.Status().size() - end.size(), end.size(), end) == 0 && !window.StatusIsError(),
            "a goal not reached is a result, not an error, and says which test and how far it is: " + window.Status());
        // The summary of the ended run no longer says that all is well.
        window.Show(studio::ProjectWindow::Section::Run);
        std::string progress;
        Frame(window);
        Frame(window, &progress);
        Check(progress.find("Going well.") == std::string::npos, "an ended run that missed its goal is not 'Going well.': " + progress);
    }
    {
        // Without a test that ends the training, the tests of its last update still say whether it got there.
        project.program.train = schema::ProjectCommandLine{{}, {"train", "--project", "{project}", "--updates", "1"}};
        schema::SaveProject(project);
        studio::ProjectWindow window(folder, programs);
        Check(window.Launch(schema::ProjectCommand::Train), "a training whose test fails at the end starts: " + window.Status());
        WaitForProgram(window);
        Check(window.Status().rfind("Goal not reached: '" + name + "' at ", 0) == 0
                && window.Status().find("Press Train to continue") != std::string::npos,
            "a training that ends with its test failed does not just say 'finished': " + window.Status());
        project.program.train = schema::ProjectCommandLine{{},
            {"train", "--project", "{project}", "--updates", "1", "--fresh", "--until-passed", name}};
        schema::SaveProject(project);
        studio::ProjectWindow fresh(folder, programs);
        Check(fresh.Launch(schema::ProjectCommand::Train), "a training from zero with a goal out of reach starts: " + fresh.Status());
        WaitForProgram(fresh);
        Check(fresh.Status().rfind("Goal not reached: '" + name + "' at ", 0) == 0
                && fresh.Status().find("Choose Continue in Launch settings to train further.") != std::string::npos,
            "Train would start again from zero: it is not said to continue: " + fresh.Status());
        project.program.train = schema::ProjectCommandLine{{},
            {"train", "--project", "{project}", "--updates", "2", "--until-passed", name}};
        schema::SaveProject(project);
    }
    auto const trainsWithoutGoal = [&](std::string const& change) {
        studio::ProjectWindow window(folder, programs);
        Check(window.Launch(schema::ProjectCommand::Train), "a goal " + change + " does not block Train: " + window.Status());
        WaitForProgram(window);
        Check(window.Status() == "Train finished. Test '" + name + "' no longer runs during training, so it did not stop it.",
            "a goal " + change + " is said at the end: " + window.Status());
    };
    suite.erase("during_training");
    WriteOrderedJson(file, suite);
    trainsWithoutGoal("taken off the training");
    suite["suite"] = "renamed";
    WriteOrderedJson(folder / "eval" / "renamed.json", suite);
    std::filesystem::remove(file);
    trainsWithoutGoal("renamed");
}

/** @brief Moves the mouse along the top bar, from the right, until a tooltip says `text`; where it did, negative otherwise. */
float HoverTopBarFor(studio::ProjectWindow& window, std::string const& text)
{
    for (float x = ImGui::GetIO().DisplaySize.x; x > 0.F; x -= 10.F)
    {
        ImGui::GetIO().AddMousePosEvent(x, 25.F);
        // A tooltip waits a little.
        for (int frame = 0; frame < 30; ++frame)
        {
            std::string shown;
            Frame(window, &shown);
            if (shown.find(text) != std::string::npos) return x;
        }
    }
    ImGui::GetIO().AddMousePosEvent(-1.F, -1.F);
    Frame(window);
    return -1.F;
}

/**
 * @brief A project never trained has nothing to evaluate nor to play: the two buttons are dimmed
 *        and say "Train first.", nothing starts, and they come back once a training saved an agent.
 */
void NothingToPlayBeforeTraining(std::filesystem::path const& folder, std::vector<std::filesystem::path> const& programs)
{
    using Command = schema::ProjectCommand;
    CopyReach(folder);
    studio::ProjectWindow window(folder, programs);
    std::string idle;
    Frame(window, &idle);
    Check(window.NothingToRun(Command::Evaluate) == "Train first." && window.NothingToRun(Command::Inference) == "Train first."
            && window.NothingToRun(Command::Train).empty() && idle.find("Train first.") == std::string::npos,
        "before any training Evaluate and Play have nothing to run, and Train has: " + window.NothingToRun(Command::Evaluate));
    float const dimmed = HoverTopBarFor(window, "Train first.");
    Check(dimmed > 0.F, "hovering the dimmed button says what to do");
    if (dimmed > 0.F) Click(window, ImVec2(dimmed, 25.F));
    Check(!window.Running() && window.Status().empty() && !ConsoleHas(window, "> "), "and a click on it starts nothing: " + window.Status());
    for (Command const command : {Command::Evaluate, Command::Inference})
    {
        Check(!window.Launch(command) && !window.Running() && window.Status() == "No trained agent yet: press Train first."
                && !ConsoleHas(window, "> "),
            "asked anyway, nothing starts and the status says what to do: " + window.Status());
    }
    window.Launching().inference.role = "LATEST";
    Check(window.NothingToRun(Command::Inference) == "Train first.", "LATEST is the agent of a training too");
    window.Launching().inference.role.clear();
    window.Show(studio::ProjectWindow::Section::Evaluation);
    Frame(window);
    Frame(window);
    Click(window, window.Evaluation()->LastHotspots().exportMenu);
    Click(window, window.Evaluation()->LastHotspots().exportC99);
    std::string panel;
    Frame(window, &panel);
    Check(panel.find("Check compatibility") != std::string::npos && panel.find("Train first.") != std::string::npos,
        "the export panel has no agent to export: " + panel);

    Check(window.Launch(Command::Train), "Train starts: " + window.Status());
    WaitForProgram(window);
    Frame(window);
    PollUntil(window, [] { return false; }, std::chrono::milliseconds(1200));
    Frame(window, &panel);
    Check(panel.find("LATEST uses the last training save.") != std::string::npos && panel.find("Train first.") == std::string::npos,
        "the export panel still open sees the agent just saved: " + panel);
    for (bool const down : {true, false})
    {
        ImGui::GetIO().AddKeyEvent(ImGuiKey_Escape, down);
        Frame(window);
    }
    Check(window.NothingToRun(Command::Evaluate).empty() && window.NothingToRun(Command::Inference).empty(),
        "once a training saved an agent the two buttons are back by themselves: " + window.NothingToRun(Command::Evaluate));
    Check(HoverTopBarFor(window, "Train first.") < 0.F, "and no button says to train first");

    // BEST is asked while no test has passed: nothing to load, and the status says when there will be.
    window.Launching().evaluation.role = "BEST";
    std::string const noBest = "No BEST agent yet: it is kept when 'reach_smoke' passes during training. Train, or choose LATEST in Launch settings.";
    Check(window.NothingToRun(Command::Evaluate) == noBest, "BEST of a test that never passed: " + window.NothingToRun(Command::Evaluate));
    Check(!window.Launch(Command::Evaluate) && window.Status() == noBest && window.StatusIsError(),
        "asked anyway, the status says the same: " + window.Status());
    Check(window.NothingToRun(Command::Inference).empty(), "the choice of Evaluate is not the one of Play");
    window.Launching().evaluation.role = "LATEST";
    Check(window.NothingToRun(Command::Evaluate).empty(), "LATEST is there after a training");
}

/** @brief What the choice of another algorithm asks before Train, and what an old agent does not stop. */
void AnotherAlgorithm(std::filesystem::path const& into)
{
    using Fix = editor::ReadinessFix;
    std::filesystem::path const folder = CopyReach(into);
    auto const fixes = [](studio::ProjectWindow const& window) {
        std::vector<Fix> found;
        for (auto const& issue : window.Issues())
            if (issue.readiness) found.push_back(issue.fix);
        return found;
    };
    auto const has = [&](studio::ProjectWindow const& window, Fix fix) {
        std::vector<Fix> const found = fixes(window);
        return std::find(found.begin(), found.end(), fix) != found.end();
    };
    studio::ProjectWindow window(folder, {RunnerProgram()});
    Frame(window);
    Check(window.Launch(schema::ProjectCommand::Train), "PPO trains first: " + window.Status());
    WaitForProgram(window);
    Check(fixes(window).empty(), "and goes on with its own agent");

    for (editor::AlgorithmEntry const& entry : editor::AlgorithmCatalog())
        if (editor::CopiesATeacher(&entry)) window.Training()->Document().UseAlgorithm(&entry);
    Check(has(window, Fix::RecordTeacher) && has(window, Fix::CurriculumOff) && has(window, Fix::StartFresh),
        "a copy needs demonstrations, no curriculum, and an agent of its own");
    Check(!window.Launch(schema::ProjectCommand::Train) && !window.Running(), "Train says it before it starts anything");

    window.Repair(Fix::CurriculumOff);
    Check(!has(window, Fix::CurriculumOff) && !schema::LoadProject(folder).curriculumEnabled, "Fix switches the curriculum off");
    window.Repair(Fix::StartFresh);
    Check(!has(window, Fix::StartFresh) && window.Launching().start == studio::LaunchSettings::Start::Fresh,
        "Start from scratch is the choice of the launch settings: " + window.Status());
    editor::AlgorithmEntry const* const copy = window.Training()->Document().Algorithm();
    window.Training()->Document().UseAlgorithm(nullptr);
    Check(PollUntil(window, [&] { Frame(window); return window.Launching().start == studio::LaunchSettings::Start::Project; },
              std::chrono::seconds(5)),
        "with PPO chosen again, its agent goes on");
    window.Training()->Document().UseAlgorithm(copy);

    // The agent PPO left was made by another network: the teacher needs none.
    nlohmann::ordered_json network = ReadOrderedJson(folder / "network.json");
    for (auto& node : network.at("actor").at("nodes"))
        if (node.contains("width")) node["width"] = 24;
    WriteOrderedJson(folder / "network.json", network);
    Check(window.SaveAll(), "the choice is saved: " + window.Status());
    studio::ProjectWindow reopened(folder, {RunnerProgram()});
    Frame(reopened);
    Check(!reopened.Launch(schema::ProjectCommand::Evaluate), "Evaluate refuses the old agent: " + reopened.Status());
    reopened.Repair(Fix::RecordTeacher);
    Check(reopened.Running(), "the teacher is recorded all the same: " + reopened.Status());
    WaitForProgram(reopened);
    // This environment has none to play: ppokit-run says so, which means that it was reached.
    Check(ConsoleHas(reopened, "this environment has no teacher"), "ppokit-run was asked: " + ConsoleText(reopened));
}

/** @brief Play has a program of its own: a library that Train misses does not stop it. */
void PlayWithoutTheLibrariesOfTrain(std::filesystem::path const& into)
{
    using Command = schema::ProjectCommand;
    std::filesystem::path const folder = CopyReach(into);
    schema::Project project = schema::LoadProject(folder);
    project.environmentLibrary = "not_built_environment";
    project.program.inference = schema::ProjectCommandLine{"my_game", {"play"}};
    schema::SaveProject(project);
    studio::ProjectWindow const window(folder, {RunnerProgram()});
    Check(window.NotBuilt(Command::Train) && window.NotBuilt(Command::Evaluate) && !window.NotBuilt(Command::Inference),
        "each command waits for the libraries it needs");
}

/** @brief task.json changed in another editor while a choice waits to be saved: the choice stays, the advice is new. */
void TaskChangedWhileUnsaved(std::filesystem::path const& into)
{
    std::filesystem::path const folder = CopyReach(into);
    studio::ProjectWindow window(folder, {RunnerProgram()});
    Frame(window);
    for (editor::AlgorithmEntry const& entry : editor::AlgorithmCatalog())
        if (std::string_view(entry.name) == "sac") window.Training()->Document().UseAlgorithm(&entry);
    auto const asksTanh = [&] {
        auto const issues = window.Issues();
        return std::any_of(issues.begin(), issues.end(),
            [](auto const& issue) { return issue.fix == editor::ReadinessFix::TanhActions; });
    };
    nlohmann::ordered_json task = ReadOrderedJson(folder / "task.json");
    bool const already = !asksTanh();
    Check(!window.ChangeActionKind("move", editor::ActionKind{schema::ActionHead::Bernoulli})
            && window.Unsaved() && ReadOrderedJson(folder / "task.json") == task,
        "an action change cannot discard unsaved training settings");
    Check(TaskTab(window, "Observations").find("Save or revert") != std::string::npos,
        "the task explains the unsaved changes before the user starts a draft");
    for (auto& action : task.at("actions")) action["map"] = already ? "clip" : "tanh";
    WriteOrderedJson(folder / "task.json", task);
    Check(PollUntil(window, [&] { return asksTanh() == already; }, std::chrono::seconds(5)) && window.Unsaved(),
        "the page judges the task as it is now, and keeps the choice not saved yet");
}

/**
 * @brief A program that fails says why in the status line, in plain words and with what to do:
 *        the last sentence ppokit-run signed, without the folder of the project nor the name of an exception.
 */
void FailuresInPlainWords(std::filesystem::path const& root, std::vector<std::filesystem::path> const& programs)
{
    using Command = schema::ProjectCommand;
    std::filesystem::path const folder = CopyReach(root / "project");
    // Without its curriculum, which this small task completes in a fraction of a second: a training
    // asked to be long must still hold the project when the next one starts.
    schema::Project project = schema::LoadProject(folder);
    project.externalCurriculum.clear();
    schema::SaveProject(project);
    studio::ProjectWindow window(folder, programs);
    Check(window.Launch(Command::Train), "the project of the failures trains: " + window.Status());
    WaitForProgram(window);
    auto const said = [&](Command command, std::string const& what) {
        Check(window.Launch(command), what + " starts: " + window.Status());
        WaitForProgram(window);
        Check(window.StatusIsError() && window.Status().find("exit code") == std::string::npos
                && window.Status().find(folder.string()) == std::string::npos,
            what + ": the status is the cause, not an exit code nor a folder: " + window.Status());
        return window.Status();
    };

    // The same project trains elsewhere (another window, a terminal).
    {
        studio::ProjectWindow elsewhere(folder, programs);
        elsewhere.Launching().budget = studio::LaunchSettings::Budget::Absolute;
        elsewhere.Launching().updates = 1000000;
        Check(elsewhere.Launch(Command::Train), "a long training starts in another window: " + elsewhere.Status());
        // An update done, not the "Resuming ... at update 1." said before the training holds the project.
        for (int frame = 0; frame < 6000 && !ConsoleHas(elsewhere, "  episodes "); ++frame)
        {
            Frame(elsewhere);
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        Frame(elsewhere);
        Check(elsewhere.Running(), "the other window still trains: " + elsewhere.Status());
        Check(said(Command::Train, "Train while the project trains elsewhere")
                == "This project is busy in another window or a terminal: wait for it to end, or stop it there.",
            "a second training on the project says who holds it: " + window.Status());
        Frame(elsewhere);
        std::string last;
        for (std::string const& line : elsewhere.ConsoleLines()) last = line;
        Check(elsewhere.Running(), "and the first one goes on: " + elsewhere.Status() + " [" + last + "]");
        elsewhere.RequestStop();
        WaitForProgram(elsewhere);
    }

    // A game that draws nothing leaves its score: there was nothing else to see.
    Check(window.Launch(Command::Inference), "Play starts: " + window.Status());
    WaitForProgram(window);
    Check(!window.StatusIsError() && window.Status().rfind("Play finished: return per episode ", 0) == 0 && window.Status().back() == '.',
        "Play without a player ends with the score: " + window.Status());

    // A file the user chose that is not there.
    window.Launching().inference.role = "CUSTOM";
    std::snprintf(window.Launching().inference.customFile.data(), window.Launching().inference.customFile.size(), "elsewhere.ppokit");
    Check(said(Command::Inference, "Play of a file that is not there") == "No agent file at elsewhere.ppokit. Choose another one in Launch settings.",
        "a custom agent file that does not exist is named: " + window.Status());
    window.Launching().inference.role.clear();

    // A file broken after the window read it: the program refuses it, and the status says which and where.
    std::string const kept = ReadText(folder / "eval" / "smoke.json");
    std::ofstream(folder / "eval" / "smoke.json") << "{ \"schema\": ,,, }";
    std::string const broken = said(Command::Evaluate, "Evaluate with a broken test file");
    std::string const fix = " Fix the file, then press Evaluate.";
    Check(broken.rfind("Nothing was started: smoke.json cannot be read, line 1.", 0) == 0
            && broken.find("json.exception") == std::string::npos && broken.size() > fix.size()
            && broken.compare(broken.size() - fix.size(), fix.size(), fix) == 0,
        "a file that does not read is named with the place and what to do: " + broken);
    Check(ConsoleHas(window, "json.exception"), "the Console keeps the error as the program gave it");
    std::ofstream(folder / "eval" / "smoke.json") << kept;

#ifndef _WIN32
    // A training that can only start from scratch: the message has the button that asks for it.
    {
        std::filesystem::path const refusing = root / "refusing";
        std::filesystem::create_directories(refusing);
        std::ofstream(refusing / "ppokit-run") << "#!/bin/sh\necho \"$@\"\n"
            "case \"$*\" in *--fresh*) exit 0;; esac\necho 'ppokit-run: the task changed: start from scratch (--fresh)' >&2\nexit 1\n";
        std::filesystem::permissions(refusing / "ppokit-run", std::filesystem::perms::owner_all, std::filesystem::perm_options::add);
        std::filesystem::path const trained = CopyReach(root / "refused");
        std::filesystem::copy(folder / "checkpoints", trained / "checkpoints", std::filesystem::copy_options::recursive);
        studio::ProjectWindow refused(trained, {refusing / "ppokit-run"});
        Check(refused.Launch(Command::Train), "a training of another task starts: " + refused.Status());
        WaitForProgram(refused);
        Check(refused.StatusIsError() && refused.Status() == "Train failed: the task changed: start from scratch.",
            "the status says the way out: " + refused.Status());
        ImVec2 const fresh = FindItem(refused, "From scratch");
        Check(fresh.x >= 0.F, "and offers it");
        Click(refused, fresh);
        Check(refused.Launching().start == studio::LaunchSettings::Start::Fresh
                && refused.Status() == "The next Train starts from scratch. The former agent will be archived.",
            "one click asks for it: " + refused.Status());
        std::string text;
        Frame(refused, &text);
        Check(text.find("[ From scratch ]") == std::string::npos, "the offer goes with its message: " + text);
        Check(refused.Launch(Command::Train), "the next Train starts: " + refused.Status());
        WaitForProgram(refused);
        Check(ConsoleHas(refused, "--fresh") && !refused.StatusIsError(), "from scratch: " + refused.Status());
    }

    // A program ended from outside, and one that crashes: a shell that sends itself the signal.
    auto const endedBy = [&](char const* signal) {
        std::filesystem::path const own = CopyReach(root / (std::string("ended_by_") + signal));
        std::filesystem::path const program = own / "own_trainer";
        std::ofstream(program) << "#!/bin/sh\nkill -" << signal << " $$\n";
        std::filesystem::permissions(program, std::filesystem::perms::owner_all, std::filesystem::perm_options::add);
        auto project = schema::LoadProject(own);
        project.program.executable = "own_trainer";
        project.program.train = schema::ProjectCommandLine{{}, {}};
        schema::SaveProject(project);
        studio::ProjectWindow owned(own, {program});
        Check(owned.Launch(Command::Train), std::string("a program that ends by ") + signal + " starts: " + owned.Status());
        WaitForProgram(owned);
        Check(owned.StatusIsError(), "a program ended by a signal is a failure");
        return owned.Status();
    };
    std::string const killed = endedBy("KILL");
    Check(killed == "Train was killed from outside (often a lack of memory).", "a killed program says so: " + killed);
    std::string const crashed = endedBy("SEGV");
    Check(crashed == "Train crashed: see the Console.", "a crash is called a crash: " + crashed);
#endif
}

/**
 * @brief A configuration file repaired in another editor is read by itself: the page is back with
 *        its form, without a click and without opening the project again.
 */
void RepairedFileIsReadAgain(std::filesystem::path const& into)
{
    using Section = studio::ProjectWindow::Section;
    std::filesystem::path const folder = CopyReach(into);
    auto const breakFile = [&](char const* file) {
        std::string kept = ReadText(folder / file);
        std::ofstream(folder / file) << "{ this is not JSON";
        return kept;
    };
    {
        std::string const kept = breakFile("training.json");
        studio::ProjectWindow window(folder, {RunnerProgram()});
        window.Show(Section::Training);
        std::string page;
        Frame(window);
        Frame(window, &page);
        Check(window.Training() == nullptr && !window.IssueText(Section::Training).empty() && page.find("cannot be read") != std::string::npos,
            "a training.json that does not read leaves the page without its form: " + page);
        std::ofstream(folder / "training.json") << kept;
        PollUntil(window, [&] { return window.Issues().empty(); }, std::chrono::seconds(5));
        Frame(window, &page);
        Check(window.Training() != nullptr && window.Issues().empty() && page.find("cannot be read") == std::string::npos,
            "the repaired file is read by itself: the form is back: " + window.IssueText(Section::Training));
        Check(std::count_if(window.ConsoleLines().begin(), window.ConsoleLines().end(),
                  [](std::string const& line) { return line.rfind("! training.json", 0) == 0; }) == 1,
            "the Console said the error once, not at each reading");
    }
    for (char const* const file : {"training.json", "eval/smoke.json", "task.json"})
    {
        std::string const kept = breakFile(file);
        studio::ProjectWindow window(folder, {RunnerProgram()});
        Frame(window);
        Check(!window.Issues().empty() && (window.Training() == nullptr || window.Evaluation() == nullptr),
            std::string("a broken ") + file + " is a problem of the project");
        // Train asked on the broken project: the status names the file, not an exit code.
        if (window.Launch(schema::ProjectCommand::Train)) WaitForProgram(window);
        Check(window.Status() == "Nothing was started: " + std::filesystem::path(file).filename().string()
                    + " cannot be read, line 1. Fix the file, then press Train."
                && window.StatusIsError(),
            std::string("Train with a broken ") + file + " says which file does not read: " + window.Status());
        std::ofstream(folder / file) << kept;
        Check(PollUntil(window, [&] { return window.Issues().empty(); }, std::chrono::seconds(5))
                && window.Network() != nullptr && window.Training() != nullptr && window.Evaluation() != nullptr,
            std::string("a repaired ") + file + " is read by itself, and every page is back: " + window.IssueText(Section::Training)
                + window.IssueText(Section::Evaluation) + window.IssueText(Section::Task));
        Check(window.Status().empty(), "what the status said of the broken file goes with the problem: " + window.Status());
        window.Show(Section::Evaluation);
        std::string page;
        Frame(window);
        Frame(window, &page);
        Check(page.find("reach_smoke") != std::string::npos, "the tests are on their page again: " + page);
    }
}

/**
 * @brief The files of the project written by another editor while the window is open: a page
 *        without unsaved changes shows them by itself; one with unsaved changes keeps them, and
 *        its Save overwrites nothing.
 */
void FilesChangedInAnotherEditor(std::filesystem::path const& into);

/**
 * @brief training.json, then project.json, written while the window is open, as someone who
 *        makes a project file by file does: nothing was changed in Studio, so nothing stands in the way.
 */
void FilesWrittenWhileOpen(std::filesystem::path const& into)
{
    std::filesystem::path const folder = CopyReach(into);
    std::filesystem::path const training = folder / "training.json";
    std::filesystem::path const manifest = folder / "project.json";
    std::string const trainingText = ReadText(training);
    auto const soon = std::chrono::seconds(5);
    std::filesystem::remove(training);
    studio::ProjectWindow window(folder, {RunnerProgram()});
    Frame(window);
    Check(window.Training() != nullptr && !window.Unsaved(), "the defaults of a missing training.json are no unsaved change");
    std::ofstream(training, std::ios::binary) << trainingText;
    Check(window.SaveAll() && ReadText(training) == trainingText, "a file just written is not overwritten: " + window.Status());
    nlohmann::ordered_json const ppo = ReadOrderedJson(training).at("ppo");
    Check(PollUntil(window,
              [&] { return window.Training() != nullptr && window.Issues().empty()
                      && window.Training()->Document().Values()[core::PpoParameter::Epochs] == ppo.at("epochs"); }, soon),
        "the new training.json is read by itself");

    std::string const kept = ReadText(manifest);
    nlohmann::ordered_json changed = ReadOrderedJson(manifest);
    changed["name"] = "renamed";
    WriteOrderedJson(manifest, changed);
    Check(PollUntil(window, [&] { return window.Project().name == "renamed"; }, soon) && window.Issues().empty(),
        "a project.json written in another editor is taken by itself");
    std::ofstream(manifest) << "{ broken";
    Check(PollUntil(window, [&] { return !window.Issues().empty(); }, soon) && window.Project().name == "renamed"
            && window.Training() != nullptr, "broken, it is a problem and the project stays as it was");
    std::ofstream(manifest, std::ios::binary) << kept;
    Check(PollUntil(window, [&] { return window.Issues().empty() && window.Project().name != "renamed"; }, soon),
        "and it is taken once repaired");
    window.Training()->Document().Set(core::PpoParameter::Epochs, 3.0);
    WriteOrderedJson(manifest, changed);
    PollUntil(window, [] { return false; }, std::chrono::milliseconds(1500));
    Check(window.Project().name != "renamed" && window.Unsaved(), "an unsaved change is not dropped for project.json");
    Check(window.SaveAll() && PollUntil(window, [&] { return window.Project().name == "renamed"; }, soon),
        "once saved, project.json is taken");
}

void FilesChangedInAnotherEditor(std::filesystem::path const& into)
{
    std::filesystem::path const folder = CopyReach(into);
    std::filesystem::path const training = folder / "training.json";
    std::filesystem::path const suite = folder / "eval" / "smoke.json";
    auto const writeEpochs = [&](int epochs) {
        nlohmann::ordered_json json = ReadOrderedJson(training);
        json["ppo"]["epochs"] = epochs;
        WriteOrderedJson(training, json);
    };
    auto const epochs = [](studio::ProjectWindow& window) {
        return window.Training() == nullptr ? -1. : window.Training()->Document().Values()[core::PpoParameter::Epochs];
    };
    auto const soon = std::chrono::seconds(5);
    studio::ProjectWindow window(folder, {RunnerProgram()});
    Frame(window);
    Check(window.Training() != nullptr && window.Evaluation() != nullptr, "the project opens with its pages");

    writeEpochs(7);
    Check(PollUntil(window, [&] { return epochs(window) == 7.; }, soon), "a value written in another editor is shown by itself");
    std::string const kept = ReadText(training);
    std::ofstream(training) << "{ broken";
    Check(PollUntil(window, [&] { return window.Training() == nullptr; }, soon) && !window.Issues().empty(),
        "a file broken in another editor is a problem of its page, not old values");
    std::ofstream(training) << kept;
    Check(PollUntil(window, [&] { return epochs(window) == 7. && window.Issues().empty(); }, soon), "and it is back once repaired");

    // Changed on both sides: neither the page nor the file loses anything.
    window.Training()->Document().Set(core::PpoParameter::Epochs, 3.0);
    writeEpochs(9);
    std::string const theirs = ReadText(training);
    PollUntil(window, [] { return false; }, std::chrono::milliseconds(1500));
    Check(epochs(window) == 3. && window.Unsaved(), "an unsaved change is not replaced by the file");
    Check(!window.SaveAll() && ReadText(training) == theirs
            && window.Status() == "training.json was not saved: the file changed on disk. Press Revert, then change it again.",
        "Save overwrites nothing and says what to do: " + window.Status());
    window.Training()->Revert();
    Check(epochs(window) == 9. && !window.Unsaved(), "Revert shows the file as it is");
    window.Training()->Document().Set(core::PpoParameter::Epochs, 3.0);
    Check(window.SaveAll() && ReadOrderedJson(training).at("ppo").at("epochs") == 3, "then a change is saved: " + window.Status());

    // A metric added to the task is a change its pages have to know: a test may use it at once.
    nlohmann::ordered_json task = ReadOrderedJson(folder / "task.json");
    task["metrics"]["laps"] = nlohmann::ordered_json::object({{"kind", "number"}});
    WriteOrderedJson(folder / "task.json", task);
    nlohmann::ordered_json changed = ReadOrderedJson(suite);
    changed["gates"]["laps.mean"] = ">= 1";
    WriteOrderedJson(suite, changed);
    Check(PollUntil(window,
              [&] { return window.Issues().empty() && window.Evaluation() != nullptr
                      && window.Evaluation()->Document().Suites().front().gates.size() == 3; }, soon),
        "a metric added in another editor is known to the tests: " + window.IssueText(studio::ProjectWindow::Section::Evaluation));
    changed["episodes"] = 11;
    WriteOrderedJson(suite, changed);
    Check(PollUntil(window,
              [&] { return window.Evaluation() != nullptr && window.Evaluation()->Document().Suites().front().episodesPerSeed == 11; }, soon),
        "a test written in another editor is shown by itself");
    window.Evaluation()->Document().Suite(0).episodesPerSeed = 5;
    changed["episodes"] = 12;
    WriteOrderedJson(suite, changed);
    std::string const theirSuite = ReadText(suite);
    Check(!window.SaveAll() && ReadText(suite) == theirSuite && window.Status().find("the file changed on disk") != std::string::npos,
        "Save overwrites no test changed meanwhile: " + window.Status());
}

#if defined(PPOKIT_GRAPH_NETWORK)
/** @brief A project without network.json: the network comes first, Train writes nothing, and the page draws it. */
void NetworkStillToDraw(std::filesystem::path const& into)
{
    std::filesystem::path const folder = into / "network_to_draw";
    CopyReach(folder);
    std::filesystem::path const network = folder / "network.json";
    std::filesystem::path const training = folder / "training.json";
    std::string const complete = ReadText(network);
    std::filesystem::remove(network);
    std::filesystem::remove(training);
    std::string text;
    {
        // The network of this project is compiled into its library: no file is needed.
        studio::ProjectWindow compiled(folder, {RunnerProgram()});
        compiled.Show(studio::ProjectWindow::Section::Overview);
        Frame(compiled);
        Frame(compiled, &text);
        Check(compiled.Network() == nullptr && ViewText(text).find("Press Train to start.") != std::string::npos,
            "a compiled network has nothing to draw: [" + ViewText(text) + "]");
    }
    auto project = schema::LoadProject(folder);
    project.networkLibrary = PPOKIT_GRAPH_NETWORK;
    schema::SaveProject(project);
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(studio::ProjectWindow::Section::Overview);
    Frame(window);
    Frame(window, &text);
    Check(ViewText(text).find("Draw the network first") != std::string::npos && ViewText(text).find("Press Train") == std::string::npos,
        "the Overview names the next step: [" + ViewText(text) + "]");
    Check(!window.Launch(schema::ProjectCommand::Train) && !window.Running() && window.Status().find("Nothing was started") == 0
            && !std::filesystem::exists(training) && !std::filesystem::exists(network),
        "Train starts nothing and writes no file: " + window.Status());
    Check(window.Network() != nullptr && !window.Network()->Dirty(), "the page is an empty drawing, with nothing to save");

    // The file is typed while a drawing waits: the drawing stays until the user takes the file.
    auto const soon = std::chrono::seconds(5);
    window.Network()->DropBlock("MLP", ImVec2(500.F, 400.F));
    auto const write = [&network](std::string const& text) { std::ofstream(network, std::ios::binary) << text; };
    write("{ broken");
    window.Show(studio::ProjectWindow::Section::Network);
    char const* const useFile = "Open the file and lose this drawing";
    Check(PollUntil(window, [&] { Frame(window, &text); return text.find(useFile) != std::string::npos; }, soon), "the page offers the file");
    Click(window, window.Network()->LastHotspots().useFile);
    Frame(window);
    Frame(window, &text);
    Check(window.Network() != nullptr && window.Network()->Dirty() && text.find("the drawing is kept") != std::string::npos,
        "a file that does not read leaves the drawing: " + text);
    ImVec2 const link = window.Network()->LastHotspots().useFile;
    std::filesystem::remove(network);
    Click(window, link);
    Frame(window);
    Frame(window, &text);
    Check(window.Network() != nullptr && window.Network()->Dirty() && text.find("no longer there: the drawing is kept") != std::string::npos,
        "a file removed meanwhile does not empty the page: " + text);
    window.Network()->WatchFile();
    Frame(window, &text);
    Check(text.find(useFile) == std::string::npos, "and it is not offered any more");
    write(complete);
    window.Network()->WatchFile();
    Frame(window);
    Click(window, window.Network()->LastHotspots().useFile);
    Frame(window);
    Frame(window, &text);
    auto const shown = [&] {
        return window.Network() != nullptr && !window.Network()->Dirty() && window.Network()->ValidationText().empty();
    };
    Check(shown() && ReadText(network) == complete && text.find("network.json opened.") != std::string::npos,
        "then the page shows the file, which is unchanged");

    // Nothing to save, and the file goes: the page may be its last copy.
    std::filesystem::remove(network);
    Check(PollUntil(window, [&] { Frame(window); return window.Network()->Dirty(); }, soon) && window.Network()->ValidationText().empty(),
        "the drawing of a removed file stays, to be saved");
    Check(window.Network()->Save() && std::filesystem::exists(network) && shown(), "one Save writes it again");
    std::filesystem::remove(network);
    Check(PollUntil(window, [&] { Frame(window); return window.Network()->Dirty(); }, soon), "removed again");
    write("{");
    Check(PollUntil(window, [&] { Frame(window, &text); return text.find("cannot be read") != std::string::npos; }, soon)
            && window.Network() != nullptr && window.Network()->ValidationText().empty(),
        "a file that comes back broken does not take the drawing: " + text);
    write(complete);
    Check(PollUntil(window, [&] { Frame(window); return shown(); }, soon) && ReadText(network) == complete,
        "a file that comes back is read again by itself");
}
#endif

#if defined(PPOKIT_PONG_PROJECT) && !defined(_WIN32)
/** @brief A copy of Pong with the libraries of the build, trained for one update. */
void CopyPong(std::filesystem::path const& folder)
{
    std::filesystem::create_directories(folder);
    std::filesystem::copy(PPOKIT_PONG_PROJECT, folder, std::filesystem::copy_options::recursive);
    auto network = ReadOrderedJson(folder / "network.json");
    network["components"] = {PPOKIT_PONG_VISUALISER};
    WriteOrderedJson(folder / "network.json", network);
    auto project = schema::LoadProject(folder);
    project.environmentLibrary = PPOKIT_PONG_ENVIRONMENT;
    project.networkLibrary = PPOKIT_GRAPH_NETWORK;
    project.program.train = schema::ProjectCommandLine{{}, {"train", "--project", "{project}", "--updates", "1"}};
    schema::SaveProject(project);
}

/** @brief Watch beside an episode opens it: without a replay of this agent, one click records it first. */
void WatchRecordsTheReplay(std::filesystem::path const& folder)
{
    using Command = schema::ProjectCommand;
    using Section = studio::ProjectWindow::Section;
    CopyPong(folder);
    std::filesystem::path const log = folder / "viewer-starts.txt";
    std::filesystem::path const fakeViewer = folder / "ppokit-viewer";
    std::ofstream(fakeViewer) << "#!/bin/sh\necho \"$@\" >> '" << log.string() << "'\nexec sleep 60\n";
    std::filesystem::permissions(fakeViewer, std::filesystem::perms::owner_all, std::filesystem::perm_options::add);
    auto const opened = [&log] {
        std::vector<std::string> replays;
        std::ifstream stream(log);
        for (std::string line; std::getline(stream, line);)
            if (line.find(".ppkr") != std::string::npos) replays.push_back(line);
        return replays;
    };
    studio::ProjectWindow window(folder, {RunnerProgram(), fakeViewer});
    Check(window.Launch(Command::Train), "Pong trains: " + window.Status());
    WaitForProgram(window);
    PollUntil(window, [&] { return !window.ViewerRunning(); }, std::chrono::seconds(5));
    Check(window.Launch(Command::Evaluate, "pong_validation"), "and is evaluated: " + window.Status());
    WaitForProgram(window);
    window.Show(Section::Evaluation);
    Frame(window);
    Frame(window);
    window.Evaluation()->SelectSuite("pong_validation");
    Frame(window);
    auto const watch = [&] { Click(window, window.Evaluation()->LastHotspots().firstWatch); };
    auto const settled = [&](std::size_t replays) {
        return PollUntil(window, [&] { return !window.Running() && !window.ReplayViewerPending() && opened().size() == replays; },
            std::chrono::seconds(60));
    };

    watch();
    Check(window.Running() && LastCommand(window).find(" --replay") != std::string::npos,
        "Watch records the replay that is missing: " + LastCommand(window) + " / " + window.Status());
    Check(settled(1) && opened().back().find("evaluation_pong_validation.ppkr") != std::string::npos
            && window.Status().rfind("Replay of episode ", 0) == 0,
        "then opens the episode, without another click: " + window.Status());
    watch();
    Check(!window.Running() && settled(2), "once recorded, Watch opens it at once: " + window.Status());

    // Left while it records: no window opens over another page.
    std::filesystem::remove(folder / "checkpoints" / "evaluation_pong_validation.ppkr");
    watch();
    Check(window.Running(), "the replay that was removed is recorded again: " + window.Status());
    window.Show(Section::Overview);
    WaitForProgram(window);
    window.Show(Section::Evaluation);
    PollUntil(window, [] { return false; }, std::chrono::milliseconds(300));
    Check(opened().size() == 2 && window.Status() == "Replay ready. Choose Watch next to an episode.",
        "the page was left: the replay waits for a click: " + window.Status());

    // Another suite is shown when it ends, with a replay of its own: that one was not asked for.
    Check(window.Launch(Command::Evaluate, "pong_confirmation"), "the other suite is evaluated: " + window.Status());
    WaitForProgram(window);
    auto const show = [&](char const* suite) {
        window.Evaluation()->SelectSuite(suite);
        Frame(window);
        Frame(window);
    };
    show("pong_confirmation");
    watch();
    Check(settled(3) && opened().back().find("evaluation_pong_confirmation.ppkr") != std::string::npos,
        "and has its replay: " + window.Status());
    show("pong_validation");
    std::filesystem::remove(folder / "checkpoints" / "evaluation_pong_validation.ppkr");
    watch();
    Check(window.Running(), "the replay that was removed is recorded again: " + window.Status());
    show("pong_confirmation");
    WaitForProgram(window);
    PollUntil(window, [] { return false; }, std::chrono::milliseconds(300));
    Check(opened().size() == 3 && window.Status() == "Replay ready. Choose Watch next to an episode.",
        "another suite was chosen: no episode of it opens: " + window.Status());
    show("pong_validation");

    // With changes to save the evaluation shown is not the one that would be recorded.
    std::filesystem::remove(folder / "checkpoints" / "evaluation_pong_validation.ppkr");
    window.Evaluation()->Document().Suite(0).episodesPerSeed += 1;
    Frame(window);
    watch();
    Check(!window.Running() && window.Status() == "Save your changes, then evaluate again before recording.",
        "unsaved changes come first: " + window.Status());
    window.Evaluation()->Revert();
    window.ReadyToClose();
    PollUntil(window, [&] { return !window.ViewerRunning(); }, std::chrono::seconds(5));
}

/**
 * @brief The game window closed during Play (Esc, its close button) ends Play, which says so;
 *        a training goes on without its window.
 * @details The Pong example has a world and a visualiser. A shell script stands for
 *          ppokit-viewer: it lives a second, then exits as a closed window does.
 */
void ClosingTheGameEndsPlay(std::filesystem::path const& folder)
{
    using Command = schema::ProjectCommand;
    CopyPong(folder);
    std::filesystem::path const fakeViewer = folder / "ppokit-viewer";
    auto const viewerExits = [&](int code) {
        std::ofstream(fakeViewer) << "#!/bin/sh\nsleep 1\nexit " << code << "\n";
        std::filesystem::permissions(fakeViewer, std::filesystem::perms::owner_all, std::filesystem::perm_options::add);
    };
    viewerExits(0);
    studio::ProjectWindow window(folder, {RunnerProgram(), fakeViewer});
    Check(window.Launch(Command::Train), "the project with a game window trains: " + window.Status());
    WaitForProgram(window);
    Check(ConsoleHas(window, "< exit code 0"), "a short training ends by itself: " + window.Status());
    PollUntil(window, [&] { return !window.ViewerRunning(); }, std::chrono::seconds(5));

    Check(window.Launch(Command::Inference) && window.ViewerRunning(), "Play opens its game window: " + window.Status());
    bool ended = PollUntil(window, [&] { return !window.Running(); }, std::chrono::seconds(30));
    Frame(window);
    Check(ended && window.Status() == "Play stopped: its game window was closed." && !window.StatusIsError(),
        "the game window closed ends Play, and the status says so: " + window.Status());

    // "Check evaluation X-ray" records what it needs itself: one click, no command to type.
    window.Show(studio::ProjectWindow::Section::Run);
    window.Dashboard().SelectTab(studio::TrainingDashboardView::Tab::Learning);
    Frame(window);
    window.Dashboard().CheckXray();
    PollUntil(window, [&] { return !window.Dashboard().CheckingXray() && !window.Running(); }, std::chrono::seconds(30));
    std::string learning;
    Frame(window);
    Frame(window, &learning);
    learning = ViewText(learning);
    Check(LastCommand(window).find(" --model LATEST --replay --xray") != std::string::npos
            && window.Shown() == studio::ProjectWindow::Section::Run && learning.find("X-ray of 'pong_validation' checked: over ") != std::string::npos
            && window.Status() == "X-ray recorded."
            && learning.find("ppokit-run") == std::string::npos,
        "the X-ray is recorded, then checked, on the same page: " + learning + " / " + window.Status());
    // The interface remembers the tab: the next window opens on the first one.
    window.Dashboard().SelectTab(studio::TrainingDashboardView::Tab::Rewards);
    Frame(window);

    viewerExits(3);
    Check(window.Launch(Command::Inference), "Play starts again: " + window.Status());
    ended = PollUntil(window, [&] { return !window.Running(); }, std::chrono::seconds(30));
    Frame(window);
    Check(ended && window.Status() == "Play stopped: its game window closed with an error." && window.StatusIsError(),
        "a game window that fails ends Play too, as a problem: " + window.Status());

    // A training is watched, not played: it goes on when its window is closed.
    viewerExits(0);
    window.Launching().budget = studio::LaunchSettings::Budget::Absolute;
    window.Launching().updates = 1000000;
    Check(window.Launch(Command::Train) && window.ViewerRunning(), "a long training opens its window: " + window.Status());
    Check(PollUntil(window, [&] { return !window.ViewerRunning(); }, std::chrono::seconds(10)), "the window of the training is closed");
    PollUntil(window, [&] { return !window.Running(); }, std::chrono::seconds(2));
    Check(window.Running(), "the training goes on without its window: " + window.Status());
    Click(window, window.StopButtonCenter());
    WaitForProgram(window);
    Check(window.Status() == "Train stopped, as you asked.", "and stops when asked: " + window.Status());

    // Another viewer listens on the port already: the page says so, for a training that goes on and for Play that ends.
    live::DatagramReceiver const other(0);
    std::string refusal;
    try { live::DatagramReceiver const second(other.Port()); }
    catch (std::runtime_error const& taken) { refusal = taken.what(); }
    std::ofstream(fakeViewer) << "#!/bin/sh\nsleep 1\necho 'ppokit-viewer: " << refusal << "' >&2\nexit 1\n";
    std::string const uses = "another viewer already uses port " + std::to_string(other.Port()) + ". Close it";
    std::string const change = ", or change \"port\" in network.json.";
    Check(window.Launch(Command::Train), "a training starts beside another viewer: " + window.Status());
    PollUntil(window, [&] { return window.StatusIsError(); }, std::chrono::seconds(10));
    Check(window.Running() && window.Status() == "No live view: " + uses + " and press Open viewer" + change,
        "a live view that cannot open is said on the page, and the training goes on: " + window.Status());
    Click(window, window.StopButtonCenter());
    WaitForProgram(window);
    Check(window.Launch(Command::Inference), "Play starts beside another viewer: " + window.Status());
    ended = PollUntil(window, [&] { return !window.Running(); }, std::chrono::seconds(30));
    Frame(window);
    Check(ended && window.Status() == "Play stopped: " + uses + change && window.StatusIsError(),
        "and Play says it in the same words: " + window.Status());

    // A replay asked during Play takes the one game window: nothing is left to watch, Play ends too.
    std::ofstream(fakeViewer) << "#!/bin/sh\nexec sleep 30\n";
    Check(window.Launch(Command::Inference) && window.ViewerRunning(), "Play opens a window that stays: " + window.Status());
    studio::ReplayRequest replay;
    replay.replays = {{folder / "a.ppkr", "update 0"}};
    Check(window.OpenReplayViewer(replay), "a replay is accepted during Play: " + window.Status());
    ended = PollUntil(window, [&] { return !window.Running() && !window.ReplayViewerPending(); }, std::chrono::seconds(30));
    Frame(window);
    Check(ended && window.ViewerRunning() && window.Status() == "Play stopped: the replay takes its window." && !window.StatusIsError(),
        "Play ends, says why, and the replay has the window: " + window.Status());
}
#endif

void MissingProgram(std::filesystem::path const& folder)
{
    studio::ProjectWindow window(folder, {});
    schema::Project const& project = window.Project();
    Check(project.program.executable == "ppokit-run", "the copy names the common runtime");
    if (schema::FindProgram(project, schema::ProjectCommand::Train, {}).empty())
    {
        Check(!window.Launch(schema::ProjectCommand::Train)
                && window.Status() == "ppokit-run is missing beside ppokit-studio: install PPOStudio again.",
            "a missing program is explained, without a build command: " + window.Status());
    }
}

/** @brief An installed studio, while the build folder it comes from still exists: two copies of each program. */
void InstalledBesideItsBuild(std::filesystem::path const& root, std::filesystem::path const& folder)
{
    std::string const extension = RunnerProgram().extension().string();
    std::filesystem::path const installed = root / "installed" / "bin";
    std::filesystem::path const build = root / "build";
    std::filesystem::create_directories(installed);
    std::filesystem::create_directories(build);
    for (std::filesystem::path const& bin : {installed, build})
    {
        std::ofstream(bin / ("ppokit-run" + extension)) << "program";
    }
    std::filesystem::path const onlyBuilt = build / ("lander_environment" + extension);
    auto const programs = studio::KnownPrograms(installed, {build / ("ppokit-run" + extension), onlyBuilt});
    schema::Project const project = schema::LoadProject(folder);
    Check(schema::FindProgram(project, schema::ProjectCommand::Train, programs) == installed / ("ppokit-run" + extension),
        "the ppokit-run installed with the studio is used, not refused because the build has one too");
    Check(std::find(programs.begin(), programs.end(), onlyBuilt) != programs.end(),
        "what only the build has stays known");
}

void StartScreen(std::filesystem::path const& root, std::vector<std::filesystem::path> const& programs)
{
    studio::StudioApp app(root / "recent.txt", programs);
    Frame(app);
    Check(!app.OpenProject(root / "not-a-project") && app.Project() == nullptr, "a folder without project.json is refused");
    Frame(app);
    Check(app.CreateProject("lander", root, false) && app.Project() != nullptr, "a new project is created and opened");
    Check(!schema::LoadProject(root / "lander").RunsCommonCurriculum()
            && std::filesystem::exists(root / "lander" / "curriculum.json"),
        "a new project trains without curriculum unless asked, and keeps one to switch on");
    Check(std::filesystem::exists(root / "lander" / "project.json") && std::filesystem::exists(root / "lander" / "components"),
        "the new project has its files and folders");
    Frame(app);
    Frame(app);
    Check(app.Start().Recent().size() == 1, "the opened project is remembered");
    Check(app.RequestQuit() && app.QuitConfirmed(), "quitting with nothing unsaved needs no question");
}

/**
 * @brief A project run by its own program (here the PC-7 project made so: its own executable,
 *        no training.json, a compiled network): the network opens read-only, the training
 *        settings stay in the program's settings file (no training.json is written), and
 *        nothing is saved.
 */
void ProgramSettingsProject(std::filesystem::path const& into)
{
    std::filesystem::copy(PPOKIT_FLIGHT_PC7_PROJECT, into,
        std::filesystem::copy_options::recursive | std::filesystem::copy_options::skip_existing);
    std::filesystem::remove_all(into / "checkpoints");
    std::filesystem::remove(into / "training.json");
    nlohmann::ordered_json project = ReadOrderedJson(into / "project.json");
    project.erase("libraries");
    project["program"] = {{"executable", "flight_own_program"}, {"train", {"--project", "{project}"}},
        {"evaluate", {"--project", "{project}", "--evaluate"}}, {"inference", {"--project", "{project}"}}};
    project["networkEditable"] = false;
    // A curriculum file is run by ppokit-run only: a program of its own declares none.
    project.erase("externalCurriculum");
    project.erase("externalCurriculumProgress");
    WriteOrderedJson(into / "project.json", project);
    nlohmann::ordered_json network = ReadOrderedJson(into / "network.json");
    network.erase("components");
    network.erase("observers");
    WriteOrderedJson(into / "network.json", network);

    studio::ProjectWindow window(into, {});
    Check(window.Issues().empty(), "the own-program project is complete");
    using Section = studio::ProjectWindow::Section;
    for (Section const section :
        {Section::Overview, Section::Network, Section::Training, Section::Evaluation, Section::Task, Section::Run})
    {
        window.Show(section);
        Frame(window);
        Frame(window);
    }
    window.Show(Section::Overview);
    Frame(window);
    window.Show(Section::Curriculum);
    std::string curriculum;
    Frame(window, &curriculum);
    Check(window.Shown() == Section::Task && curriculum.find("Task Settings") != std::string::npos
            && curriculum.find("Task Settings Curriculum") == std::string::npos,
        "a project without a curriculum file has no Curriculum page: " + curriculum);
    window.Show(Section::Environment);
    window.Scenario().SetWholeFileShown(true);
    std::string environment;
    Frame(window, &environment);
    Check(environment.find("| Name | Gear up share | Heading offset degrees | Kind | Other settings |") != std::string::npos
            && environment.find("| runway-heading-offset | 0 | [0, 10] | approach | Bearing degrees [0, 0]") != std::string::npos,
        "the stages of the start scale are a table: the fields they all have in columns, the others on the same row: "
            + environment);
    Check(window.Network() != nullptr && window.Network()->ReadOnly(), "a compiled network opens read-only");
    Check(window.Training() == nullptr, "a project with its own settings file has no PPOKit training view");
    Check(!window.Unsaved(), "reading the own-program project changes nothing");
    std::string const shownOnly = ReadText(into / "network.json");
    std::filesystem::remove(into / "network.json");
    Check(PollUntil(window, [&] { Frame(window); return window.Network() == nullptr; }, std::chrono::seconds(5)) && !window.Unsaved(),
        "a network that is only shown leaves nothing to save when its file goes");
    std::ofstream(into / "network.json", std::ios::binary) << shownOnly;
    Check(PollUntil(window, [&] { Frame(window); return window.Network() != nullptr; }, std::chrono::seconds(5)), "and is shown again");
    Check(!window.Launch(schema::ProjectCommand::Train)
            && window.Status().find("'flight_own_program' not found") != std::string::npos,
        "without its program, the launch names it: " + window.Status());
    Check(!std::filesystem::exists(into / "training.json"), "launching writes no training.json");
}

/** @brief All shipped projects must open non-empty Task, Environment and Curriculum pages.
 * This test only reads manifests and settings; it never trains or runs the models.
 */
/** @brief Every regular file under a folder, by relative path, with its bytes. */
std::map<std::string, std::string> FilesOf(std::filesystem::path const& folder)
{
    std::map<std::string, std::string> files;
    for (auto const& entry : std::filesystem::recursive_directory_iterator(folder))
    {
        if (entry.is_regular_file())
        {
            std::ifstream stream(entry.path(), std::ios::binary);
            std::ostringstream bytes;
            bytes << stream.rdbuf();
            files[std::filesystem::relative(entry.path(), folder).generic_string()] = bytes.str();
        }
    }
    return files;
}

/**
 * @brief Opening a project, looking at every page and closing it writes nothing: no file of
 *        the project changes, none appears, none disappears.
 */
void OpeningChangesNoFile(std::filesystem::path const& into)
{
    using Section = studio::ProjectWindow::Section;
    auto const programs = schema::ReadProgramRegistry(PPOKIT_STUDIO_REGISTRY);
    std::vector<std::filesystem::path> folders = {CopyReach(into)};
#if defined(PPOKIT_REPOSITORY_ROOT)
    // Always exercise copies, including PPO and MAPPO projects when PPOTrial is available.
    std::filesystem::path const root = PPOKIT_REPOSITORY_ROOT;
    for (char const* relative : {"Examples/FlightControl3D/projects/PC7", "Examples/BlueDefense/projects/BluePatrol",
             "Examples/Cloudbreak/projects/Cloudbreak", "Examples/Cloudbreak/projects/CloudbreakPilot"})
    {
        auto const source = root / relative;
        auto const copy = into.parent_path() / "task_navigation" / source.filename();
        std::filesystem::create_directories(copy);
        std::filesystem::copy(source, copy, std::filesystem::copy_options::recursive);
        folders.push_back(copy);
    }
#endif
    for (std::filesystem::path const& folder : folders)
    {
        std::map<std::string, std::string> const before = FilesOf(folder);
        {
            studio::ProjectWindow window(folder, programs);
            for (Section const section : {Section::Overview, Section::Environment, Section::Task, Section::Network,
                     Section::Training, Section::Curriculum, Section::Evaluation, Section::Run, Section::TimeMachine,
                     Section::Console})
            {
                window.Show(section);
                Frame(window);
                Frame(window);
                if (section == Section::Task)
                {
                    for (auto const* name : {"Observations", "Actions", "Rewards"})
                        Check(!TaskTab(window, name).empty(), folder.filename().string() + ": open " + name);
                }
            }
            window.Scenario().SetWholeFileShown(true);
            window.Show(Section::Environment);
            Frame(window);
            Check(!window.Unsaved(), folder.filename().string() + ": looking at every page leaves nothing to save");
        }
        Check(FilesOf(folder) == before,
            folder.filename().string() + ": opening, looking at every page and closing changes no file of the project");
    }
}

#if defined(PPOKIT_REPOSITORY_ROOT)
/** @brief Every page of each project PPOTrial ships opens and shows its parts. */
void ShippedProjectNavigation()
{
    using Section = studio::ProjectWindow::Section;
    std::filesystem::path const root = PPOKIT_REPOSITORY_ROOT;
    auto const programs = schema::ReadProgramRegistry(PPOKIT_STUDIO_REGISTRY);
    for (char const* relative : {"Examples/FlightControl3D/projects/T6", "Examples/FlightControl3D/projects/PC7",
             "Examples/Airspace/projects/RLMission", "Examples/Airspace/projects/RLSNA",
             "Examples/BlueDefense/projects/BluePatrol"})
    {
        studio::ProjectWindow window(root / relative, programs);
        auto const& project = window.Project();
        std::string rendered;
        Check(TaskTab(window, "Actions").find("The agent controls") != std::string::npos
                && TaskTab(window, "Rewards").find("It is rewarded for") != std::string::npos
                && TaskTab(window, "Observations").find("The agent sees") != std::string::npos,
            project.name + ": all Task tabs are reachable");
        window.Show(Section::Environment);
        Frame(window, &rendered);
        // Its Save, and either the settings to edit or the reason why there are none.
        Check(window.Shown() == Section::Environment && rendered.find("[ Revert ] [ Save ]") != std::string::npos
                && (rendered.find("Find a setting") != std::string::npos
                    || (rendered.find("Read only") != std::string::npos
                        && rendered.find("the scenario is read-only") != std::string::npos)),
            project.name + ": the Environment view edits the settings, or says why it cannot: " + rendered);
        window.Scenario().SetWholeFileShown(true);
        Frame(window, &rendered);
        Check(rendered.find("Environment module") != std::string::npos
            && project.SettingsFile() && rendered.find(project.SettingsFile()->filename().string()) != std::string::npos,
            project.name + ": real environment settings source is visible");
        window.Show(Section::Curriculum);
        Frame(window, &rendered);
        if (!project.externalCurriculum.empty())
            // The last stage does not move on: it completes the curriculum.
            Check(window.Shown() == Section::Curriculum && project.RunsCommonCurriculum()
                && std::filesystem::exists(project.root / project.externalCurriculum)
                && rendered.find("[x] Use a curriculum") != std::string::npos && rendered.find("[ 1  ") != std::string::npos
                && (rendered.find("Moves on when") != std::string::npos
                    || rendered.find("The curriculum is completed when") != std::string::npos)
                && rendered.find("Open the file") != std::string::npos,
                project.name + ": common external curriculum source is visible and executable: " + rendered);
        else
            // Without a curriculum the page is not offered: the task is shown in its place.
            Check(window.Shown() == Section::Task && rendered.find("The agent sees") != std::string::npos
                && rendered.find("Settings Curriculum") == std::string::npos
                && rendered.find("Use a curriculum") == std::string::npos,
                project.name + ": a project without a curriculum offers no Curriculum page: " + rendered);
        Check(!window.Unsaved(), project.name + ": inspection does not change settings");
    }
}
#endif

/** @brief Explicit native settings take precedence over obsolete generic files. */
void NativeSettingsSource(std::filesystem::path const& into)
{
    CopyReach(into);
    auto project = schema::LoadProject(into);
    project.learnerSettings = "native.json";
    project.settings = "scenario.json";
    WriteOrderedJson(into / "native.json", {{"formatVersion", 1}, {"sourceMarker", "native-settings-source"}});
    WriteOrderedJson(into / "scenario.json", {{"formatVersion", 1}});
    schema::SaveProject(project);
    auto const previousTraining = ReadOrderedJson(project.Training());
    studio::ProjectWindow window(into, {});
    Check(window.Training() == nullptr, "explicit native learner settings take precedence over training.json");
    window.Show(studio::ProjectWindow::Section::Training);
    std::string rendered;
    Frame(window, &rendered);
    Check(rendered.find("native-settings-source") != std::string::npos, "native settings are actually rendered");
    Check(!window.Unsaved() && ReadOrderedJson(project.Training()) == previousTraining,
        "inspection never rewrites the obsolete generic file");

    WriteOrderedJson(into / "native.json", nlohmann::ordered_json::array());
    studio::ProjectWindow malformed(into, {});
    malformed.Show(studio::ProjectWindow::Section::Training);
    Frame(malformed, &rendered);
    Check(rendered.find("Expected a JSON object") != std::string::npos
            && rendered.find("native.json") != std::string::npos,
        "invalid settings show a source-specific diagnostic instead of an empty page");
}

#if defined(PPOKIT_FLIGHT_ENVIRONMENT)
/** @brief Exercise the actual Flight provider on a scratch project: accepted and rejected draft saves. */
void FlightScenarioEditing(std::filesystem::path const& into)
{
    std::filesystem::create_directories(into);
    std::filesystem::path const source = PPOKIT_FLIGHT_PC7_PROJECT;
    for (char const* file : {"project.json", "task.json", "scenario.json", "curriculum.json"})
        std::filesystem::copy_file(source / file, into / file, std::filesystem::copy_options::overwrite_existing);
    auto const project = schema::LoadProject(into);
    studio::ScenarioView scenario(project, {PPOKIT_FLIGHT_ENVIRONMENT});
    // A setting of the start scale: the share of rolling starts, in [0, 1).
    std::string const share = "/training/startScale/rolloutStartShare";
    Check(scenario.Editable(), "native flight environment exposes a validated editor");
    auto const before = ReadOrderedJson(into / "scenario.json");
    Check(!scenario.SetScalar("/aircraft", "t6texan2"), "scenario editor cannot modify model contract");
    Check(scenario.SetScalar(share, 1.0) && scenario.Dirty(), "a setting of the start scale becomes an unsaved draft");
    Check(!scenario.Save() && scenario.Dirty() && ReadOrderedJson(into / "scenario.json") == before,
        "provider rejects an invalid start scale without modifying scenario.json: " + scenario.Status());
    scenario.Reload();
    Check(scenario.Dirty(), "refresh does not discard a pending draft");
    Check(scenario.SetScalar(share, 0.2) && scenario.Save(),
        "the real provider validates and saves a corrected start scale: " + scenario.Status());
    auto expected = before;
    expected["training"]["startScale"]["rolloutStartShare"] = 0.2;
    Check(!scenario.Dirty() && ReadOrderedJson(into / "scenario.json") == expected,
        "only the edited scalar changes on disk");
    auto const oldSeconds = before["mission"]["maxSeconds"];
    nlohmann::ordered_json seconds = oldSeconds.is_number_float() ? nlohmann::ordered_json(901.0)
        : nlohmann::ordered_json(std::uint64_t{901});
    Check(scenario.SetScalar("/mission/maxSeconds", seconds) && scenario.Save(),
        "a real environment setting can also be edited and saved");
    expected["mission"]["maxSeconds"] = seconds;
    Check(ReadOrderedJson(into / "scenario.json") == expected, "environment save preserves the remaining settings");
    // An external edit must survive a conflicting Studio draft.
    Check(scenario.SetScalar(share, 0.25), "create conflicting draft");
    auto external = expected;
    external["training"]["startScale"]["rolloutStartShare"] = 0.3;
    WriteOrderedJson(into / "scenario.json", external);
    Check(!scenario.Save() && scenario.Dirty() && ReadOrderedJson(into / "scenario.json") == external,
        "save refuses to overwrite externally modified settings");
    scenario.Revert();
    Check(!scenario.Dirty() && scenario.SetScalar(share, 0.3) && !scenario.Dirty(),
        "discard reloads the actual on-disk value");
    scenario.SetEditingAllowed(false);
    Check(!scenario.SetScalar(share, 0.25), "scenario editing is disabled during a run");
}
#endif

#if defined(PPOKIT_BLUE_ENVIRONMENT) && defined(PPOKIT_REPOSITORY_ROOT)
/** @brief A Blue training starts its configured viewer without a manual View click. */
void BlueTrainingOpensViewer(std::filesystem::path const& into)
{
    std::filesystem::create_directories(into);
    auto const source = std::filesystem::path(PPOKIT_REPOSITORY_ROOT) / "Examples/BlueDefense/projects/BluePatrol";
    for (char const* file : {"project.json", "task.json", "network.json", "training.json",
             "scenario.json", "blue_patrol_training.json"})
        std::filesystem::copy_file(source / file, into / file, std::filesystem::copy_options::overwrite_existing);
    auto network = ReadOrderedJson(into / "network.json");
    network["components"] = {PPOKIT_BLUE_VISUALISER};
    WriteOrderedJson(into / "network.json", network);
    auto project = schema::LoadProject(into);
    project.program.executable = "ppokit-run";
    project.program.train = schema::ProjectCommandLine{{}, {"help"}};
    schema::SaveProject(project);

    // A disposable executable with the viewer's name exercises process launch without a window.
    auto const fakeViewer = into / (std::string("ppokit-viewer")
        + RunnerProgram().extension().string());
    std::filesystem::copy_file(RunnerProgram(), fakeViewer, std::filesystem::copy_options::overwrite_existing);
    studio::ProjectWindow window(into, {RunnerProgram(), fakeViewer});
    Check(window.Launch(schema::ProjectCommand::Train), "Blue training starts");
    Check(window.ViewerRunning(),
        "training automatically launches the configured Blue viewer: " + window.Status());
    window.Kill();
    WaitForProgram(window);
}

/** @brief Locate a reward by its schema name so the test follows the actual channel order. */
std::size_t RewardChannelIndex(schema::TaskSchema const& task, std::string const& name)
{
    for (std::size_t index = 0; index < task.rewards.size(); ++index)
        if (task.rewards[index].name == name) return index;
    throw std::runtime_error("Missing Blue reward channel: " + name);
}

/** @brief Validate Blue scenario edits through the real environment on a disposable project. */
void BlueScenarioEditing(std::filesystem::path const& into)
{
    std::filesystem::create_directories(into);
    std::filesystem::path const source = std::filesystem::path(PPOKIT_REPOSITORY_ROOT)
        / "Examples/BlueDefense/projects/BluePatrol";
    for (char const* file : {"project.json", "task.json", "scenario.json", "blue_patrol_training.json"})
        std::filesystem::copy_file(source / file, into / file, std::filesystem::copy_options::overwrite_existing);
    auto original = ReadOrderedJson(into / "scenario.json");
    original["agentProfiles"] = std::filesystem::absolute(source / original["agentProfiles"].get<std::string>())
        .lexically_normal().generic_string();
    WriteOrderedJson(into / "scenario.json", original);
    auto const project = schema::LoadProject(into);
    studio::ScenarioView view(project, {PPOKIT_BLUE_ENVIRONMENT});
    Check(view.Editable(), "Blue environment exposes a validated scenario editor");

    // The Environment page: the editable settings by group, the search, "changed" with Reset, the unsaved count.
    struct EnvironmentPage final
    {
        studio::ScenarioView* view;
        void Draw() { view->DrawEnvironment(); }
    };
    EnvironmentPage page{&view};
    std::string const teamTitle = ppokit::editor::FieldCaption("blueTeam");
    std::string const countLabel = ppokit::editor::FieldCaption("activeCount");
    std::string text;
    Frame(page, &text);
    Check(text.find("[ Revert ] [ Save ]") != std::string::npos && text.find(teamTitle) != std::string::npos
            && text.find(countLabel) != std::string::npos,
        "the Environment page lists the settings the environment lets edit, by group: " + text);
    Check(text.find("unsaved") == std::string::npos && text.find("Reset") == std::string::npos
            && text.find("The whole file") == std::string::npos && text.find("Show the whole file") != std::string::npos,
        "nothing is changed, and the whole file stays behind its link");
    std::uint64_t const count = original["blueDefense"]["blueTeam"]["activeCount"].get<std::uint64_t>();
    Check(view.SetScalar("/blueDefense/blueTeam/activeCount", count + 1) && view.UnsavedScenarioChanges() == 1,
        "one value changed is one unsaved change");
    Frame(page, &text);
    Check(text.find("1 unsaved change") != std::string::npos && text.find("changed") != std::string::npos
            && text.find("Reset") != std::string::npos,
        "the header counts the change and its row offers Reset: " + text);
    view.SetFind("REDTEAM");
    Frame(page, &text);
    Check(text.find(ppokit::editor::FieldCaption("redTeam")) != std::string::npos && text.find(teamTitle) == std::string::npos,
        "the search keeps the settings whose name or place matches, whatever the case");
    view.SetFind("no such setting");
    Frame(page, &text);
    Check(text.find("No editable setting matches this search.") != std::string::npos, "a search without match says so");
    view.SetFind("");
    view.SetWholeFileShown(true);
    Frame(page, &text);
    Check(text.find("The whole file") != std::string::npos && text.find("Environment module") != std::string::npos
            && text.find("scenario.json") != std::string::npos,
        "the whole file is shown on demand, with its path and its module");
    view.SetWholeFileShown(false);
    view.Revert();
    Check(!view.Dirty() && view.UnsavedScenarioChanges() == 0, "Revert drops the change");

    Check(!view.SetScalar("/formatVersion", std::uint64_t{1}), "scenario contract is read-only");
    Check(view.SetScalar("/blueDefense/blueTeam/activeCount", std::uint64_t{0}), "invalid team draft is editable");
    Check(!view.Save() && ReadOrderedJson(into / "scenario.json") == original,
        "invalid team is rejected without modifying the source");
    Check(view.SetScalar("/blueDefense/blueTeam/activeCount", std::uint64_t{1})
            && view.SetScalar("/blueDefense/redTeam/activeCount", std::uint64_t{0}) && view.Save(),
        "a valid 1v0 scenario is saved: " + view.Status());
    Frame(page, &text);
    Check(text.find("Scenario validated by the environment and saved.") != std::string::npos,
        "the page shows what the environment answered to Save");
    auto expected = original;
    expected["blueDefense"]["blueTeam"]["activeCount"] = 1U;
    expected["blueDefense"]["redTeam"]["activeCount"] = 0U;
    Check(ReadOrderedJson(into / "scenario.json") == expected, "save preserves all unrelated fields");
    // The real ABI receives a full vector even when Studio edits just one channel.
    auto const library = ppokit::environment::EnvironmentLibrary::Open(PPOKIT_BLUE_ENVIRONMENT);
    ppokit::environment::Environment environment(library, into, 42U);
    auto const task = schema::LoadTaskSchema(into / "task.json");
    Check(library->Info().rewardChannels == task.rewards.size(), "Blue task and environment channel counts match");
    std::vector<double> weights(library->Info().rewardChannels);
    environment.Weights(weights.data());
    std::vector<double> const masterWeights{
        1., 4., 2., 1., 1.5, 2., 2., 2., 1.5, 1.5, 1., 1., 0.01, 5., 24.};
    bool matchesMaster = weights.size() == masterWeights.size();
    for (std::size_t index = 0; matchesMaster && index < weights.size(); ++index)
        matchesMaster = std::abs(weights[index] - masterWeights[index]) < 1.e-6;
    Check(matchesMaster, "Blue environment exposes master's 15 mapped reward weights in task order");
    auto const ownLoss = RewardChannelIndex(task, "OwnLoss");
    auto const patrol = RewardChannelIndex(task, "PatrolTracking");
    if (ownLoss >= weights.size() || patrol >= weights.size())
        throw std::runtime_error("Blue task reward channel is outside the environment's channel range");
    Check(weights[ownLoss] == 24., "Blue environment starts with master's own-loss weight");
    weights[patrol] = 2.;
    environment.SetWeights(weights.data());
    std::vector<double> applied(weights.size());
    environment.Weights(applied.data());
    Check(applied == weights, "the environment applies a live edit while preserving own loss");
    view.SetEditingAllowed(false);
    Check(!view.SetScalar("/blueDefense/blueTeam/activeCount", std::uint64_t{2}),
        "Blue scenario cannot be edited during a run");
}
#endif

/** @brief Edit the CI gate schedule on a copy, including bounds and conflict handling. */
void ExternalCurriculumEditing(std::filesystem::path const& into)
{
    std::filesystem::create_directories(into);
    auto const source = std::filesystem::path(PPOKIT_FIXTURES) / "curriculum/gates.json";
    std::filesystem::copy_file(source, into / "gates.json", std::filesystem::copy_options::overwrite_existing);
    schema::Project project;
    project.root = into;
    project.externalCurriculum = "gates.json";
    studio::ScenarioView view(project);
    auto const original = ReadOrderedJson(into / "gates.json");
    Check(!view.SetExternalScalar("/gates/0/blue", std::uint64_t{2}), "fixed gate dimensions are read-only");
    Check(!view.SetExternalScalar("/gates/0/thresholdPercent", std::uint64_t{101}), "threshold is bounded");
    Check(!view.SetExternalScalar("/gates/0/maxSeconds", std::uint64_t{0}), "duration must be positive");
    Check(!view.SetExternalScalar("/rehearsalEveryBlocks", std::uint64_t{1}), "rehearsal period is bounded");
    Check(view.SetExternalScalar("/gates/0/thresholdPercent", std::uint64_t{80})
            && view.SetExternalScalar("/gates/0/autoAdvance", false) && view.Dirty(),
        "gate parameters are editable");
    view.Reload();
    Check(view.Dirty() && view.Save(), "refresh retains and save writes a curriculum draft");
    Check(view.Status() == "Curriculum saved.",
        "a save answers the same short line for every format, and promises nothing it cannot know: " + view.Status());
    auto expected = original;
    expected["gates"][0]["thresholdPercent"] = 80U;
    expected["gates"][0]["autoAdvance"] = false;
    Check(ReadOrderedJson(into / "gates.json") == expected, "save preserves the gate sequence");
    Check(view.SetExternalScalar("/gates/0/maxSeconds", std::uint64_t{100}), "prepare conflicting draft");
    expected["gates"][0]["maxSeconds"] = 200U;
    WriteOrderedJson(into / "gates.json", expected);
    Check(!view.Save() && ReadOrderedJson(into / "gates.json") == expected, "external changes are not overwritten");
    Check(view.Status() == "Not saved: the file changed on disk. Press Revert, then change it again.",
        "and the line says what to press: " + view.Status());
    view.SetEditingAllowed(false);
    Check(!view.SetExternalScalar("/gates/0/maxSeconds", std::uint64_t{100}), "editing is disabled during a run");
}

/** @brief The first text field from the top left of the page, found as the mouse finds it: where the cursor becomes a text cursor. */
template<typename View>
ImVec2 FirstTextField(View& view)
{
    ImGuiIO& io = ImGui::GetIO();
    for (float y = 60.F; y < io.DisplaySize.y; y += 6.F)
    {
        for (float x = 200.F; x < io.DisplaySize.x; x += 20.F)
        {
            io.AddMousePosEvent(x, y);
            Frame(view);
            if (ImGui::GetMouseCursor() == ImGuiMouseCursor_TextInput) return ImVec2(x, y);
        }
    }
    return ImVec2(-1.F, -1.F);
}

/** @brief Types `text` in place of what the field at `point` holds, without leaving the field. */
template<typename View>
void Retype(View& view, ImVec2 point, char const* text)
{
    ImGuiIO& io = ImGui::GetIO();
    Click(view, point);
    io.AddKeyEvent(ImGuiMod_Ctrl, true);
    io.AddKeyEvent(ImGuiKey_A, true);
    Frame(view);
    io.AddKeyEvent(ImGuiKey_A, false);
    io.AddKeyEvent(ImGuiMod_Ctrl, false);
    Frame(view);
    for (char const* letter = text; *letter != '\0'; ++letter)
    {
        io.AddInputCharacter(static_cast<unsigned int>(*letter));
        Frame(view);
    }
}

/** @brief Presses `key`, with Ctrl when asked, then releases it; one frame more lets the page answer. */
template<typename View>
void Press(View& view, ImGuiKey key, bool control = false)
{
    ImGuiIO& io = ImGui::GetIO();
    if (control) io.AddKeyEvent(ImGuiMod_Ctrl, true);
    io.AddKeyEvent(key, true);
    Frame(view);
    io.AddKeyEvent(key, false);
    if (control) io.AddKeyEvent(ImGuiMod_Ctrl, false);
    Frame(view);
    Frame(view);
}

/** @brief Types 47 as the width of a block of the network, and leaves the cursor in the field. */
void TypeAWidth(studio::StudioApp& app)
{
    app.Project()->Show(studio::ProjectWindow::Section::Network);
    Frame(app);
    Frame(app);
    studio::GraphEditorView& network = *app.Project()->Network();
    std::string block;
    for (auto const& node : network.Document().At(editor::Network::Actor).nodes)
        if (block.empty() && node.parameters.contains("width")) block = node.name;
    network.OpenSettings(block);
    for (int frame = 0; frame < 6; ++frame) Frame(app);
    // The field of the panel, by its identifier: a click in it would do the same.
    ImGuiID field = 0;
    int const actor = static_cast<int>(editor::Network::Actor);
    for (ImGuiWindow const* window : ImGui::GetCurrentContext()->Windows)
        if (window->Active && std::string(window->Name).find("block-panel") != std::string::npos)
            field = ImHashStr("Width", 0, ImHashStr(block.c_str(), 0, ImHashData(&actor, sizeof actor, window->ID)));
    ImGui::ActivateItemByID(field);
    ImGui::GetCurrentContext()->NavNextActivateFlags = ImGuiActivateFlags_PreferInput;
    Frame(app);
    Frame(app);
    Check(field != 0 && ImGui::GetActiveID() == field, "the cursor is in the width of a block");
    for (char const digit : {'4', '7'})
    {
        ImGui::GetIO().AddInputCharacter(static_cast<unsigned int>(digit));
        Frame(app);
    }
}

/** @brief Closing the window while a value is being typed: the value counts, so the question is asked, and Save writes it. */
void ClosingTakesTheValueBeingTyped(std::filesystem::path const& into)
{
    std::filesystem::path const folder = CopyReach(into);
    studio::StudioApp app(into / "recent.json", {RunnerProgram()});
    app.OpenProject(folder);
    TypeAWidth(app);
    app.RequestQuit();
    Frame(app);
    Frame(app);
    std::string const asked = AppFrame(app);
    Check(!app.QuitConfirmed() && app.Project()->Unsaved() && asked.find("[ Discard ]") != std::string::npos,
        "closing the window with a width being typed asks what to do with it: " + asked);
    if (app.QuitConfirmed()) return;
    AppClick(app, LeaveButton("Save", {"Cancel", "Discard"}));
    Check(app.QuitConfirmed() && ReadOrderedJson(folder / "network.json").dump().find("\"width\":47") != std::string::npos,
        "and Save writes it: " + ReadText(folder / "network.json"));
}

/** @brief Closing a minimised window, from the task bar: it comes back for what the user must see, and no value being typed is lost. */
void ClosingAMinimisedWindow(std::filesystem::path const& into)
{
    std::filesystem::path const folder = CopyReach(into);
    studio::StudioApp app(into / "recent.json", {RunnerProgram()});
    app.OpenProject(folder);
    TypeAWidth(app);
    for (char const* const close : {"first", "second"})
    {
        // No frame since the value was typed: its page has not taken it.
        bool const quits = app.RequestQuit();
        Check(!quits && app.QuitWaitsForWindow(), std::string("the window comes back for a value being typed, at the ") + close + " close");
        if (quits) return;
        app.Follow();
    }
    Frame(app);
    Frame(app);
    std::string asked = AppFrame(app);
    Check(app.Project()->Unsaved() && asked.find("[ Discard ]") != std::string::npos, "then asks what to do with it: " + asked);
    AppClick(app, LeaveButton("Cancel", {}));
    Check(!app.QuitWaitsForWindow(), "after Cancel, no close waits any more");

    Check(!app.RequestQuit() && app.QuitWaitsForWindow(), "the window comes back for the question about a change made before");
    AppFrame(app);
    AppFrame(app);
    AppClick(app, LeaveButton("Discard", {"Cancel"}));
    Check(app.QuitConfirmed(), "which is answered as usual");

    studio::StudioApp unchanged(into / "recent.json", {RunnerProgram()});
    unchanged.OpenProject(folder);
    Frame(unchanged);
    Check(unchanged.RequestQuit() && !unchanged.QuitWaitsForWindow(), "with nothing to ask, it closes at once and does not come back");
}

/** @brief Ctrl+S on the Curriculum page saves as its Save button does, also while a field has the cursor. */
void ControlSSavesTheCurriculum(std::filesystem::path const& folder)
{
    CopyReach(folder);
    std::filesystem::path const file = folder / "curriculum.json";
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(studio::ProjectWindow::Section::Curriculum);
    Frame(window);
    Frame(window);
    Check(window.Scenario().SetExternalScalar("/stages/0/promotion/window", std::uint64_t{40}) && window.Unsaved(), "a value is changed");
    Press(window, ImGuiKey_S, true);
    Check(!window.Unsaved() && ReadOrderedJson(file)["stages"][0]["promotion"]["window"] == 40U,
        "Ctrl+S writes it: " + window.Scenario().Status());

    ImVec2 const threshold = FirstTextField(window);
    Check(threshold.x > 0.F, "the share of episodes to succeed is a field of the page");
    Retype(window, threshold, "95");
    Check(window.Unsaved(), "it is being typed");
    Press(window, ImGuiKey_S, true);
    Check(!window.Unsaved() && std::fabs(ReadOrderedJson(file)["stages"][0]["promotion"]["threshold"].get<double>() - 0.95) < 1e-12,
        "Ctrl+S in the field takes what is typed and writes it: " + ReadOrderedJson(file)["stages"][0]["promotion"].dump());

    window.Scenario().SetEditingAllowed(false);
    auto const written = ReadText(file);
    Press(window, ImGuiKey_S, true);
    Check(ReadText(file) == written, "nothing is written while a program runs");
}

/** @brief The text of the frame, menus and questions included. */
std::string Shown(studio::ProjectWindow& window)
{
    std::string text;
    Frame(window, &text);
    return text;
}

/** @brief Escape closes the menus, the lists and the questions, and changes nothing; Enter answers a question with its main button. */
void EscapeCancelsAndEnterAnswers(std::filesystem::path const& into)
{
    using Section = studio::ProjectWindow::Section;
    auto const has = [](std::string const& text, char const* part) { return text.find(part) != std::string::npos; };
    auto const menuOpen = [] { return ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel); };
    std::filesystem::path const folder = CopyReach(into);
    {
        studio::ProjectWindow window(folder, {RunnerProgram()});
        window.Show(Section::Curriculum);
        Frame(window);
        Frame(window);
        studio::ScenarioView& view = window.Scenario();
        std::size_t const stages = view.CurriculumStageCount();
        ImVec2 const more = FindItem(window, "More actions");
        Click(window, more);
        Check(has(Shown(window), "Rename"), "the menu of the stage is open");
        Press(window, ImGuiKey_Escape);
        Check(!has(Shown(window), "Rename"), "Escape closes the menu of a stage");

        // Its entries, one under the other, from the top of the menu.
        auto const choose = [&](char const* entry) {
            Click(window, more);
            for (ImGuiWindow const* popup : ImGui::GetCurrentContext()->Windows)
            {
                if (!popup->Active || (popup->Flags & ImGuiWindowFlags_Popup) == 0) continue;
                ImGuiID const wanted = ImHashStr(entry, 0, popup->ID);
                for (float y = popup->Pos.y + 2.F; y < popup->Pos.y + popup->Size.y; y += 4.F)
                {
                    ImVec2 const point(popup->Pos.x + popup->Size.x * 0.5F, y);
                    ImGui::GetIO().AddMousePosEvent(point.x, point.y);
                    Frame(window);
                    if (ImGui::GetCurrentContext()->HoveredId != wanted) continue;
                    Click(window, point);
                    return;
                }
            }
            Check(false, std::string("the menu has the entry ") + entry);
        };
        choose("Rename");
        Check(has(Shown(window), "Apply name"), "Rename asks for the name");
        for (char const letter : {'x', 'y'})
        {
            ImGui::GetIO().AddInputCharacter(static_cast<unsigned int>(letter));
            Frame(window);
        }
        Press(window, ImGuiKey_Escape);
        Check(!has(Shown(window), "Apply name") && !window.Unsaved(), "one Escape gives the new name up, even from its field");

        choose("Remove");
        Check(has(Shown(window), "and its rehearsal weights?"), "Remove asks first");
        Press(window, ImGuiKey_Escape);
        Check(!has(Shown(window), "and its rehearsal weights?") && view.CurriculumStageCount() == stages, "Escape keeps the stage");
        choose("Remove");
        Press(window, ImGuiKey_Enter);
        Check(!has(Shown(window), "and its rehearsal weights?") && view.CurriculumStageCount() + 1 == stages, "Enter removes it");
        view.Reload();
    }
    {
        // On the Network page Escape takes one thing at a time: the menu or the list, then the panel.
        studio::ProjectWindow window(folder, {RunnerProgram()});
        window.Show(Section::Network);
        for (int frame = 0; frame < 6; ++frame) Frame(window);
        studio::GraphEditorView& network = *window.Network();
        std::string block;
        for (auto const& node : network.Document().At(editor::Network::Actor).nodes)
            if (block.empty() && node.parameters.contains("activation")) block = node.name;
        network.OpenSettings(block);
        for (int frame = 0; frame < 6; ++frame) Frame(window);
        ImVec2 const title = network.NodeCenter(block);
        ImGuiIO& io = ImGui::GetIO();
        io.AddMousePosEvent(title.x, title.y);
        Frame(window);
        io.AddMouseButtonEvent(ImGuiMouseButton_Right, true);
        Frame(window);
        io.AddMouseButtonEvent(ImGuiMouseButton_Right, false);
        Frame(window);
        Check(menuOpen(), "a right click on a block opens its menu");
        Press(window, ImGuiKey_Escape);
        Check(!menuOpen() && network.SettingsNode() == block, "Escape closes the menu of the block, not the settings behind it");
        ImVec2 const list = FindItem(window, "Activation");
        Check(list.x > 0.F, "the settings have a list");
        Click(window, list);
        Check(menuOpen(), "the list is open");
        Press(window, ImGuiKey_Escape);
        Check(!menuOpen() && network.SettingsNode() == block && !network.Dirty(), "Escape closes the list and chooses nothing");
        ImVec2 const launch = FindItem(window, "Launch settings...");
        Check(launch.x > 0.F, "the launch settings are a button of the top bar");
        Click(window, launch);
        Check(menuOpen(), "the launch settings are open");
        Press(window, ImGuiKey_Escape);
        Check(!menuOpen() && network.SettingsNode() == block, "Escape closes the launch settings, not the settings of the block");
        Press(window, ImGuiKey_Escape);
        Check(network.SettingsNode().empty(), "the next Escape closes the settings");
    }
    // The question asked before leaving.
    studio::StudioApp app(into / "recent.json", {RunnerProgram()});
    app.OpenProject(folder);
    Frame(app);
    Frame(app);
    std::string const saved = ReadText(folder / "network.json");
    app.Project()->Network()->DropBlock("MLP", ImVec2(300.F, 420.F));
    Check(!app.RequestQuit(), "a change to save is asked about");
    Frame(app);
    Check(has(AppFrame(app), "[ Discard ]"), "the question is shown");
    Press(app, ImGuiKey_Escape);
    Check(!has(AppFrame(app), "[ Discard ]") && !app.QuitConfirmed() && app.Project()->Unsaved() && ReadText(folder / "network.json") == saved,
        "Escape stays in the project, as Cancel does");
    Check(!app.RequestQuit(), "asked again");
    Frame(app);
    Frame(app);
    Press(app, ImGuiKey_Enter);
    Check(app.QuitConfirmed() && ReadText(folder / "network.json").find("mlp_") != std::string::npos, "Enter saves and leaves, as Save does");
}

/** @brief On a small screen the choices of the launch panel scroll: Done stays in view, and the panel opens at its place. */
void LaunchPanelKeepsItsButton(std::filesystem::path const& folder)
{
    LaunchSettingsHost host;
    host.project.root = folder;
    host.left = 480.F;
    host.settings.SetAdvancedShown(true);
    ImGuiIO& io = ImGui::GetIO();
    ImVec2 const previousSize = std::exchange(io.DisplaySize, ImVec2(640.F, 300.F));
    Frame(host);
    io.AddMousePosEvent(host.buttonCenter.x, host.buttonCenter.y);
    Frame(host);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    Frame(host);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    // The first frame in which it is seen.
    ImGuiWindow const* popup = nullptr;
    for (int frame = 0; frame < 5 && popup == nullptr; ++frame)
    {
        Frame(host);
        popup = LaunchSettingsHost::Popup();
    }
    Check(popup != nullptr, "the launch settings open");
    if (popup == nullptr) return;
    ImRect const first = popup->Rect();
    for (int frame = 0; frame < 3; ++frame) Frame(host);
    ImRect const settled = popup->Rect();
    Check(first.Min.x == settled.Min.x && first.Min.y == settled.Min.y && first.Max.x == settled.Max.x && first.Max.y == settled.Max.y,
        "the panel is shown at its place at once: " + std::to_string(first.GetWidth()) + " x " + std::to_string(first.GetHeight())
            + " then " + std::to_string(settled.GetWidth()) + " x " + std::to_string(settled.GetHeight()));
    ImVec2 const done = FindItem(host, "Done");
    Check(done.x > 0.F, "Done is in view although the choices do not fit");
    // The last choices are a turn of the wheel away.
    io.AddMousePosEvent(settled.GetCenter().x, settled.GetCenter().y);
    Frame(host);
    io.AddMouseWheelEvent(0.F, -50.F);
    for (int frame = 0; frame < 3; ++frame) Frame(host);
    Check(FindItem(host, "Done").y == done.y, "Done does not scroll with them");
    Check(FindItem(host, "##start").x < 0.F, "the first choice went up");
    Click(host, done);
    Frame(host);
    Check(ImGui::GetCurrentContext()->OpenPopupStack.empty(), "Done closes the panel");
    io.DisplaySize = previousSize;
}

/** @brief How long a stop may take is typed, as the other numbers of the launch panel: a slider wrote it under its grab. */
void StopTimeoutIsTyped(std::filesystem::path const& folder)
{
    LaunchSettingsHost host;
    host.project.root = folder;
    host.settings.SetAdvancedShown(true);
    Frame(host);
    Click(host, host.buttonCenter);
    Frame(host);
    ImVec2 const field = FirstTextField(host);
    Check(field.x > 0.F, "the seconds have a field");
    std::pair<char const*, int> const typed[] = {{"45", 45}, {"0", 1}, {"900", 300}};
    for (auto const& [text, seconds] : typed)
    {
        Retype(host, field, text);
        Press(host, ImGuiKey_Enter);
        Check(host.settings.stopTimeoutSeconds == seconds,
            std::string(text) + " s gives " + std::to_string(host.settings.stopTimeoutSeconds));
    }
    Click(host, FindItem(host, "Done"));
    Frame(host);
}

/** @brief Escape in a field of the launch settings gives its text back; one more closes the panel, as everywhere. */
void EscapeLeavesTheFieldFirst(std::filesystem::path const& folder)
{
    LaunchSettingsHost host;
    host.project.root = folder;
    host.settings.keepHistory = true;
    int const every = host.settings.historyEvery;
    Frame(host);
    Click(host, host.buttonCenter);
    Frame(host);
    ImVec2 const field = FirstTextField(host);
    Check(field.x > 0.F, "the launch settings have a field");
    Retype(host, field, "25");
    Check(host.settings.historyEvery == 25, "a number is typed");
    Press(host, ImGuiKey_Escape);
    Check(LaunchSettingsHost::Popup() != nullptr && host.settings.historyEvery == every,
        "Escape gives the number back and keeps the panel: " + std::to_string(host.settings.historyEvery));
    Press(host, ImGuiKey_Escape);
    Check(ImGui::GetCurrentContext()->OpenPopupStack.empty(), "one more Escape closes the panel");
}

/** @brief The first change of a value and its Save move nothing on the Curriculum page: the field under the cursor stays there. */
void TypingMovesNothing(std::filesystem::path const& folder)
{
    CopyReach(folder);
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(studio::ProjectWindow::Section::Curriculum);
    Frame(window);
    Frame(window);
    ImVec2 const before = FirstTextField(window);
    Check(before.x > 0.F, "the page has a field to type in");
    Check(window.Scenario().SetExternalScalar("/stages/0/promotion/window", std::uint64_t{40}) && window.Unsaved(), "a value is changed");
    Frame(window);
    ImVec2 const after = FirstTextField(window);
    Check(std::fabs(after.y - before.y) < 1.F && std::fabs(after.x - before.x) < 1.F,
        "the fields stay where they were: " + std::to_string(before.y) + " then " + std::to_string(after.y));
    Click(window, studio::ViewActionCenter(1));
    std::string text;
    Frame(window, &text);
    Check(!window.Unsaved() && text.find("Curriculum saved.") < text.find("[ Revert ]"),
        "what Save answers stands in the header, where \"Unsaved changes\" was: " + text);
    ImVec2 const saved = FirstTextField(window);
    Check(std::fabs(saved.y - before.y) < 1.F && std::fabs(saved.x - before.x) < 1.F,
        "nor does Save move them: " + std::to_string(before.y) + " then " + std::to_string(saved.y));
}

/** @brief A curriculum that is not saved is called a curriculum: in the question asked before leaving, and by its own page alone. */
void NamesTheUnsavedCurriculum(std::filesystem::path const& folder)
{
    CopyReach(folder);
    auto project = schema::LoadProject(folder);
    project.settings = "scenario.json";
    WriteOrderedJson(folder / "scenario.json", {{"speed", 1}});
    schema::SaveProject(project);
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(studio::ProjectWindow::Section::Overview);
    Check(window.Scenario().SetExternalScalar("/stages/0/promotion/window", std::uint64_t{40}) && window.Unsaved(), "the curriculum is changed");
    std::vector<std::string> const lines = window.UnsavedQuestion().lines;
    Check(lines == std::vector<std::string>{"The curriculum has unsaved changes."},
        "the question names the curriculum: " + (lines.empty() ? std::string("nothing") : lines.front()));
    Frame(window);
    // The tooltip of the menu entry speaks of its pages one by one; it waits a little.
    ImVec2 const entry = window.NavigationEntryCenter(studio::ProjectWindow::Section::Curriculum);
    ImGui::GetIO().AddMousePosEvent(entry.x, entry.y);
    std::string menu;
    for (int frame = 0; frame < 60 && Occurrences(menu, "Unsaved changes.") == 0; ++frame) Frame(window, &menu);
    ImGui::GetIO().AddMousePosEvent(-1.F, -1.F);
    Check(Occurrences(menu, "Unsaved changes.") == 1, "one page of the menu entry has unsaved changes, not two: " + menu);
}

/** @brief "Check environment" plays the library of the project: before it is built the button says so and starts nothing. */
void NoCheckBeforeTheBuild(std::filesystem::path const& folder)
{
    CopyReach(folder);
    auto project = schema::LoadProject(folder);
    project.environmentLibrary = "never_built_environment";
    schema::SaveProject(project);
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(studio::ProjectWindow::Section::Task);
    Frame(window);
    Frame(window);
    ImVec2 const check = studio::ViewActionCenter(0);
    ImGui::GetIO().AddMousePosEvent(check.x, check.y);
    std::string text;
    bool told = false;
    for (int frame = 0; frame < 60 && !told; ++frame)
    {
        Frame(window, &text);
        told = text.find(studio::ProjectWindow::NotBuiltTooltip) != std::string::npos;
    }
    Check(told && text.find("Check environment") != std::string::npos, "hovering Check environment says that the project is not built: " + text);
    Click(window, check);
    Frame(window, &text);
    Check(text.find("Checking environment") == std::string::npos && text.find("[ Stop ]") == std::string::npos, "and a click starts nothing: " + text);
}

int Run()
{
    ImGui::CreateContext();
    ImPlot::CreateContext();
    ImNodes::CreateContext();
    studio::ApplyStudioTheme();
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(1500.F, 920.F);
    io.DeltaTime = 1.F / 60.F;
    io.IniFilename = nullptr;
    // The tests have their own clipboard: Copy must not replace what the person who runs them had copied.
    static std::string clipboard;
    ImGuiPlatformIO& platform = ImGui::GetPlatformIO();
    platform.Platform_SetClipboardTextFn = [](ImGuiContext*, char const* copied) { clipboard = copied; };
    platform.Platform_GetClipboardTextFn = [](ImGuiContext*) -> char const* { return clipboard.c_str(); };
    unsigned char* pixels = nullptr;
    int width = 0;
    int height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);

    std::filesystem::path const root = std::filesystem::temp_directory_path() / "ppokit_project_window_tests";
    std::error_code removed;
    std::filesystem::remove_all(root, removed);
    // Never the computers of the person who runs the tests.
    UseComputersFolder(root / "computers");
    std::filesystem::path const folder = CopyReach(root / "reach");
    std::vector<std::filesystem::path> const programs{RunnerProgram()};
    {
        studio::ProjectWindow window(folder, programs);
        Sections(window);
        TopBarAndMenu(window);
        OverviewOfANewProject(window);
        CurriculumFromTheMenu(window);
        Launches(window);
    }
    LaunchChoices();
    LaunchSettingsPanel(folder);
    DefaultPolicyIsReadWhole(folder);
    CommandsForSeveralComputers(root / "several_computers", root / "computers");
    SupervisedProject(root / "supervised");
    WatchedEnvironment(root / "watched_environment");
    StopTraining(folder, programs);
    MinimisedWindow(root / "minimised", programs);
    GoalOfTheTraining(root / "goal", programs);
    NothingToPlayBeforeTraining(root / "never_trained", programs);
    AnotherAlgorithm(root / "another_algorithm");
    PlayWithoutTheLibrariesOfTrain(root / "own_player");
    TaskChangedWhileUnsaved(root / "task_changed");
    FailuresInPlainWords(root / "failures", programs);
    RepairedFileIsReadAgain(root / "read_again");
    FilesChangedInAnotherEditor(root / "other_editor");
#if defined(PPOKIT_GRAPH_NETWORK)
    NetworkStillToDraw(root);
#endif
    FilesWrittenWhileOpen(root / "written_while_open");
    EnvironmentCheckOnTask();
    RewardWeightsOnTheTaskPage(root / "weights", programs);
    MissingProgram(folder);
    InstalledBesideItsBuild(root / "two_copies", folder);
    UnbuiltProject(root / "unbuilt");
    ProgramSettingsProject(root / "own_program");
#if defined(PPOKIT_REPOSITORY_ROOT)
    ShippedProjectNavigation();
#endif
    OpeningChangesNoFile(root / "untouched");
    NativeSettingsSource(root / "native_settings");
    ExternalCurriculumEditing(root / "external_curriculum_editor");
    CommonCurriculumPage(root / "common_curriculum_page");
    CommonCurriculumEditing(root / "common_curriculum_editing");
    StageOnProgress(root / "stage_on_progress");
    TerminalRunOfAnyProgram(root / "terminal_run_of_any_program");
    TrainAfterCurriculumChange(root / "train_after_curriculum_change");
    CurriculumSwitchedOffAndOn(root / "curriculum_off_and_on");
    CurriculumChosenByTheCommand(root / "curriculum_of_the_command");
    BrokenCurriculumFile(root / "broken_curriculum");
    CurriculumWrittenLater(root / "curriculum_written_later");
    TeamWithoutItsCritic(root / "team_without_its_critic");
    BuildCurriculumInStudio(root / "build_curriculum");
    NoCurriculumUnderTheRunner(root / "no_curriculum");
    AddCurriculumFromTask(root / "add_curriculum");
    ActionKindEditing(root / "action_kind");
    TimeMachineFromTraining(root / "time_machine", programs);
#if defined(PPOKIT_TEST_VIEW) && !defined(_WIN32)
    ReplayViewerRelaunch(root / "replay_viewer");
#endif
#if defined(PPOKIT_PONG_PROJECT) && !defined(_WIN32)
    ClosingTheGameEndsPlay(root / "game_closed");
    WatchRecordsTheReplay(root / "watch_records");
#endif
    FindGoodSettings(root / "tune", programs);
    SectionIssues(root / "section_issues");
    OverviewFigures();
    OverviewAfterTraining(root / "overview");
    NetworkIssueFollowsTheEdits(root / "network_issue");
    BrokenNetworkIsNeverSavedByALaunch(root / "broken_network");
    LeavingAsksAboutTheNetwork(root / "leaving");
    ClosingTakesTheValueBeingTyped(root / "closing_while_typing");
    ClosingAMinimisedWindow(root / "closing_minimised");
    ControlSSavesTheCurriculum(root / "control_s");
    EscapeCancelsAndEnterAnswers(root / "escape_and_enter");
    TypingMovesNothing(root / "typing_moves_nothing");
    LaunchPanelKeepsItsButton(folder);
    StopTimeoutIsTyped(folder);
    EscapeLeavesTheFieldFirst(folder);
    NamesTheUnsavedCurriculum(root / "unsaved_curriculum");
    NoCheckBeforeTheBuild(root / "check_before_build");
#if defined(PPOKIT_FLIGHT_ENVIRONMENT)
    FlightScenarioEditing(root / "flight_editor");
#endif
#if defined(PPOKIT_BLUE_ENVIRONMENT) && defined(PPOKIT_REPOSITORY_ROOT)
    BlueScenarioEditing(root / "blue_editor");
    BlueTrainingOpensViewer(root / "blue_viewer");
#endif
    StartScreen(root, programs);

    std::filesystem::remove_all(root, removed);
    ImNodes::DestroyContext();
    ImPlot::DestroyContext();
    ImGui::DestroyContext();
    return failures;
}

} // namespace

int main()
{
    try
    {
        if (Run() != 0)
        {
            std::cerr << failures << " project window check(s) failed\n";
            return 1;
        }
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    std::cout << "studio project window checks passed\n";
    return 0;
}
