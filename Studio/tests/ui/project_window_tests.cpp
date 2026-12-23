/**
 * @file studio/tests/project_window_tests.cpp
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
#include "view_layout.hpp"

#include "ppokit/editor/tune_document.hpp"
#include "ppokit/runtime/run_log.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/tools/project_build.hpp"

#include <imgui.h>
#include <imgui_internal.h>
#include <imnodes.h>
#include <implot.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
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

    void Draw()
    {
        ImVec2 const topLeft = ImGui::GetCursorScreenPos();
        buttonCenter = ImVec2(topLeft.x + ImGui::CalcTextSize("Launch settings...").x * 0.5F
                + ImGui::GetStyle().FramePadding.x,
            topLeft.y + ImGui::GetFrameHeight() * 0.5F);
        settings.Draw(project, {}, runnerOptions);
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
    ImGuiWindow const* popup = nullptr;
    for (ImGuiWindow const* window : ImGui::GetCurrentContext()->Windows)
    {
        if (window->Active && !window->Hidden && (window->Flags & ImGuiWindowFlags_Popup) != 0)
            popup = window;
    }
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
    io.DisplaySize = previousSize;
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
                && message.find("Fix the file, then open the project again.") != std::string::npos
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

/**
 * @brief Middle of the Copy button of the build lines, found as the mouse finds it: the point
 *        under which that button is the hovered item. Negative when no point has it.
 */
template<typename View>
ImVec2 CopyBuildButton(View& view)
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
                // The button stands in the window that draws the Overview, under no other identifier.
                if (context.HoveredId != 0 && context.HoveredId == ImHashStr("###copy-build", 0, window->ID))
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
 *        built yet" with the three lines ppokit-new prints and one Copy button, which puts
 *        them in the clipboard; Train, Evaluate and Play say "Not built yet." when hovered. A
 *        project of an older ppokit-new, or without CMakeLists.txt, gets its sentence instead.
 *        Once the library is there, the same window trains it.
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

    // The lines are those ppokit-new prints and ppokit-run gives, for the full path of the folder.
    std::filesystem::path const full = std::filesystem::absolute(folder);
    tools::ProjectBuild const expected = tools::HowToBuild(full, tools::InstalledPrefixOf(RunnerProgram()));
    std::optional<tools::ProjectBuild> const shown = window.Overview().notBuilt;
    Check(shown && shown->hint.empty() && shown->lines == expected.lines && shown->lines.size() == 3
            && shown->lines[0] == "cd \"" + full.string() + "\""
            && shown->lines[1].rfind("cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=\"", 0) == 0
            && shown->lines[2] == "cmake --build build --config Release",
        "the Overview of an unbuilt project has the three lines to copy" + (shown ? ": " + shown->Text() : std::string()));
    if (!shown || shown->lines.size() != 3)
    {
        return;
    }
    window.Show(Section::Overview);
    Frame(window);
    std::string text;
    Frame(window, &text);
    std::string const view = ViewText(text);
    Check(InOrder(view, {"Not built yet", "In a terminal:", shown->lines[0], shown->lines[1], shown->lines[2], "Copy"}),
        "the Overview says Not built yet, then the lines, each on its own, then Copy: [" + view + "]");
    Check(view.find("Build the project first") == std::string::npos && view.find("(not built yet") == std::string::npos
            && view.find("Not trained yet") == std::string::npos && view.find("Press Train to start.") == std::string::npos,
        "and neither a sentence that holds the commands nor a step that cannot be done yet: [" + view + "]");

    // One Copy button: the three lines go to the clipboard, each ended, ready to paste in a terminal.
    ImGui::SetClipboardText("something copied before");
    ImVec2 const copy = CopyBuildButton(window);
    Check(copy.x >= 0.F, "the Overview of an unbuilt project has a Copy button");
    Click(window, copy);
    char const* const clipboard = ImGui::GetClipboardText();
    Check(clipboard != nullptr && std::string(clipboard) == shown->lines[0] + "\n" + shown->lines[1] + "\n" + shown->lines[2] + "\n",
        std::string("Copy puts the three lines in the clipboard: [") + (clipboard ? clipboard : "") + "]");
    Frame(window, &text);
    Check(ViewText(text).find("Copied") != std::string::npos, "the button says that it copied: [" + ViewText(text) + "]");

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

    // A CMakeLists.txt of an older ppokit-new declares no project: built from the folder above, in one sentence.
    std::ofstream(folder / "CMakeLists.txt") << "add_library(never_built_environment SHARED environment.cpp)\n";
    std::string const above = "Build it from the folder above, with a CMakeLists.txt that has add_subdirectory("
        + folder.filename().string() + "): see \"Build it once\" in its README.md.";
    std::optional<tools::ProjectBuild> const older = window.Overview().notBuilt;
    Check(older && older->lines.empty() && older->hint == above,
        "a project of an older ppokit-new keeps the folder above" + (older ? ": " + older->hint : std::string()));
    // The page reads the project again every second: nobody has to reopen it.
    auto const readAgain = [&window, &text] {
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
        Frame(window);
        Frame(window, &text);
    };
    readAgain();
    Check(InOrder(ViewText(text), {"Not built yet", "Build it from the folder above"})
            && ViewText(text).find("cmake -S") == std::string::npos && ViewText(text).find("In a terminal:") == std::string::npos
            && CopyBuildButton(window).x < 0.F,
        "its Overview gives that sentence, without lines that would not build it: [" + ViewText(text) + "]");

    // Without CMakeLists.txt the libraries are made another way.
    std::filesystem::remove(folder / "CMakeLists.txt");
    std::optional<tools::ProjectBuild> const foreign = window.Overview().notBuilt;
    Check(foreign && foreign->lines.empty() && foreign->hint == "Put its libraries beside project.json.",
        "a project without CMakeLists.txt is told where its libraries go");

    // The build puts the library beside project.json: the window that was open sees it, and trains.
    std::vector<std::filesystem::path> const places = schema::LocalLibraryFiles(project, project.environmentLibrary);
    Check(!built.empty() && !places.empty(), "the test has a library to put in the folder");
    if (built.empty() || places.empty())
    {
        return;
    }
    Check(!window.Network()->ValidationText().empty(), "until then the Network page misses the library the network names");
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
    /** @brief Middle of the "Open progress" link: it ends the first line of the reading column. */
    ImVec2 link{};
    float columnHeight = 0.F;

    void Draw()
    {
        ImVec2 const start = ImGui::GetCursorScreenPos();
        float const column = std::min(ImGui::GetContentRegionAvail().x,
            studio::ViewColumnWidth * ImGui::GetFontSize() / studio::StudioFontSize);
        link = ImVec2(start.x + column - ImGui::CalcTextSize("Open progress").x * 0.5F, start.y + ImGui::GetTextLineHeight() * 0.5F);
        openRun = studio::DrawOverview(model, state).run || openRun;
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
    Check(studio::LatestFigure(checkpoint, editor::TrainStart::Fresh).note.find("starts over") != std::string::npos,
        "a start from scratch chosen in the launch settings is said");
    Check(studio::LatestFigure(std::nullopt, editor::TrainStart::Default).value == "\xE2\x80\x94", "without checkpoint the figure is a dash");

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
    Check(line && line->stage == "stage 3 / 6 \xC2\xB7 downwind" && line->progress && std::fabs(*line->progress - 0.78F) < 1e-4F
            && line->figures == "78 % / 92 %",
        "the curriculum line gives the stage, the progress and the threshold");
    status["window"]["episodes"] = 0U;
    std::optional<studio::OverviewCurriculum> const empty = studio::CurriculumLine(status);
    Check(empty && !empty->progress && empty->figures.empty(), "before any counted episode the line only names the stage");
    status["completed"] = true;
    std::optional<studio::OverviewCurriculum> const completed = studio::CurriculumLine(status);
    Check(completed && completed->stage == "stage 3 / 6 \xC2\xB7 downwind \xC2\xB7 completed" && !completed->progress,
        "a curriculum that passed its last stage says so");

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
    for (char const* part : {"Last training", "today 06:10", "2 h 04 min", "Open progress", "Mean episode reward", "BEST", "0.875",
             "LATEST", "4210", "Train resumes here", "Last evaluation", "failed", "Curriculum", "stage 3 / 6", "78 % / 92 %"})
    {
        Check(text.find(part) != std::string::npos, std::string("the Overview shows: ") + part);
    }
    Check(text.find("gamma") == std::string::npos && text.find("Actor") == std::string::npos,
        "the Overview shows neither PPO parameters nor the former diagram");
    Click(host, host.link);
    Check(host.openRun, "a click on Open progress is reported");
    host.model.curriculum.reset();
    Frame(host, &text);
    Check(text.find("Curriculum") == std::string::npos && text.find("stage") == std::string::npos && text.find("BEST") != std::string::npos,
        "a project without curriculum has no curriculum line");
    host.model.journal = false;
    Frame(host, &text);
    Check(text.find("Trained") != std::string::npos && text.find("curves not on this computer") != std::string::npos
            && text.find("BEST") != std::string::npos && text.find("4210") != std::string::npos
            && text.find("Open progress") == std::string::npos && text.find("Mean episode reward") == std::string::npos
            && text.find("Last evaluation") == std::string::npos,
        "trained elsewhere: its models, neither curve nor evaluation of a journal that is not here: [" + text + "]");
    host.model.trained = false;
    Frame(host, &text);
    Check(text.find("Not trained yet") != std::string::npos && text.find("Press Train to start.") != std::string::npos
            && text.find("BEST") == std::string::npos && text.find("Open progress") == std::string::npos,
        "never trained: the next step, and no figure: [" + text + "]");
    // Not built: said before anything about training, with the lines to copy, each on its own, and one Copy.
    tools::ProjectBuild build;
    build.lines = {"cd \"/home/me/my games(old)/team\"",
        "cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=\"/opt/ppostudio\"",
        "cmake --build build --config Release"};
    host.model.notBuilt = build;
    Frame(host, &text);
    Check(InOrder(text, {"Not built yet", "In a terminal:", build.lines[0] + "\n", build.lines[1] + "\n", build.lines[2] + "\n", "Copy"})
            && text.find("Not trained yet") == std::string::npos && text.find("Press Train to start.") == std::string::npos
            && text.find("Build the project first") == std::string::npos,
        "never trained and not built: Not built yet and the lines to copy instead: [" + text + "]");
    ImGui::SetClipboardText("");
    ImVec2 const copy = CopyBuildButton(host);
    Check(copy.x >= 0.F, "the lines have a Copy button");
    Click(host, copy);
    Check(std::string(ImGui::GetClipboardText()) == build.Text() && build.Text() == build.lines[0] + "\n" + build.lines[1] + "\n"
            + build.lines[2] + "\n",
        std::string("Copy puts the lines in the clipboard as a terminal takes them: [") + ImGui::GetClipboardText() + "]");
    Frame(host, &text);
    Check(text.find("Copied") != std::string::npos, "the button answers Copied: [" + text + "]");
    // A window too narrow for a line keeps it whole: it scrolls, it is never cut in two.
    {
        ImGuiIO& io = ImGui::GetIO();
        ImVec2 const wide = io.DisplaySize;
        io.DisplaySize = ImVec2(360.F, 720.F);
        Frame(host);
        Frame(host, &text);
        Check(text.find(build.lines[1] + "\n") != std::string::npos, "a narrow window does not wrap a command: [" + text + "]");
        io.DisplaySize = wide;
        Frame(host);
    }
    // Trained elsewhere and not built here: its figures stay, and Not built yet with the same lines.
    host.model.trained = true;
    Frame(host, &text);
    Check(InOrder(text, {"Trained", "Not built yet", "In a terminal:", build.lines[0]}) && text.find("BEST") != std::string::npos,
        "a trained project that is not built says so under its title: [" + text + "]");
    host.model.trained = false;
    // A project with no such lines: its sentence, and no button that would copy nothing.
    build.lines.clear();
    build.hint = "Build it from the folder above, with a CMakeLists.txt that has add_subdirectory(team): see \"Build it once\" "
                 "in its README.md.";
    host.model.notBuilt = build;
    host.state = {};
    Frame(host, &text);
    Check(InOrder(text, {"Not built yet", "Build it from the folder above"}) && text.find("In a terminal:") == std::string::npos
            && CopyBuildButton(host).x < 0.F,
        "a project built from the folder above gets its sentence and no Copy: [" + text + "]");
    host.model.notBuilt.reset();

    // No BEST: the figure says how one comes, and why a passing evaluation did not promote one.
    runtime::EvaluationRecord passed;
    passed.suite = "team_validation";
    passed.passed = true;
    Check(studio::NoBestFigure({}, passed).note.find("No test keeps one") != std::string::npos,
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
        Check(model.curriculum && model.curriculum->stage.find("stage 1 / 2") == 0,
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
        Check(run.find("Update 3 \xC2\xB7 trained") != std::string::npos
                && run.find("curriculum stage 1 of 2 (near)") != std::string::npos && run.find("[ Open viewer ]") != std::string::npos,
            "the header of Run sums the run up and offers the viewer: " + run);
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
    window.Show(studio::ProjectWindow::Section::Task);
    std::string page;
    Frame(window, &page);
    Check(page.find("The agent sees") != std::string::npos && page.find("The agent controls") != std::string::npos
            && page.find("It is rewarded for") != std::string::npos && page.find("(read-only)") == std::string::npos
            && page.find("continuous") != std::string::npos && page.find("Change a kind") != std::string::npos
            && page.find("Validated schema") == std::string::npos,
        "the Task page offers the kind of each action, 'move' being continuous");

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
    Check(page.find("on/off") != std::string::npos, "the reloaded Task page shows the new kind");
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

#if defined(PPOKIT_TEST_VIEW) && !defined(_WIN32)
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
    Check(window.Status().find("Viewer opened on update 10") != std::string::npos,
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

/** @brief The curriculum ppokit-run executes is a table of stages, and its progress is in sentences. */
void CommonCurriculumPage(std::filesystem::path const& folder)
{
    CopyReach(folder);
    auto project = schema::LoadProject(folder);
    project.externalCurriculumProgress = "checkpoints/curriculum-status.json";
    schema::SaveProject(project);

    std::string page = CurriculumPage(folder);
    Check(page.find("[ 1  near ] \xE2\x86\x92 [ 2  far ]") != std::string::npos && page.find("Stage 1 \xC2\xB7 near") != std::string::npos
            && page.find(" \xC2\xB7 now") == std::string::npos,
        "the stages ppokit-run goes through are a row of buttons; before a training none is marked: " + page);
    Check(page.find("Moves on when 80 % of 50 episodes succeed.") != std::string::npos
            && page.find("This stage sets") != std::string::npos && page.find("| Start distance | [0.2, 0.5] |") != std::string::npos
            && page.find("[0.5, 1.5]") == std::string::npos && page.find("| Source |") == std::string::npos,
        "the selected stage says its promotion rule as a sentence and shows only what it sets: " + page);
    Check(page.find("For every stage") != std::string::npos && page.find("| Schema | ppokit.curriculum/1 |") != std::string::npos
            && page.find("| Id | reach-distance |") != std::string::npos, "the values of the whole curriculum are rows of a form");
    Check(page.find("Not started yet.") != std::string::npos
            && page.find("Show the progress file") == std::string::npos,
        "before a training, the page says nothing has progressed");
    Check(page.find("[x] Use a curriculum") != std::string::npos && page.find("[ Save ]") == std::string::npos
            && page.find("Open the file") != std::string::npos,
        "the page has its header and its switch; a curriculum the Studio cannot edit offers no Save: " + page);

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
    Check(page.find("Stage 2 of 2: far") != std::string::npos
            && page.find("Moves on when 80 % of 50 episodes succeed.") != std::string::npos
            && page.find("Current window: 22 successes in 31 episodes.") != std::string::npos
            && page.find("Last decision: Maintained: 22/31 successes") != std::string::npos,
        "the progress is said in sentences: the stage, its rule, its window and the last decision: " + page);
    Check(page.find("Show the progress file") != std::string::npos, "the progress file itself can still be opened");
    Check(page.find("[ 1  near ] \xE2\x86\x92 [ 2  far \xC2\xB7 now ]") != std::string::npos
            && page.find("Stage 2 \xC2\xB7 far training is at this stage") != std::string::npos
            && page.find("| Start distance | [0.5, 1.5] |") != std::string::npos && page.find("[0.2, 0.5]") == std::string::npos,
        "the stage training is at is marked in the row and shown first: " + page);
    {
        studio::ProjectWindow window(folder, {RunnerProgram()});
        window.Show(studio::ProjectWindow::Section::Curriculum);
        Frame(window);
        window.Scenario().SelectCurriculumStage(0);
        std::string chosen;
        Frame(window, &chosen);
        Check(chosen.find("Stage 1 \xC2\xB7 near") != std::string::npos && chosen.find("| Start distance | [0.2, 0.5] |") != std::string::npos
                && chosen.find("training is at this stage") == std::string::npos,
            "another stage can be looked at: " + chosen);
        Check(!window.Unsaved(), "looking at a stage changes nothing");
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
    Check(ConsoleHas(window, "update 3/3") && window.Status() == "Train finished.",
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
    auto const page = [&] {
        window.Show(studio::ProjectWindow::Section::Task);
        std::string text;
        Frame(window);
        Frame(window, &text);
        return text;
    };
    // Whether the last Train was given weights.
    auto const given = [&] {
        for (std::size_t line = window.ConsoleLines().size(); line-- > 0;)
        {
            std::string const& text = window.ConsoleLines()[line];
            if (text.rfind("> ", 0) == 0) return text.find("--reward-weights") != std::string::npos;
        }
        return false;
    };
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
    opened.Show(studio::ProjectWindow::Section::Task);
    std::string text;
    Frame(opened);
    Frame(opened, &text);
    Check(text.find("The training keeps Time spent 0.25.") != std::string::npos, "a hand edit is not mistaken for a taken weight: " + text);
    // The checkpoints deleted to start over: the first training has the weights the page shows.
    std::filesystem::remove_all(folder / "checkpoints");
    train();
    Check(given() && inForce() == 0.75, "a training from zero takes the weights of the page, also after an edit in another editor");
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
        Check(window.Status() == "Train finished: the goal is not reached yet. Press Train to continue.",
            "a goal not reached is a result, not an error: " + window.Status());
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

void MissingProgram(std::filesystem::path const& folder)
{
    studio::ProjectWindow window(folder, {});
    schema::Project const& project = window.Project();
    Check(project.program.executable == "ppokit-run", "the copy names the common runtime");
    if (schema::FindProgram(project, schema::ProjectCommand::Train, {}).empty())
    {
        Check(!window.Launch(schema::ProjectCommand::Train)
                && window.Status().find("not found: build it") != std::string::npos,
            "a program that is not built is explained: " + window.Status());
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
    // With a PPOTrial checkout (PPOSTUDIO_PPOTRIAL_DIR), its shipped projects too.
    std::filesystem::path const root = PPOKIT_REPOSITORY_ROOT;
    for (char const* relative : {"Examples/FlightControl3D/projects/PC7", "Examples/BlueDefense/projects/BluePatrol"})
    {
        folders.push_back(root / relative);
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
        window.Show(Section::Task);
        Frame(window, &rendered);
        Check(rendered.find("The agent sees") != std::string::npos
            && rendered.find("It is rewarded for") != std::string::npos, project.name + ": the task is visible");
        window.Show(Section::Environment);
        Frame(window, &rendered);
        Check(rendered.find("What the simulation does in each episode.") != std::string::npos,
            project.name + ": the Environment view says what it is for");
        window.Scenario().SetWholeFileShown(true);
        Frame(window, &rendered);
        Check(rendered.find("Environment module") != std::string::npos
            && project.SettingsFile() && rendered.find(project.SettingsFile()->filename().string()) != std::string::npos,
            project.name + ": real environment settings source is visible");
        window.Show(Section::Curriculum);
        Frame(window, &rendered);
        if (!project.externalCurriculum.empty())
            Check(rendered.find("Use a curriculum") != std::string::npos && rendered.find("[ 1  ") != std::string::npos
                && rendered.find("Moves on when") != std::string::npos
                && rendered.find(std::filesystem::path(project.externalCurriculum).filename().string()) != std::string::npos
                && rendered.find("Studio, CLI and CI execute this schedule") != std::string::npos,
                project.name + ": common external curriculum source is visible and executable");
        else
            Check(rendered.find("This project declares no curriculum") != std::string::npos
                || rendered.find("This project has no curriculum") != std::string::npos,
                project.name + ": curriculum availability is explicit: " + rendered);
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
    Check(window.Status().find("Viewer opened on 'watch'") != std::string::npos,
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
    Check(text.find("What the simulation does in each episode.") != std::string::npos && text.find(teamTitle) != std::string::npos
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
    auto expected = original;
    expected["gates"][0]["thresholdPercent"] = 80U;
    expected["gates"][0]["autoAdvance"] = false;
    Check(ReadOrderedJson(into / "gates.json") == expected, "save preserves the gate sequence");
    Check(view.SetExternalScalar("/gates/0/maxSeconds", std::uint64_t{100}), "prepare conflicting draft");
    expected["gates"][0]["maxSeconds"] = 200U;
    WriteOrderedJson(into / "gates.json", expected);
    Check(!view.Save() && ReadOrderedJson(into / "gates.json") == expected, "external changes are not overwritten");
    view.SetEditingAllowed(false);
    Check(!view.SetExternalScalar("/gates/0/maxSeconds", std::uint64_t{100}), "editing is disabled during a run");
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
    SupervisedProject(root / "supervised");
    WatchedEnvironment(root / "watched_environment");
    StopTraining(folder, programs);
    GoalOfTheTraining(root / "goal", programs);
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
    NoCurriculumUnderTheRunner(root / "no_curriculum");
    ActionKindEditing(root / "action_kind");
    TimeMachineFromTraining(root / "time_machine", programs);
#if defined(PPOKIT_TEST_VIEW) && !defined(_WIN32)
    ReplayViewerRelaunch(root / "replay_viewer");
#endif
    FindGoodSettings(root / "tune", programs);
    SectionIssues(root / "section_issues");
    OverviewFigures();
    OverviewAfterTraining(root / "overview");
    NetworkIssueFollowsTheEdits(root / "network_issue");
    BrokenNetworkIsNeverSavedByALaunch(root / "broken_network");
    LeavingAsksAboutTheNetwork(root / "leaving");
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
