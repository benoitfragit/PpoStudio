// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The frame of a project: menu, bar at the top, leaving, closing, keys, projects that are not built.
 */
#include "window_support.hpp"

namespace {

using namespace window_tests;

/** @brief Opens a page as a user does: its menu entry, then its tab when the entry opened another page. */
void OpenPage(studio::ProjectWindow& window, studio::ProjectWindow::Section section)
{
    Click(window, window.NavigationEntryCenter(section));
    if (window.Shown() != section) Click(window, window.NavigationEntryCenter(section));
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

void Sections(studio::ProjectWindow& window)
{
    using Section = studio::ProjectWindow::Section;
    Check(window.Issues().empty(), "a complete project has nothing to look at");
    for (Section const section : {Section::Overview, Section::Network, Section::Training, Section::Evaluation,
             Section::Task, Section::Actions, Section::Rewards, Section::Run, Section::TimeMachine, Section::Console})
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
    for (Section const section : {Section::Overview, Section::Task, Section::Actions, Section::Rewards, Section::Network,
             Section::Training, Section::Curriculum, Section::Evaluation, Section::Run, Section::Console})
    {
        OpenPage(window, section);
        Check(window.Shown() == section, "a click on the menu, then on a tab, opens a page");
    }
    window.Show(Section::Environment);
    Frame(window);
    Check(window.Shown() == Section::Task, "without a settings file, the environment opens on its observations");
    // An entry opens the page last shown among its own.
    OpenPage(window, Section::Run);
    OpenPage(window, Section::Overview);
    Click(window, window.NavigationEntryCenter(Section::Training));
    Check(window.Shown() == Section::Run, "Training opens again on Progress, the page left");
    OpenPage(window, Section::Training);
    window.Show(Section::Console);
    Frame(window);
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
        Check(ViewText(text).find("sees 3 values") != std::string::npos && ViewText(text).find("How it learns") != std::string::npos
                && ViewText(text).find("Collect experience") == std::string::npos,
            "then the project, a line per part; how it learns waits under its name: [" + ViewText(text) + "]");
    }
    io.DisplaySize = previousSize;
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
    Check(app.CreateProject(studio::TemplateProject{"lander", root, tools::DefaultProjectTemplate}) && app.Project() != nullptr, "a new project is created and opened");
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
    Check(window.Shown() == Section::Task && curriculum.find("Observations Actions Rewards Settings") != std::string::npos
            && curriculum.find("Curriculum") == std::string::npos,
        "a project without a curriculum file has no Curriculum page: " + curriculum);
    window.Show(Section::Environment);
    window.Scenario().SetWholeFileShown(true);
    // The groups of the file are open; what they hold opens on demand. A window as high as the page has them all in sight.
    ImGuiIO& io = ImGui::GetIO();
    ImVec2 const usual = io.DisplaySize;
    io.DisplaySize.y = 4000.F;
    Frame(window);
    Frame(window);
    OpenGroup(window, {"/training"}, "/training/startScale");
    OpenGroup(window, {"/training", "/training/startScale"}, "/training/startScale/stages");
    std::string environment;
    Frame(window, &environment);
    io.DisplaySize = usual;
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
            for (Section const section : {Section::Overview, Section::Environment, Section::Task, Section::Actions,
                     Section::Rewards, Section::Network, Section::Training, Section::Curriculum, Section::Evaluation,
                     Section::Run, Section::TimeMachine, Section::Console})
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
            project.name + ": all the parts of the task are reachable");
        window.Show(Section::Environment);
        Frame(window, &rendered);
        // Either the settings to edit or the reason why there are none.
        Check(window.Shown() == Section::Environment
                && (rendered.find("Search settings") != std::string::npos
                    || (rendered.find("read only") != std::string::npos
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
                && rendered.find("[x] Use a curriculum") != std::string::npos && rendered.find("Stages") != std::string::npos
                && (rendered.find("Moves on when") != std::string::npos
                    || rendered.find("The curriculum is completed when") != std::string::npos),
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
            field = ImHashStr("##Width", 0, ImHashStr(block.c_str(), 0, ImHashData(&actor, sizeof actor, window->ID)));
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
    AppClick(app, studio::FormButtonCenter(studio::FormAnswer::Accept));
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
    AppClick(app, studio::FormButtonCenter(studio::FormAnswer::Cancel));
    Check(!app.QuitWaitsForWindow(), "after Cancel, no close waits any more");

    Check(!app.RequestQuit() && app.QuitWaitsForWindow(), "the window comes back for the question about a change made before");
    AppFrame(app);
    AppFrame(app);
    AppClick(app, studio::FormButtonCenter(studio::FormAnswer::Other));
    Check(app.QuitConfirmed(), "which is answered as usual");

    studio::StudioApp unchanged(into / "recent.json", {RunnerProgram()});
    unchanged.OpenProject(folder);
    Frame(unchanged);
    Check(unchanged.RequestQuit() && !unchanged.QuitWaitsForWindow(), "with nothing to ask, it closes at once and does not come back");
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
        ImVec2 const rename = FindItem(window, "##stage-rename");
        ImVec2 const remove = FindItem(window, "##stage-remove");
        Check(rename.x > 0.F && remove.x > 0.F, "the actions of the stage are at the end of its title");
        Click(window, rename);
        Check(has(Shown(window), "Rename the stage"), "Rename asks for the name");
        for (char const letter : {'x', 'y'})
        {
            ImGui::GetIO().AddInputCharacter(static_cast<unsigned int>(letter));
            Frame(window);
        }
        // As in every field of the Studio: the first Escape gives back the text it had, the next one closes the dialog.
        Press(window, ImGuiKey_Escape);
        Press(window, ImGuiKey_Escape);
        Check(!has(Shown(window), "Rename the stage") && !window.Unsaved(), "Escape gives the new name up");

        Click(window, rename);
        ImGui::GetIO().AddInputCharacter(static_cast<unsigned int>('z'));
        Frame(window);
        Press(window, ImGuiKey_Enter);
        Check(!has(Shown(window), "Rename the stage") && view.CurriculumStageNames().front() == "z" && window.Unsaved(),
            "Enter in the field gives the name typed: " + view.CurriculumStageNames().front());
        Click(window, studio::ViewActionCenter(0));
        Check(!window.Unsaved(), "Revert gives the stage its name back");

        Click(window, remove);
        Check(has(Shown(window), "its rehearsal weights go with it."), "Remove asks first");
        Press(window, ImGuiKey_Escape);
        Check(!has(Shown(window), "its rehearsal weights go with it.") && view.CurriculumStageCount() == stages, "Escape keeps the stage");
        Click(window, remove);
        Press(window, ImGuiKey_Enter);
        Check(!has(Shown(window), "its rehearsal weights go with it.") && view.CurriculumStageCount() + 1 == stages, "Enter removes it");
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
        ImVec2 const list = FindItem(window, "##Activation");
        Check(list.x > 0.F, "the settings have a list");
        Click(window, list);
        Check(menuOpen(), "the list is open");
        Press(window, ImGuiKey_Escape);
        Check(!menuOpen() && network.SettingsNode() == block && !network.Dirty(), "Escape closes the list and chooses nothing");
        ImVec2 const launch = FindItem(window, "Launch settings");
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
    ImVec2 const field = LastTextField(host);
    Check(field.x > 0.F, "the launch settings have a field for the history");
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
    std::string text;
    Frame(window, &text);
    Check(InOrder(text, {"Observations Actions Rewards Curriculum", "Unsaved changes", "[ Revert ]", "[ Save ]", "Not started yet."}),
        "Revert and Save come in the header with the first change: " + text);
    Click(window, studio::ViewActionCenter(1));
    Frame(window, &text);
    Check(!window.Unsaved() && InOrder(text, {"Observations Actions Rewards Curriculum", "Curriculum saved.", "Not started yet."})
            && text.find("[ Save ]") == std::string::npos,
        "what Save answers stands in the header, where \"Unsaved changes\" was: " + text);
    ImVec2 const saved = FirstTextField(window);
    Check(std::fabs(saved.y - before.y) < 1.F && std::fabs(saved.x - before.x) < 1.F,
        "nor does Save move them: " + std::to_string(before.y) + " then " + std::to_string(saved.y));
}

void Checks(std::filesystem::path const& root)
{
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
    SupervisedProject(root / "supervised");
    MinimisedWindow(root / "minimised", programs);
    MissingProgram(folder);
    InstalledBesideItsBuild(root / "two_copies", folder);
    UnbuiltProject(root / "unbuilt");
    ProgramSettingsProject(root / "own_program");
#if defined(PPOKIT_REPOSITORY_ROOT)
    ShippedProjectNavigation();
#endif
    OpeningChangesNoFile(root / "untouched");
    SectionIssues(root / "section_issues");
    ClosingTakesTheValueBeingTyped(root / "closing_while_typing");
    ClosingAMinimisedWindow(root / "closing_minimised");
    EscapeCancelsAndEnterAnswers(root / "escape_and_enter");
    TypingMovesNothing(root / "typing_moves_nothing");
    EscapeLeavesTheFieldFirst(folder);
    StartScreen(root, programs);
}

} // namespace

int main()
{
    return RunChecks("shell", Checks);
}
