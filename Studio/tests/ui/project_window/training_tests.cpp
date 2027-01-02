// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Trainings started from the window: launch settings, goal, settings search, time machine.
 */
#include "window_support.hpp"

#include "top_bar.hpp"

namespace {

using namespace window_tests;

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
        Check(popup->Size.x <= io.DisplaySize.x * 0.9F + 1.F && popup->Pos.x >= 0.F && popup->Rect().Max.x <= io.DisplaySize.x
                && popup->Rect().Max.y <= io.DisplaySize.y,
            "launch settings fit the small viewport");
        Check(popup->Pos.y >= host.buttonCenter.y + ImGui::GetFrameHeight() * 0.5F, "under their button: it can still be seen");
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
    ImGuiID const field = ImHashStr("##policy", 0, ImHashStr("Play with", 0, LaunchSettingsHost::Rows("advanced")));
    auto const over = [&](float x, float y) {
        io.AddMousePosEvent(x, y);
        Frame(host);
        return ImGui::GetCurrentContext()->HoveredId == field;
    };
    float const middle = popup->Pos.x + popup->Size.x * 0.5F;
    float y = popup->Pos.y;
    while (y < popup->Pos.y + popup->Size.y && !over(middle, y)) y += 6.F;
    float left = middle;
    float right = middle;
    while (over(left - 2.F, y)) left -= 2.F;
    while (over(right + 2.F, y)) right += 2.F;
    float const needed = ImGui::CalcTextSize("BEST, else LATEST").x + ImGui::GetFrameHeight()
        + ImGui::GetStyle().FramePadding.x;
    Check(right - left >= needed, "its field is " + std::to_string(right - left) + " wide for " + std::to_string(needed));
    Click(host, ImVec2(io.DisplaySize.x - 2.F, io.DisplaySize.y - 2.F));
    Frame(host);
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

/** @brief An environment that decides the start may start over: what the window says before and after such a training stays true. */
void EnvironmentThatDecides(std::filesystem::path const& folder)
{
    using Command = schema::ProjectCommand;
    std::filesystem::path const project = CopyReach(folder / "project");
    {
        studio::ProjectWindow trained(project, {RunnerProgram()});
        Check(trained.Launch(Command::Train), "an agent to go on from");
        WaitForProgram(trained);
    }
    schema::Project decided = schema::LoadProject(project);
    decided.environmentRunProfile = true;
    schema::SaveProject(decided);
    // A ppokit-run that ends at once: what a training leaves is written here.
    std::filesystem::path const runner = folder / RunnerProgram().filename();
    std::filesystem::copy_file(PPOKIT_COMPUTERS_PROGRAM, runner, std::filesystem::copy_options::overwrite_existing);
    studio::ProjectWindow window(project, {runner});
    Frame(window);
    Check(window.TrainStart().find("as the environment decides") != std::string::npos, "Train promises no resume: " + window.TrainStart());
    Check(window.Launch(Command::Train), "Train starts: " + window.Status());
    WaitForProgram(window);
    Check(window.Status().find("Nothing was trained") == 0, "an agent left as it was: nothing was trained: " + window.Status());
    Check(window.Launch(Command::Train), "Train starts again: " + window.Status());
    std::filesystem::path const agent = decided.LatestCheckpoint();
    std::filesystem::last_write_time(agent, std::filesystem::last_write_time(agent) + std::chrono::seconds(5));
    WaitForProgram(window);
    Check(window.Status().find("Nothing was trained") == std::string::npos,
        "another agent trained up to the same update is a training: " + window.Status());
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
    // What the project observes is read again now and then: its game can be shown from there on.
    Check(PollUntil(window, [&] { Frame(window, &running); return running.find("viewer") != std::string::npos; }, std::chrono::seconds(10)),
        "a project with observers offers its viewer: " + running);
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
    Check(ended.find("\n    ended ") != std::string::npos && ended.find("    training \xC2\xB7 ") == std::string::npos,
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
    Check(page.find("Timeline of 'reach_smoke' 4 snapshots") != std::string::npos,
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
    Check(ViewText(text).find("\n    Update\n    3\n") != std::string::npos && ViewText(text).find("Curriculum completed") == std::string::npos
            && ViewText(text).find("Stage ") == std::string::npos,
        "with its curriculum switched off Progress has no stage line: " + ViewText(text));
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

/** @brief A training held by Pause is said to be paused, and nowhere beside that to be training; Resume gives its words back. */
void PausedTrainingIsNotTraining(std::filesystem::path const& folder, std::vector<std::filesystem::path> const& programs)
{
    CopyReach(folder);
    schema::Project project = schema::LoadProject(folder);
    project.program.train = schema::ProjectCommandLine{{}, {"train", "--project", "{project}", "--updates", "100000"}};
    project.externalCurriculum.clear();
    schema::SaveProject(project);
    studio::ProjectWindow window(folder, programs);
    Check(window.Launch(schema::ProjectCommand::Train) && window.Status() == "Training.", "a long training starts: " + window.Status());
    std::string text;
    auto const until = [&](char const* part) {
        return PollUntil(window, [&] { Frame(window, &text); return text.find(part) != std::string::npos; }, std::chrono::seconds(30));
    };
    Check(until("Training \xC2\xB7 ") && until("update "), "it trains: " + text);
    // Pause stands before Stop, the last button of the line.
    ImVec2 const pause = studio::TopBarActionCenter(0);
    Check(until("[ Pause ]") || until("Pause"), "Pause is offered: " + text);
    Click(window, pause);
    Check(until("Paused \xC2\xB7 "), "Pause holds it: " + text);
    std::string const bar = text.substr(0, text.find("\n---"));
    Check(bar.find("Training") == std::string::npos && text.find("    training \xC2\xB7 ") == std::string::npos
            && text.find("    paused \xC2\xB7 ") != std::string::npos,
        "a paused training is not said to train beside that: " + text);
    Click(window, pause);
    Check(until("Training \xC2\xB7 ") && window.Status() == "Training.", "Resume goes on: " + text);
    Click(window, window.StopButtonCenter());
    WaitForProgram(window);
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
        window.Show(studio::ProjectWindow::Section::Run);
        std::string progress;
        Frame(window);
        Frame(window, &progress);
        Check(progress.find("Goal reached.") != std::string::npos, "and Progress says it too: " + progress);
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
    window.Show(studio::ProjectWindow::Section::Evaluation);
    Frame(window);
    Frame(window, &panel);
    Check(panel.find("[ Export LATEST ]") != std::string::npos, "and without a BEST the button exports LATEST: " + panel);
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
    Check(FindItem(host, "##start", LaunchSettingsHost::Rows("launch")).x > 0.F, "so is the first choice");
    // The last choices are a turn of the wheel away.
    io.AddMousePosEvent(settled.GetCenter().x, settled.GetCenter().y);
    Frame(host);
    io.AddMouseWheelEvent(0.F, -50.F);
    for (int frame = 0; frame < 3; ++frame) Frame(host);
    Check(FindItem(host, "Done").y == done.y, "Done does not scroll with them");
    Check(FindItem(host, "##start", LaunchSettingsHost::Rows("launch")).x < 0.F, "the first choice went up");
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
    ImVec2 const field = LastTextField(host);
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

/** @brief On a small screen the choices rarely needed open in view: they opened under the visible part. */
void AdvancedChoicesOpenInView(std::filesystem::path const& folder)
{
    LaunchSettingsHost host;
    host.project.root = folder;
    host.left = 480.F;
    ImGuiIO& io = ImGui::GetIO();
    ImVec2 const previousSize = std::exchange(io.DisplaySize, ImVec2(640.F, 220.F));
    Frame(host);
    Click(host, host.buttonCenter);
    for (int frame = 0; frame < 3; ++frame) Frame(host);
    ImGuiWindow const* const popup = LaunchSettingsHost::Popup();
    Check(popup != nullptr, "the launch settings open");
    if (popup == nullptr) return;
    io.AddMousePosEvent(popup->Rect().GetCenter().x, popup->Rect().GetCenter().y);
    Frame(host);
    io.AddMouseWheelEvent(0.F, -50.F);
    for (int frame = 0; frame < 3; ++frame) Frame(host);
    ImVec2 const line = FindItem(host, "Advanced settings###advanced-settings");
    Check(line.x > 0.F, "their line is at the end");
    Click(host, line);
    for (int frame = 0; frame < 4; ++frame) Frame(host);
    ImVec2 const first = FindItem(host, "##policy", ImHashStr("Evaluate with", 0, LaunchSettingsHost::Rows("advanced")));
    Check(first.x > 0.F && first.y < popup->Rect().Max.y, "opened, the first of them is in sight without a turn of the wheel");
    Click(host, FindItem(host, "Done"));
    Frame(host);
    io.DisplaySize = previousSize;
}

/** @brief The launch settings of a project, chosen with the mouse. */
struct LaunchPanel final
{
    LaunchSettingsHost host;
    /** @brief What it shows, and who is asking, for the messages. */
    std::string text;
    std::string who;

    void Draw()
    {
        Frame(host);
        Frame(host, &text);
    }
    void Open()
    {
        Draw();
        Click(host, host.buttonCenter);
        Draw();
    }
    /** @brief The command line of the next Train. */
    std::string Command() const
    {
        std::string line;
        for (std::string const& argument : host.settings.Arguments(schema::ProjectCommand::Train, host.project.program.train->arguments))
            line += (line.empty() ? "" : " ") + argument;
        return line;
    }
    void Choose(char const* list, std::string const& choice)
    {
        Click(host, FindItem(host, list, LaunchSettingsHost::Rows("launch")));
        Frame(host);
        ImVec2 const place = FindItem(host, choice.c_str());
        Check(place.x > 0.F, who + "'" + choice + "' is offered");
        Click(host, place);
        Draw();
        Check(text.find(choice == "Updates more" ? "more" : choice == "Updates in total" ? "in total" : choice) != std::string::npos,
            who + "'" + choice + "' is what the panel shows: " + text);
    }
};

/**
 * @brief The command line each start and each length gives, chosen with the mouse, for a trained project.
 * @param environmentDecides The project has a run profile: ppokit-run then asks the environment where nothing is chosen, so
 *        that every choice of the user has to be an option. Elsewhere, what the command does already adds none.
 */
void ChoicesBecomeOptions(std::filesystem::path const& folder, bool environmentDecides)
{
    std::filesystem::remove_all(folder);
    LaunchPanel panel;
    schema::Project& project = panel.host.project;
    project.root = folder;
    project.environmentRunProfile = environmentDecides;
    project.program.train.emplace();
    project.program.train->arguments = {"train"};
    std::filesystem::create_directories(project.LatestCheckpoint().parent_path());
    std::ofstream(project.LatestCheckpoint(), std::ios::binary) << "trained";
    std::string const who = panel.who = environmentDecides ? "the environment decides: " : "ppokit-run decides: ";
    std::string const own = "As the environment decides";
    panel.Open();
    bool const saysSo = panel.text.find(own) != std::string::npos && panel.text.find("{ 100 }") == std::string::npos
        && panel.text.find("Continue the last training") == std::string::npos;
    Check(saysSo == environmentDecides && panel.Command() == "train", who + "nothing chosen, nothing added: " + panel.text);
    panel.Choose("##start", "Start from scratch");
    Check(panel.Command() == "train --fresh", who + "from scratch gives " + panel.Command());
    panel.Choose("##start", "Continue the last training");
    Check(panel.Command() == (environmentDecides ? "train --resume" : "train"), who + "continuing gives " + panel.Command());
    if (environmentDecides) panel.Choose("##start", own);
    if (environmentDecides) panel.Choose("##length", "Updates more");
    Check(panel.Command() == (environmentDecides ? "train --updates 100" : "train"), who + "100 updates more give " + panel.Command());
    Retype(panel.host, FirstTextField(panel.host), "900");
    Press(panel.host, ImGuiKey_Enter);
    Check(panel.Command() == "train --updates 900", who + "900 updates more give " + panel.Command());
    panel.Choose("##length", "Updates in total");
    Check(panel.Command() == "train --until-update 900", who + "900 updates in total give " + panel.Command());
    panel.Choose("##start", "Start from scratch");
    Check(panel.Command() == "train --fresh --until-update 900", who + "both choices give " + panel.Command());
    Click(panel.host, FindItem(panel.host, "own-length", LaunchSettingsHost::Rows("launch")));
    panel.Draw();
    Check(panel.Command() == "train --fresh", who + "one click takes the length back: " + panel.Command());
    Click(panel.host, FindItem(panel.host, "Done"));
    Frame(panel.host);
}

/** @brief The updates already made count in the total of a training that continues, not in one that starts from scratch. */
void UpdatesInTotal(std::filesystem::path const& folder, std::vector<std::filesystem::path> const& programs)
{
    CopyReach(folder);
    schema::Project project = schema::LoadProject(folder);
    project.program.train = schema::ProjectCommandLine{{}, {"train", "--project", "{project}", "--updates", "3"}};
    schema::SaveProject(project);
    {
        studio::ProjectWindow window(folder, programs);
        Check(window.Launch(schema::ProjectCommand::Train), "Train starts: " + window.Status());
        WaitForProgram(window);
    }
    LaunchPanel panel;
    panel.host.project = project;
    panel.host.project.program.train->arguments = {"train"};
    panel.Open();
    panel.Choose("##length", "Updates in total");
    Check(panel.Command() == "train --until-update 103", "100 more after 3 are 103 in total: " + panel.Command());
    panel.Choose("##length", "Updates more");
    Check(panel.Command() == "train", "and 100 more again: " + panel.Command());
    panel.Choose("##start", "Start from scratch");
    panel.Choose("##length", "Updates in total");
    Check(panel.Command() == "train --fresh --until-update 100", "from scratch, 100 more are 100 in total: " + panel.Command());
    Click(panel.host, FindItem(panel.host, "Done"));
    Frame(panel.host);
}

/** @brief Start and Length say what the next Train does, in words: the choices of the project are read, not named. */
void StartAndLengthSayWhatTrainDoes(std::filesystem::path const& folder)
{
    using studio::LaunchSettings;
    std::filesystem::remove_all(folder);
    LaunchSettingsHost host;
    host.project.root = folder;
    host.project.program.train.emplace();
    host.project.program.train->arguments = {"train", "--updates", "800"};
    std::string panel;
    auto const draw = [&] {
        Frame(host);
        Frame(host, &panel);
    };
    draw();
    Click(host, host.buttonCenter);
    draw();
    Check(panel.find("Start from scratch") != std::string::npos && panel.find("{ 800 }") != std::string::npos && panel.find("more") != std::string::npos
            && panel.find("project says") == std::string::npos,
        "before the first training: from scratch, for 800 updates more: " + panel);
    std::filesystem::create_directories(host.project.LatestCheckpoint().parent_path());
    std::ofstream(host.project.LatestCheckpoint(), std::ios::binary) << "trained";
    draw();
    Check(panel.find("Continue the last training") != std::string::npos && host.settings.start == LaunchSettings::Start::Project,
        "trained, the next Train continues, and the command of the project is left as it is: " + panel);

    ImVec2 const length = FirstTextField(host);
    auto const command = [&] { return host.settings.Arguments(schema::ProjectCommand::Train, host.project.program.train->arguments); };
    Retype(host, length, "900");
    Press(host, ImGuiKey_Enter);
    Check(host.settings.budget == LaunchSettings::Budget::Additional && command() == std::vector<std::string>({"train", "--updates", "900"}),
        "another length is for this launch");
    Retype(host, length, "800");
    Press(host, ImGuiKey_Enter);
    Check(host.settings.budget == LaunchSettings::Budget::Project && command() == host.project.program.train->arguments, "that of the project changes nothing");
    Retype(host, length, "900");
    Press(host, ImGuiKey_Enter);
    Click(host, FindItem(host, "own-length", LaunchSettingsHost::Rows("launch")));
    draw();
    Check(host.settings.budget == LaunchSettings::Budget::Project && panel.find("{ 800 }") != std::string::npos, "one click goes back to it: " + panel);

    host.project.program.train->arguments = {"train", "--until-curriculum"};
    draw();
    Check(panel.find("Until the curriculum ends") != std::string::npos && command() == host.project.program.train->arguments,
        "a training that lasts until its curriculum is completed says so: " + panel);
    host.project.program.train->arguments = {"train", "--until-update", "5000", "--fresh"};
    draw();
    Check(panel.find("in total") != std::string::npos && panel.find("{ 5000 }") != std::string::npos && panel.find("Start from scratch") != std::string::npos,
        "and so do a last update and a command that starts over: " + panel);
    Click(host, FindItem(host, "Done"));
    Frame(host);
}

void Checks(std::filesystem::path const& root)
{
    std::filesystem::path const folder = CopyReach(root / "reach");
    std::vector<std::filesystem::path> const programs{RunnerProgram()};
    LaunchChoices();
    LaunchSettingsPanel(folder);
    DefaultPolicyIsReadWhole(folder);
    CommandsForSeveralComputers(root / "several_computers", root / "computers");
    WatchedEnvironment(root / "watched_environment");
    StopTraining(folder, programs);
    PausedTrainingIsNotTraining(root / "paused", programs);
    GoalOfTheTraining(root / "goal", programs);
    NothingToPlayBeforeTraining(root / "never_trained", programs);
    AnotherAlgorithm(root / "another_algorithm");
    PlayWithoutTheLibrariesOfTrain(root / "own_player");
    NativeSettingsSource(root / "native_settings");
    StageOnProgress(root / "stage_on_progress");
    TerminalRunOfAnyProgram(root / "terminal_run_of_any_program");
    TimeMachineFromTraining(root / "time_machine", programs);
    FindGoodSettings(root / "tune", programs);
    LaunchPanelKeepsItsButton(folder);
    AdvancedChoicesOpenInView(folder);
    StartAndLengthSayWhatTrainDoes(root / "start_and_length");
    ChoicesBecomeOptions(root / "choices", false);
    ChoicesBecomeOptions(root / "choices", true);
    UpdatesInTotal(root / "in_total", programs);
    EnvironmentThatDecides(root / "decided");
    StopTimeoutIsTyped(folder);
}

} // namespace

int main()
{
    return RunChecks("training", Checks);
}
