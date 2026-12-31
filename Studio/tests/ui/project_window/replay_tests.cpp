// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Games opened from the window: a replay, Play, and what closing them does.
 */
#include "window_support.hpp"

namespace {

using namespace window_tests;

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
    Check(opened().size() == 2 && window.Status() == "Replay ready. Press the play icon of an episode.",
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
    Check(opened().size() == 3 && window.Status() == "Replay ready. Press the play icon of an episode.",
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

#endif

void Checks(std::filesystem::path const& root)
{
#if defined(PPOKIT_TEST_VIEW) && !defined(_WIN32)
    ReplayViewerRelaunch(root / "replay_viewer");
#endif
#if defined(PPOKIT_PONG_PROJECT) && !defined(_WIN32)
    ClosingTheGameEndsPlay(root / "game_closed");
    WatchRecordsTheReplay(root / "watch_records");
#endif
#if defined(PPOKIT_BLUE_ENVIRONMENT) && defined(PPOKIT_REPOSITORY_ROOT)
    BlueTrainingOpensViewer(root / "blue_viewer");
#endif
}

} // namespace

int main()
{
    return RunChecks("replay", Checks);
}
