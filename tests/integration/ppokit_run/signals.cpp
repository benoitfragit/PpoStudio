// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Signals received by `ppokit-run`: a save, a pause that ends, an evaluation played again (not on Windows).
 */
#include "integration/ppokit_run/support.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#if !defined(_WIN32)
#include <csignal>
#include <cstdlib>
#include <fcntl.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "ppokit/artifacts/artifact.hpp"

namespace run_tests {

#ifndef _WIN32

namespace {

/** @brief Longest wait for a child process, in polls of ChildPoll. */
constexpr int ChildPolls = 12000;

constexpr std::chrono::milliseconds ChildPoll(10);

/**
 * @brief Starts the runner as a direct child, so that a signal reaches it and not a shell.
 * @param arguments Arguments of ppokit-run, one per element.
 * @param output File that receives its standard output and error.
 * @param temporary Its folder of temporary files; the one of this test when empty.
 * @return Process id of the runner; -1 when it could not be started.
 */
pid_t StartRunner(std::vector<std::string> const& arguments, fs::path const& output, fs::path const& temporary = {})
{
    std::string const runner = Runner();
    std::vector<char*> argv{const_cast<char*>(runner.c_str())};
    for (std::string const& argument : arguments) argv.push_back(const_cast<char*>(argument.c_str()));
    argv.push_back(nullptr);
    pid_t const child = fork();
    if (child != 0) return child;
    int const file = open(output.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (file < 0) _exit(126);
    dup2(file, STDOUT_FILENO);
    dup2(file, STDERR_FILENO);
    close(file);
    // The test may itself run with these signals ignored (a background job): the runner must not inherit that.
    std::signal(SIGINT, SIG_DFL);
    std::signal(SIGTERM, SIG_DFL);
    if (!temporary.empty()) setenv("TMPDIR", temporary.c_str(), 1);
    execv(runner.c_str(), argv.data());
    _exit(127);
}

/** @brief Whether the child has ended; its exit code then goes to `code` (minus the signal that killed it, if one did). */
bool ChildEnded(pid_t child, int& code)
{
    int status = 0;
    if (waitpid(child, &status, WNOHANG) != child) return false;
    code = WIFEXITED(status) ? WEXITSTATUS(status) : -WTERMSIG(status);
    return true;
}

/**
 * @brief Waits for a started runner; kills it when it does not end in time.
 * @param tick Called between two polls (a supervisor to pump); may be empty.
 * @return Its exit code and what it printed.
 */
Outcome FinishRunner(pid_t child, fs::path const& output, std::function<void()> const& tick = {})
{
    Outcome outcome;
    bool ended = false;
    for (int poll = 0; poll < ChildPolls && !ended; ++poll)
    {
        if (tick) tick();
        ended = ChildEnded(child, outcome.code);
        if (!ended) std::this_thread::sleep_for(ChildPoll);
    }
    if (!ended)
    {
        kill(child, SIGKILL);
        waitpid(child, nullptr, 0);
    }
    outcome.output = ReadText(output);
    return outcome;
}

/** @brief Waits until a run in progress has journaled `updates` updates. */
bool WaitForUpdates(fs::path const& project, std::size_t updates, std::function<void()> const& tick = {})
{
    for (int poll = 0; poll < ChildPolls; ++poll)
    {
        if (tick) tick();
        if (JournaledUpdates(project) >= updates) return true;
        std::this_thread::sleep_for(ChildPoll);
    }
    return false;
}

/** @brief What a run stopped by a signal must leave: exit 0, the message, a generation of its last update that resumes. */
void CheckGracefulStop(fs::path const& project, Outcome const& stopped, std::string const& what)
{
    Check(stopped.code == 0, what + ": a run stopped by a signal exits 0 like a Studio stop: " + stopped.output);
    Check(Contains(stopped.output, "Stopping after this update (Ctrl+C again to kill)"),
        what + ": the signal is answered: " + stopped.output);
    if (stopped.code != 0) return;
    std::uint64_t const saved = ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates;
    Check(Contains(stopped.output, "Stopped on request at update " + std::to_string(saved) + ", checkpoint saved."),
        what + ": the run says where it stopped and that it saved: " + stopped.output);
    Check(saved >= 2 && saved < 100000 && ReadJson(project / "checkpoints" / "generation.json").at("update") == saved
            && JournaledUpdates(project) == saved,
        what + ": the generation is the one of the last journaled update, saved by the stop alone");
    Outcome const resumed = Run("train --resume --updates 1 --project \"" + project.string() + "\"");
    std::string const next = std::to_string(saved + 1);
    Check(resumed.code == 0 && Contains(resumed.output, "Resuming from")
            && Contains(resumed.output, "update " + next + "/" + next),
        what + ": train --resume continues from the saved update: " + resumed.output);
}

/** @brief Waits until `file` exists. */
bool WaitForFile(fs::path const& file)
{
    for (int poll = 0; poll < ChildPolls; ++poll)
    {
        if (fs::exists(file)) return true;
        std::this_thread::sleep_for(ChildPoll);
    }
    return false;
}

/** @brief Whether `runs` holds the copies of several runs and none of them holds `name`. */
bool NoCopyHolds(fs::path const& runs, std::string const& name)
{
    std::size_t copies = 0;
    bool clean = fs::is_directory(runs);
    for (fs::directory_entry const& run : fs::directory_iterator(runs))
    {
        if (!fs::is_directory(run.path() / "project")) continue;
        ++copies;
        clean = clean && !fs::exists(run.path() / "project" / name);
    }
    return clean && copies > 1;
}

} // namespace

/**
 * @brief A search and a sweep copy the project once, before any run, into a base snapshot
 *        that every run copies: a file added while the first run trains reaches no run.
 */
void SearchesCopyOneSnapshot(fs::path const& root)
{
    fs::path const project = MakeProject(root / "snapshot-source", 100.0);
    WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
    std::string const late = "edited-during-the-search.txt";
    fs::path const log = root / "snapshot-tune.txt";
    pid_t const search = StartRunner({"tune", "--budget-updates", "1", "--seeds", "2", "--parallel", "1", "--project",
        project.string()}, log);
    fs::path const tune = project / "checkpoints" / "tune";
    bool const started = WaitForFile(tune / "runs" / "current__seed1" / "project" / "project.json");
    std::ofstream(project / late) << "an edit made while the search runs\n";
    Outcome const searched = FinishRunner(search, log);
    Check(started && searched.code == 0 && NoCopyHolds(tune / "runs", late)
            && fs::is_regular_file(tune / "base" / "project.json") && !fs::exists(tune / "base" / late),
        "tune: every run copies the snapshot made before the first run: " + searched.output);
    fs::remove(project / late);

    fs::path const spec = root / "snapshot.json";
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1, 2}}, {"suite", "smoke"},
                        {"rank_by", "mean_return"},
                        {"settings", Json::array({{{"name", "base"}}, {{"name", "fast"}, {"ppo", {{"clip", 0.3}}}}})}});
    fs::path const output = root / "snapshot.sweep";
    fs::path const sweepLog = root / "snapshot-sweep.txt";
    pid_t const sweep = StartRunner({"sweep", "--parallel", "1", "--project", project.string(), "--spec", spec.string()},
        sweepLog);
    bool const swept = WaitForFile(output / "base__base__seed1" / "project" / "project.json");
    std::ofstream(project / late) << "an edit made while the sweep runs\n";
    Outcome const finished = FinishRunner(sweep, sweepLog);
    Check(swept && finished.code == 0 && NoCopyHolds(output, late) && fs::is_regular_file(output / "base" / "project.json"),
        "sweep: every run copies the snapshot made before the first run: " + finished.output);
    fs::remove(project / late);
}

/**
 * @brief Ctrl+C (SIGINT) and SIGTERM stop a training at its next update boundary with a save,
 *        with and without the control channel of the Studio.
 */
void SignalStopsTrainingWithASave(fs::path const& root)
{
    // Nothing is saved before the stop: --save-every is far beyond what the run reaches.
    std::vector<std::string> const train{"train", "--updates", "100000", "--save-every", "100000", "--fresh", "--project"};

    fs::path const interrupted = MakeProject(root / "signal-interrupt", 100.0);
    std::vector<std::string> arguments = train;
    arguments.push_back(interrupted.string());
    pid_t child = StartRunner(arguments, root / "signal-interrupt.txt");
    Check(child > 0 && WaitForUpdates(interrupted, 2), "a long training starts");
    kill(child, SIGINT);
    CheckGracefulStop(interrupted, FinishRunner(child, root / "signal-interrupt.txt"), "SIGINT");

    fs::path const terminated = MakeProject(root / "signal-terminate", 100.0);
    arguments.back() = terminated.string();
    child = StartRunner(arguments, root / "signal-terminate.txt");
    Check(child > 0 && WaitForUpdates(terminated, 2), "a second long training starts");
    kill(child, SIGTERM);
    CheckGracefulStop(terminated, FinishRunner(child, root / "signal-terminate.txt"), "SIGTERM");

    // Under the Studio's control channel the signal stops the run the same way.
    fs::path const supervised = MakeProject(root / "signal-supervised", 100.0);
    ppokit::ipc::Supervisor supervisor;
    std::function<void()> const tick = [&supervisor] { supervisor.Tick(); };
    arguments.back() = supervised.string();
    arguments.push_back("--control");
    arguments.push_back(supervisor.Endpoint());
    child = StartRunner(arguments, root / "signal-supervised.txt");
    Check(child > 0 && WaitForUpdates(supervised, 2, tick) && supervisor.Connected(), "a supervised training starts");
    kill(child, SIGINT);
    CheckGracefulStop(supervised, FinishRunner(child, root / "signal-supervised.txt", tick), "SIGINT under --control");
}

/**
 * @brief A signal received while the Studio pauses the run ends the pause: the run stops with
 *        a save, without waiting to be resumed.
 */
void SignalEndsAPause(fs::path const& root)
{
    fs::path const project = MakeProject(root / "signal-paused", 100.0);
    ppokit::ipc::Supervisor supervisor;
    std::function<void()> const tick = [&supervisor] { supervisor.Tick(); };
    pid_t const child = StartRunner({"train", "--updates", "100000", "--save-every", "100000", "--fresh", "--project",
            project.string(), "--control", supervisor.Endpoint()}, root / "signal-paused.txt");
    Check(child > 0 && WaitForUpdates(project, 2, tick), "a supervised training starts before its pause");
    supervisor.Request(ppokit::ipc::Command::Pause);
    Check(PollUntil(supervisor, [&] { return supervisor.LastState() == ppokit::ipc::State::Paused; },
              std::chrono::seconds(60)),
        "the run pauses");
    std::size_t const paused = JournaledUpdates(project);
    kill(child, SIGTERM);
    Outcome const stopped = FinishRunner(child, root / "signal-paused.txt", tick);
    Check(stopped.code == 0 && Contains(stopped.output, "Stopped on request at update "),
        "a signal stops a paused run without waiting for its resume: " + stopped.output);
    if (stopped.code != 0) return;
    std::uint64_t const saved = ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates;
    // The pause may hold the run during a collection: the update it then completes is saved too.
    Check(saved >= paused && saved <= paused + 1 && JournaledUpdates(project) == saved
            && ReadJson(project / "checkpoints" / "generation.json").at("update") == saved,
        "the paused run saves the generation of its last update before it stops");
    Outcome const resumed = Run("train --resume --updates 1 --project \"" + project.string() + "\"");
    Check(resumed.code == 0 && Contains(resumed.output, "Resuming from"),
        "train --resume continues from the update saved by the interrupted pause: " + resumed.output);
}

namespace {

/**
 * @brief Rollout, minibatch and epochs (the most training.json accepts) of an update of
 *        millions of optimizer steps: long enough for two signals to arrive during it.
 */
constexpr std::size_t LongUpdateRollout = 65536;

constexpr std::size_t LongUpdateMinibatch = 1;

constexpr std::size_t LongUpdateEpochs = 100;

/** @brief Time left to a run to do what it should not, or to a bench to go further than its copy: nothing fails when it is too short. */
constexpr std::chrono::milliseconds SignalSettle(300);

} // namespace

/**
 * @brief A second signal is not caught: it ends at once a run that has not reached its
 *        boundary (here, in the middle of a very long update).
 */
void SecondSignalEndsTheRun(fs::path const& root)
{
    fs::path const project = MakeProject(root / "signal-twice", 100.0);
    Json training = ReadJson(project / "training.json");
    training["ppo"]["rollout_steps"] = LongUpdateRollout;
    training["ppo"]["minibatch"] = LongUpdateMinibatch;
    training["ppo"]["epochs"] = LongUpdateEpochs;
    WriteJson(project / "training.json", training);
    // The first signal finds the training at the last step of its collection: it is in its loop, where it hears signals.
    std::ofstream(project / "hold-step.fixture") << LongUpdateRollout;
    pid_t const child = StartRunner({"train", "--updates", "100000", "--save-every", "100000", "--fresh", "--project",
            project.string()}, root / "signal-twice.txt");
    Check(child > 0 && WaitForFile(project / "held.txt"), "a training with a very long update starts");
    kill(child, SIGINT);
    bool answered = false;
    for (int poll = 0; poll < ChildPolls && !answered; ++poll)
    {
        answered = Contains(ReadText(root / "signal-twice.txt"), "Stopping after this update (Ctrl+C again to kill)");
        if (!answered) std::this_thread::sleep_for(ChildPoll);
    }
    std::ofstream(project / "release.txt") << "";
    Check(answered, "the first signal is answered at once, before the update in progress ends");
    // Time for a run that would stop there to do it.
    std::this_thread::sleep_for(SignalSettle);
    int code = 0;
    Check(!ChildEnded(child, code) && JournaledUpdates(project) == 0,
        "the first signal waits for the update in progress");
    kill(child, SIGINT);
    Outcome const ended = FinishRunner(child, root / "signal-twice.txt");
    Check(ended.code == -SIGINT && !Contains(ended.output, "Stopped on request"),
        "the second signal has its default action: the process ends without a save: " + ended.output);
}

namespace {

/** @brief Whether `temporary` holds the copy of a project that a bench made (ppokit-bench-*). */
bool HoldsBenchCopy(fs::path const& temporary)
{
    fs::directory_iterator const entries(temporary);
    return std::any_of(begin(entries), end(entries),
        [](fs::directory_entry const& entry) { return entry.path().filename().string().rfind("ppokit-bench-", 0) == 0; });
}

} // namespace

/** @brief Ctrl+C during a bench ends it at an update boundary and removes its copy of the project. */
void SignalEndsABenchWithoutLeftovers(fs::path const& root)
{
    fs::path const project = MakeProject(root / "bench-signal", 100.0);
    // Not the shared one: other tests run a bench at the same time.
    fs::path const temporary = root / "bench-temporary";
    fs::create_directories(temporary);
    fs::path const output = root / "bench-signal.txt";
    pid_t const child = StartRunner({"bench", "--updates", "100000", "--threads", "1", "--project", project.string()},
        output, temporary);
    bool started = false;
    for (int poll = 0; poll < ChildPolls && !started; ++poll)
    {
        started = HoldsBenchCopy(temporary);
        if (!started) std::this_thread::sleep_for(ChildPoll);
    }
    Check(child > 0 && started, "a long bench starts");
    std::this_thread::sleep_for(SignalSettle);
    kill(child, SIGINT);
    Outcome const stopped = FinishRunner(child, output);
    Check(stopped.code == 0 && Contains(stopped.output, "Bench stopped on request") && !HoldsBenchCopy(temporary),
        "Ctrl+C ends a bench and leaves no copy of the project in the temporary folder: " + stopped.output);
}

namespace {

/** @brief Episodes per seed and seeds of a campaign far longer than any test waits for. */
constexpr std::size_t EndlessCampaignEpisodes = 1000;

constexpr std::size_t EndlessCampaignSeeds = 100000;

/** @brief Interrupt the first evaluation step. The journal update precedes the checkpoint it evaluates. */
Outcome SignalDuringCampaign(fs::path const& project, std::vector<std::string> const& arguments, int signal)
{
    fs::path const hold = project / "hold-evaluation.fixture";
    fs::path const output = project / "interrupted.txt";
    WriteText(hold, "");
    pid_t const child = StartRunner(arguments, output);
    if (child <= 0) throw std::runtime_error("could not start the campaign in " + project.string());

    bool const evaluating = WaitForFile(project / "held.txt");
    bool const sent = kill(child, evaluating ? signal : SIGKILL) == 0;
    std::ofstream(project / "release.txt") << "";
    Outcome const stopped = FinishRunner(child, output);
    fs::remove(hold);
    if (!evaluating || !sent)
        throw std::runtime_error("could not interrupt the evaluation in " + project.string() + ": " + stopped.output);
    return stopped;
}

} // namespace

/**
 * @brief A stop signal during an evaluation campaign of a training is heard at the next step
 *        of the campaign, not after it; and a run asked to train --until-passed that is
 *        stopped before its suite passed does not exit 0 (success), at a campaign or at an
 *        update boundary.
 */
void SignalStopsACampaignAndIsNoSuccess(fs::path const& root)
{
    fs::path const project = MakeProject(root / "signal-campaign", 100.0);
    // A gate no run passes, played after every update.
    WriteSuite(project, "endless", ">= 2", 1, {}, false);
    Json suite = ReadJson(project / "eval" / "endless.json");
    suite["seeds"]["count"] = EndlessCampaignSeeds;
    suite["episodes"] = EndlessCampaignEpisodes;
    WriteJson(project / "eval" / "endless.json", suite);
    Outcome const stopped = SignalDuringCampaign(project,
        {"train", "--updates", "100000", "--fresh", "--until-passed", "endless", "--project", project.string()}, SIGTERM);
    Check(stopped.code == 3 && Contains(stopped.output, "Stopped on request during the evaluation at update 1")
            && Contains(stopped.output, "Suite 'endless' did not pass by update 1")
            && JournaledUpdates(project) == 1 && ReadJson(project / "checkpoints" / "generation.json").at("update") == 1,
        "a signal stops a campaign at its next step; the run is not reported as passed: " + stopped.output);

    // At an update boundary (the suite is not due): the same exit code.
    fs::path const boundary = MakeProject(root / "signal-until-passed", 100.0);
    WriteSuite(boundary, "late", ">= 2", 100000, {}, false);
    fs::path const boundaryOutput = root / "signal-until-passed.txt";
    pid_t const child = StartRunner({"train", "--updates", "100000", "--save-every", "100000", "--fresh", "--until-passed", "late",
            "--project", boundary.string()}, boundaryOutput);
    Check(child > 0 && WaitForUpdates(boundary, 2), "a training --until-passed starts");
    kill(child, SIGTERM);
    Outcome const atBoundary = FinishRunner(child, boundaryOutput);
    Check(atBoundary.code == 3 && Contains(atBoundary.output, "checkpoint saved.")
            && Contains(atBoundary.output, "Suite 'late' did not pass by update "),
        "SIGTERM before --until-passed is reached exits 3, not 0: " + atBoundary.output);
}

namespace {

/** @brief A campaign suite that lasts far longer than the test (`endless`), or its usual few episodes. */
void SetCampaignLength(fs::path const& project, bool endless)
{
    fs::path const file = project / "eval" / "campaign.json";
    Json suite = ReadJson(file);
    suite["seeds"]["count"] = endless ? EndlessCampaignSeeds : 3;
    suite["episodes"] = endless ? EndlessCampaignEpisodes : 2;
    WriteJson(file, suite);
}

/** @brief Trains to `update` with an endless campaign there, and interrupts that campaign with `signal`. */
void InterruptCampaign(fs::path const& project, std::uint64_t update, int signal)
{
    SetCampaignLength(project, true);
    SignalDuringCampaign(project, {"train", "--until-update", std::to_string(update), "--project", project.string()}, signal);
    SetCampaignLength(project, false);
    Json const generation = ReadJson(project / "checkpoints" / "generation.json");
    Check(JournaledUpdates(project) == update && generation.at("update") == update && JournaledCampaigns(project).empty()
            && generation.value("pending_campaigns", Json()) == Json::array({"campaign"}),
        "the update is saved and its campaign is not");
}

} // namespace

/**
 * @brief An evaluation shared with other computers catches a signal, to remove what it sent them: it then ends as an
 *        evaluation that catches none, and not with the exit code of a suite that passed.
 */
void SignalEndsASharedEvaluation(fs::path const& root)
{
    // Some builds leave out the work on several computers.
    if (!Contains(Run("--help").output, "ppokit-run computers")) return;
    fs::path const project = MakeProject(root / "signal-shared-evaluation", 100.0);
    Outcome const trained = Run("train --updates 1 --fresh --project \"" + project.string() + "\"");
    Check(trained.code == 0, "a policy to evaluate: " + trained.output);
    WriteSuite(project, "campaign", ">= 0", 1);
    SetCampaignLength(project, true);
    // Not the computers that the user of this one added.
    setenv("PPOKIT_COMPUTERS_DIR", (root / "no-computers").c_str(), 1);
    setenv("PPOKIT_COMPUTERS_LOOPBACK", std::to_string(20000 + 4 * (getpid() % 2500)).c_str(), 1);
    for (int const signal : {SIGINT, SIGTERM})
    {
        for (bool const shared : {false, true})
        {
            fs::remove(project / "held.txt");
            fs::remove(project / "release.txt");
            std::vector<std::string> arguments{"eval", "--suite", "campaign", "--project", project.string()};
            if (shared) arguments.push_back("--computers");
            Outcome const stopped = SignalDuringCampaign(project, arguments, signal);
            Check(stopped.code == -signal, std::string(shared ? "shared" : "alone") + ", an evaluation is ended by signal "
                    + std::to_string(signal) + ", not by exit code " + std::to_string(stopped.code) + ": " + stopped.output);
        }
    }
    unsetenv("PPOKIT_COMPUTERS_LOOPBACK");
    unsetenv("PPOKIT_COMPUTERS_DIR");
}

/**
 * @brief An evaluation that records a replay catches a signal, to remove its unfinished files: it then ends as one that catches
 *        none. The files of a killed one go with the next evaluation of the project, but never while their program records.
 */
void SignalEndsARecordingWithoutLeftovers(fs::path const& root)
{
    fs::path const project = MakeProject(root / "signal-recording", 100.0);
    std::string const at = " --project \"" + project.string() + "\"";
    Outcome const trained = Run("train --updates 1 --fresh" + at);
    WriteSuite(project, "campaign", ">= 0", 1000, {}, false);
    SetCampaignLength(project, true);
    auto const unfinished = [&project] {
        std::vector<std::string> names;
        for (fs::directory_entry const& entry : fs::directory_iterator(project / "checkpoints"))
            if (entry.path().filename().string().rfind(".stage-", 0) == 0) names.push_back(entry.path().filename().string());
        std::sort(names.begin(), names.end());
        return names;
    };
    std::vector<std::string> const recording{"eval", "--suite", "campaign", "--replay", "--xray", "--project", project.string()};
    std::vector<std::string> const files{".stage-evaluation_campaign.ppkr", ".stage-evaluation_campaign.xray"};
    auto const interrupt = [&](int signal) {
        fs::remove(project / "held.txt");
        fs::remove(project / "release.txt");
        return SignalDuringCampaign(project, recording, signal);
    };
    for (int const signal : {SIGINT, SIGTERM})
    {
        Outcome const stopped = interrupt(signal);
        Check(trained.code == 0 && stopped.code == -signal && unfinished().empty(),
            "a recording ended by signal " + std::to_string(signal) + " leaves no file, exit " + std::to_string(stopped.code) + ": " + stopped.output);
    }

    WriteSuite(project, "short", ">= 0", 1000, {}, false);
    Outcome const killed = interrupt(SIGKILL);
    Check(killed.code == -SIGKILL && unfinished() == files, "a killed recording leaves its files: " + killed.output);
    Outcome const next = Run("eval --suite short" + at);
    Check(next.code == 0 && unfinished().empty(), "which go with the next evaluation, of any suite: " + next.output);

    // The files of a program that still records are its own.
    fs::remove(project / "held.txt");
    fs::remove(project / "release.txt");
    fs::path const hold = project / "hold-evaluation.fixture";
    fs::path const output = root / "signal-recording.txt";
    WriteText(hold, "");
    pid_t const child = StartRunner(recording, output);
    bool const records = child > 0 && WaitForFile(project / "held.txt");
    fs::remove(hold);
    Outcome const beside = Run("eval --suite short" + at);
    Check(records && beside.code == 0 && unfinished() == files, "an evaluation leaves the files of a program that records: " + beside.output);
    kill(child, SIGTERM);
    WriteText(project / "release.txt", "");
    Check(FinishRunner(child, output).code == -SIGTERM && unfinished().empty(), "and that program removes them");
}

/**
 * @brief A campaign interrupted after its update was saved is played by the next training,
 *        once, even when no update is left to train; so is the promotion it decides.
 */
void InterruptedCampaignIsPlayedByTheResume(fs::path const& root)
{
    for (int const signal : {SIGTERM, SIGKILL})
    {
        std::string const name = "signal " + std::to_string(signal);
        fs::path const project = MakeProject(root / ("interrupted-campaign-" + std::to_string(signal)), 100.0);
        std::string const at = " --until-update 2 --project \"" + project.string() + "\"";
        WriteSuite(project, "campaign", ">= 0", 2);
        InterruptCampaign(project, 2, signal);
        Outcome const resumed = Run("train" + at);
        fs::path const best = project / "checkpoints" / "best" / "campaign.json";
        Check(resumed.code == 0 && Contains(resumed.output, "evaluation 'campaign' at update 2") && fs::exists(best)
                && ReadJson(best).at("update") == 2,
            name + ": the final policy is evaluated and becomes the BEST: " + resumed.output);
        Outcome const again = Run("train" + at);
        Check(again.code == 0 && JournaledCampaigns(project) == std::vector<std::string>{"campaign@2"},
            name + ": the campaign is played once: " + again.output);
    }

    // The promotion of a curriculum on evaluations: a campaign counted twice would pass two stages.
    fs::path const staged = MakeProject(root / "interrupted-promotion", 100.0);
    std::string const at = " --until-update 1 --project \"" + staged.string() + "\"";
    WriteSuite(staged, "campaign", ">= 0", 1);
    Json stages = Json::array();
    for (char const* const stage : {"first", "second", "third"})
        stages.push_back({{"name", stage}, {"payload", Json::object()}, {"promotion", {{"source", "evaluation"},
            {"suite", "campaign"}, {"metric", "reached.rate"}, {"threshold", 0.0}}}});
    WriteCurriculum(staged, stages);
    InterruptCampaign(staged, 1, SIGKILL);
    Check(PublishedCurriculum(staged).at("stage") == "first", "the interrupted campaign promotes nothing");
    Outcome const resumed = Run("train" + at);
    Check(resumed.code == 0 && PublishedCurriculum(staged).at("stage") == "second",
        "the resume plays the campaign and its promotion: " + resumed.output);
    Outcome const again = Run("train" + at);
    Check(again.code == 0 && PublishedCurriculum(staged).at("stage") == "second"
            && JournaledCampaigns(staged) == std::vector<std::string>{"campaign@1"},
        "and never a second time: " + again.output);
}

/** @brief A stop heard before the campaigns of an update leaves them to the next training. */
void StoppedUpdateKeepsItsCampaign(fs::path const& root)
{
    fs::path const project = MakeProject(root / "stopped-campaign", 100.0);
    WriteSuite(project, "campaign", ">= 0", 1);
    fs::path const output = root / "stopped-campaign.txt";
    pid_t const child = StartRunner({"train", "--updates", "100000", "--fresh", "--project", project.string()}, output);
    Check(child > 0 && WaitForUpdates(project, 2), "a training with a campaign at each update starts");
    kill(child, SIGTERM);
    Outcome const stopped = FinishRunner(child, output);
    std::uint64_t const saved = ReadJson(project / "checkpoints" / "generation.json").at("update").get<std::uint64_t>();
    Outcome const resumed = Run("train --until-update " + std::to_string(saved) + " --project \"" + project.string() + "\"");
    std::vector<std::string> expected;
    for (std::uint64_t update = 1; update <= saved; ++update) expected.push_back("campaign@" + std::to_string(update));
    Check(stopped.code == 0 && resumed.code == 0 && JournaledCampaigns(project) == expected,
        "every update has its campaign, once: " + stopped.output.substr(stopped.output.size() / 2) + resumed.output);
}

/** @brief A stop that comes while the next update is collected leaves its campaign to the next run. */
void StoppedCollectionLeavesItsCampaign(fs::path const& root)
{
    fs::path const project = MakeProject(root / "stopped-collection", 100.0);
    WriteSuite(project, "campaign", ">= 0", 1);
    // The training waits in the middle of its second collection, once the first campaign is played.
    auto const rollout = ReadJson(project / "training.json").at("ppo").at("rollout_steps").get<std::uint64_t>();
    std::ofstream(project / "hold-step.fixture") << rollout + rollout / 2;
    fs::path const output = root / "stopped-collection.txt";
    pid_t const child = StartRunner({"train", "--updates", "100000", "--fresh", "--project", project.string()}, output);
    for (int poll = 0; poll < ChildPolls && child > 0 && !fs::exists(project / "held.txt"); ++poll)
        std::this_thread::sleep_for(ChildPoll);
    Check(JournaledCampaigns(project) == std::vector<std::string>{"campaign@1"}, "the first update has its campaign");
    kill(child, SIGTERM);
    std::ofstream(project / "release.txt") << "";
    Outcome const stopped = FinishRunner(child, output);
    Json const generation = ReadJson(project / "checkpoints" / "generation.json");
    Check(stopped.code == 0 && generation.at("update") == 2
            && generation.value("pending_campaigns", Json()) == Json::array({"campaign"}),
        "the checkpoint of the stop names the campaign it still waits for: " + generation.dump() + stopped.output);
}

/**
 * @brief The status the Studio reads says where the curriculum stands from the start of the
 *        run and at each stage it reaches, without waiting for a checkpoint.
 */
void CurriculumStatusFollowsTheRun(fs::path const& root)
{
    fs::path const project = MakeProject(root / "status-follows", 100.0);
    WriteJson(project / "curriculum.json", Json{{"schema", "ppokit.curriculum/1"}, {"id", "status"},
        {"stages", Json::array({{{"name", "first"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 2}}}},
            {{"name", "second"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 1000000}}}}})}});
    Json manifest = ReadJson(project / "project.json");
    manifest["externalCurriculum"] = "curriculum.json";
    manifest["externalCurriculumProgress"] = "checkpoints/curriculum-status.json";
    WriteJson(project / "project.json", manifest);
    fs::path const status = project / "checkpoints" / "curriculum-status.json";
    fs::path const output = root / "status-follows.txt";
    // No checkpoint before the stop: --save-every is far beyond what the run reaches.
    pid_t const child = StartRunner({"train", "--updates", "1000000", "--save-every", "1000000", "--fresh", "--project",
            project.string()}, output);
    bool const started = child > 0 && WaitForUpdates(project, 1);
    bool const atStart = fs::exists(status);
    bool const reached = WaitForUpdates(project, 3) && WaitForFile(status);
    // The status of the second stage is written right after the update that passes the first.
    bool second = false;
    for (int poll = 0; poll < ChildPolls && reached && !second; ++poll)
    {
        std::ifstream stream(status);
        Json const read = Json::parse(stream, nullptr, false);
        second = read.is_object() && read.value("stage", "") == "second" && read.value("index", 0) == 1;
        if (!second) std::this_thread::sleep_for(ChildPoll);
    }
    bool const unsaved = !fs::exists(project / "checkpoints" / "generation.json");
    kill(child, SIGTERM);
    Outcome const stopped = FinishRunner(child, output);
    Check(started && atStart, "the status of the curriculum exists from the first update, before any checkpoint");
    Check(second && unsaved, "a stage reached between two checkpoints is in the status at once: " + stopped.output);
    Check(stopped.code == 0, "the run stops as asked: " + stopped.output);
}

#endif

} // namespace run_tests
