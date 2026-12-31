// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/program_failure_tests.cpp
 * @brief Why a program failed, in plain words: read from the last refusal ppokit-run wrote and
 *        from the exit code, never guessed. The lines are those ppokit-run really writes
 *        (tests/integration/ppokit_run/command_line.cpp holds it to them).
 */
#include "ppokit/editor/program_failure.hpp"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace {

using ppokit::editor::ExplainFailure;
using ppokit::editor::FailureCause;
using ppokit::editor::ProgramFailure;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

/** @brief The project of the lines below, as the studio gives it to ppokit-run. */
std::filesystem::path const Root = "/home/me/PPOStudio/pong";

/** @brief A run of ppokit-run that ended on `refusal`, after its command line and some output. */
std::vector<std::string> RunEndedOn(std::string const& refusal)
{
    return {"> /opt/ppostudio/bin/ppokit-run eval --project /home/me/PPOStudio/pong", "Environment /home/me/PPOStudio/pong/pong.so",
        "ppokit-run: " + refusal, "< exit code 1"};
}

void RefusalsABeginnerMeets()
{
    ProgramFailure const untrained =
        ExplainFailure("Evaluate", 1, RunEndedOn("no policy at /home/me/PPOStudio/pong/checkpoints/policy.ppokit"), Root);
    Check(untrained.cause == FailureCause::NoPolicy && untrained.detail == "checkpoints/policy.ppokit"
            && untrained.text == "No agent file at checkpoints/policy.ppokit. Choose another one in Launch settings.",
        "no policy: the file is named from the project folder, with where another one is chosen: " + untrained.text);

    ProgramFailure const best =
        ExplainFailure("Play", 1, RunEndedOn("no BEST policy yet in /home/me/PPOStudio/pong/checkpoints/best"), Root);
    Check(best.cause == FailureCause::NoBest && best.detail.empty() && best.text == "No BEST agent yet.",
        "no BEST for any suite: " + best.text);
    ProgramFailure const suiteBest = ExplainFailure("Evaluate", 1,
        RunEndedOn("no BEST policy yet in /home/me/PPOStudio/pong/checkpoints/best for suite 'pong_confirmation'"), Root);
    Check(suiteBest.cause == FailureCause::NoBest && suiteBest.detail == "pong_confirmation"
            && suiteBest.text == "No BEST agent yet for 'pong_confirmation'.",
        "no BEST for the suite ppokit-run names: " + suiteBest.text);

    std::string const lock = "cannot acquire training writer lock in /home/me/PPOStudio/pong/checkpoints: another process holds it";
    ProgramFailure const held = ExplainFailure("Train", 1, RunEndedOn(lock), Root);
    Check(held.cause == FailureCause::AlreadyTraining
            && held.text == "This project is busy in another window or a terminal: wait for it to end, or stop it there.",
        "a training or a timeline build holds the project: " + held.text);
    ProgramFailure const timeline = ExplainFailure("The timeline build", 1,
        RunEndedOn("a training run holds this project (" + lock + "): it thins the learning history while it trains. "
                   "Build the timeline once it has stopped"), Root);
    Check(timeline.cause == FailureCause::AlreadyTraining && timeline.text == held.text,
        "a timeline refused by a training says the same: " + timeline.text);

    ProgramFailure const broken = ExplainFailure("Train", 1,
        RunEndedOn("training.json: invalid JSON: [json.exception.parse_error.101] parse error at line 3, column 12: syntax "
                   "error while parsing object key - unexpected ','; expected string literal"), Root);
    Check(broken.cause == FailureCause::UnreadableFile && broken.detail == "training.json"
            && broken.text == "Nothing was started: training.json cannot be read, line 3. Fix the file, then press Train.",
        "a file that is not JSON: its name, its line and what to do, in one line: " + broken.text);
    // The way out is a button of the studio: the options of the command line are left out.
    ProgramFailure const changed = ExplainFailure("Train", 1,
        RunEndedOn("the task changed: start from scratch (--fresh)"), Root);
    Check(changed.cause == FailureCause::NeedsFreshStart && changed.text == "Train failed: the task changed: start from scratch.",
        "a training that cannot go on says to start from scratch: " + changed.text);
    ProgramFailure const unticked = ExplainFailure("Train", 2,
        RunEndedOn("this agent trains with self-play: turn it on (--competition FILE) or start from scratch (--fresh)"), Root);
    Check(unticked.cause == FailureCause::NeedsFreshStart
            && unticked.text == "Train failed: this agent trains with self-play: turn it on or start from scratch.",
        "without any option: " + unticked.text);

    // What is not the name of a button is not pressed.
    ProgramFailure const built = ExplainFailure("The timeline build", 1,
        RunEndedOn("eval/smoke.json: invalid JSON: [json.exception.parse_error.101] parse error at line 1, column 13: x"), Root);
    Check(built.text == "Nothing was started: eval/smoke.json cannot be read, line 1. Fix the file, then try again.",
        "a broken file refused to another program than a button of the top bar: " + built.text);
    ProgramFailure const noLine = ExplainFailure("Play", 1, RunEndedOn("task.json: invalid JSON: empty file"), Root);
    Check(noLine.text == "Nothing was started: task.json cannot be read. Fix the file, then press Play.",
        "a reason that names no line: " + noLine.text);
}

void OtherRefusalsAreTheProgramsOwnWords()
{
    ProgramFailure const library = ExplainFailure("Train", 1,
        RunEndedOn("environment library 'pong_environment' not found in the project folder nor among the libraries of the build"),
        Root);
    Check(library.cause == FailureCause::Refused
            && library.text == "Train failed: environment library 'pong_environment' not found in the project folder nor "
                               "among the libraries of the build.",
        "another refusal is quoted as ppokit-run wrote it: " + library.text);

    // A mistake of the command line ends on the pointer to the help: the refusal is the line before.
    std::vector<std::string> usage = RunEndedOn("suite 'pong_confirmation' does not run during training: give it "
                                                "\"during_training\": {\"every_updates\": N}");
    usage.insert(usage.end() - 1, "Every command and option: ppokit-run --help");
    ProgramFailure const refused = ExplainFailure("Train", 2, usage, Root);
    Check(refused.cause == FailureCause::Refused && refused.text.find("Train failed: suite 'pong_confirmation' does not run") == 0
            && refused.text.find("--help") == std::string::npos,
        "the refusal is the last line ppokit-run signed: " + refused.text);

    ProgramFailure const paths = ExplainFailure("Play", 1,
        RunEndedOn("resolved policy SHA-256 mismatch at /home/me/PPOStudio/pong/checkpoints/policy.ppokit"), Root);
    Check(paths.text == "Play failed: resolved policy SHA-256 mismatch at checkpoints/policy.ppokit.",
        "the folder of the project is not repeated: " + paths.text);

    ProgramFailure const silent = ExplainFailure("Train", 7, {"> ./my_trainer", "starting", "< exit code 7"}, Root);
    Check(silent.cause == FailureCause::Unknown && silent.text == "Train ended with exit code 7: see the Console.",
        "a program that says nothing leaves its exit code: " + silent.text);
    Check(ExplainFailure("Train", 1, {}, {}).cause == FailureCause::Unknown, "no line and no folder: still an answer");
}

void EndedFromOutside()
{
    using ppokit::editor::EndedByItself;
    using ppokit::editor::ExitCodes;
    Check(EndedByItself(0) && EndedByItself(3) && EndedByItself(128) && !EndedByItself(128 + 9) && !EndedByItself(-1073741819)
            && !EndedByItself(-1),
        "a program ends by itself with a code from 0 to 128: above or below, the system ended it");
    // A signal says more than a line written before it: the program did not end by itself.
    ProgramFailure const killed = ExplainFailure("Train", 128 + 9, RunEndedOn("a line of before"), Root, ExitCodes::Posix);
    Check(killed.cause == FailureCause::Killed && killed.text == "Train was killed from outside (often a lack of memory).",
        "SIGKILL: killed from outside, with the usual reason: " + killed.text);
    Check(ExplainFailure("Play", 128 + 15, {}, Root, ExitCodes::Posix).cause == FailureCause::Killed, "SIGTERM too");
    ProgramFailure const crashed = ExplainFailure("Play", 128 + 11, {}, Root, ExitCodes::Posix);
    Check(crashed.cause == FailureCause::Crashed && crashed.text == "Play crashed: see the Console.",
        "a segmentation fault is a crash: " + crashed.text);
    Check(ExplainFailure("Play", 128, {}, Root, ExitCodes::Posix).cause == FailureCause::Unknown
            && ExplainFailure("Play", 255, {}, Root, ExitCodes::Posix).cause == FailureCause::Unknown
            && ExplainFailure("Play", -1, {}, Root, ExitCodes::Posix).cause == FailureCause::Unknown,
        "an exit code that is no signal is not read as one");
    // Windows gives the code of the fault itself (0xC0000005 is an access violation), negative as an int.
    ProgramFailure const fault = ExplainFailure("Train", -1073741819, RunEndedOn("a line of before"), Root, ExitCodes::Windows);
    Check(fault.cause == FailureCause::Crashed && fault.text == "Train crashed: see the Console.",
        "a crash on Windows is called a crash, not an exit code: " + fault.text);
    Check(ExplainFailure("Train", 1, {}, Root, ExitCodes::Windows).cause == FailureCause::Unknown
            && ExplainFailure("Train", 128 + 9, {}, Root, ExitCodes::Windows).cause == FailureCause::Crashed,
        "on Windows a code from 0 to 128 is the program's own, and nothing is called a signal");
    Check(ExplainFailure("Train", 128 + 9, {}, Root).cause
            == ExplainFailure("Train", 128 + 9, {}, Root, ppokit::editor::HostExitCodes).cause,
        "without a system named, the codes are read as those of this one");
}

void ReasonsWithoutTheLibraryCode()
{
    Check(ppokit::editor::PlainReason("task.json: invalid JSON: [json.exception.parse_error.101] parse error at line 1")
            == "task.json: invalid JSON: parse error at line 1",
        "the code of the JSON library is left out");
    Check(ppokit::editor::PlainReason("ppo.epocs: unknown PPO parameter") == "ppo.epocs: unknown PPO parameter",
        "a reason without such a code is kept whole");
}

/** @brief A status line says where a file is wrong in two words; the page shows the whole reason. */
void TheLineOfAReason()
{
    using ppokit::editor::LineOfReason;
    Check(LineOfReason("invalid JSON: parse error at line 36, column 3: syntax error while parsing object key") == "line 36",
        "the line the JSON reader names: " + LineOfReason("invalid JSON: parse error at line 36, column 3: syntax error"));
    Check(LineOfReason("parse error at line 7") == "line 7", "a line that ends the reason");
    Check(LineOfReason("duplicate stage 'pair'").empty() && LineOfReason("stopped at line x").empty() && LineOfReason("").empty(),
        "a reason that names no line gives none");
}

} // namespace

int main()
{
    RefusalsABeginnerMeets();
    OtherRefusalsAreTheProgramsOwnWords();
    EndedFromOutside();
    ReasonsWithoutTheLibraryCode();
    TheLineOfAReason();
    if (failures != 0)
    {
        std::cerr << failures << " program failure check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "program failure checks passed\n";
    return EXIT_SUCCESS;
}
