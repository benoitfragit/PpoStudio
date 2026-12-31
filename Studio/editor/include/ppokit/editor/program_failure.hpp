// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/editor/program_failure.hpp
 * @brief Why a program the studio started ended with a failure, in plain words.
 * @details An exit code says nothing to a beginner. ppokit-run says why it refuses on its last
 * line that starts with "ppokit-run: "; a program the system ended leaves it in its exit code:
 * the number of its signal on POSIX (128 + N, as a shell reports it), the code of its fault on
 * Windows (0xC0000005, negative as an int). ExplainFailure reads both and returns the cause,
 * with a sentence for the status line: the refusals a beginner meets (no trained agent, no
 * BEST, a project held by another program, a file that does not read) in the studio's words,
 * any other one as ppokit-run wrote it, without the folder of the project nor the internal
 * code of the JSON reader. Nothing is guessed: without such a line and without such a code,
 * the sentence is the exit code and "see the Console". No GUI.
 *
 * @code
 * ProgramFailure const failure = ExplainFailure("Evaluate", 1, lines, project.root);
 * // failure.cause == FailureCause::NoPolicy, failure.detail == "checkpoints/policy.ppokit"
 * @endcode
 */
#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace ppokit::editor {

/** @brief What made a program end with a failure. */
enum class FailureCause
{
    /** @brief Nothing says why: the sentence gives the exit code. */
    Unknown,
    /** @brief ppokit-run found no policy file to evaluate or play; `detail` is the file. */
    NoPolicy,
    /** @brief BEST was asked and no suite promoted one; `detail` is the suite when ppokit-run names it. */
    NoBest,
    /** @brief Another program holds the project (the writer lock of its checkpoints): a training, a timeline build. */
    AlreadyTraining,
    /** @brief A file of the project is not valid JSON; `detail` is its name. */
    UnreadableFile,
    /** @brief What the agent was trained with has changed: only a training from scratch can go on. */
    NeedsFreshStart,
    /** @brief Ended from outside: SIGKILL (as for a lack of memory), SIGTERM, SIGINT or SIGHUP. */
    Killed,
    /** @brief Ended on a fault of its own: any other signal (a segmentation fault, an abort), a fault code on Windows. */
    Crashed,
    /** @brief Another refusal of ppokit-run: the sentence is its own. */
    Refused,
};

/** @brief The cause of a failure and the sentence that says it. */
struct ProgramFailure final
{
    FailureCause cause = FailureCause::Unknown;
    /** @brief The file or the suite the cause is about; empty when it has none. */
    std::string detail;
    /** @brief One or two sentences for a status line: what happened, then what to do when that is known. */
    std::string text;
};

/** @brief The last refusal ppokit-run wrote, without its name; empty when it wrote none. */
std::string LastRefusal(std::vector<std::string> const& lines);

/**
 * @brief The reason a file reader gave, without the internal code of the JSON library
 *        ("[json.exception.parse_error.101] "): what remains says where the file is wrong.
 */
std::string PlainReason(std::string const& error);

/**
 * @brief Where a file is wrong, in two words, for a status line: "line 36" from "parse error
 *        at line 36, column 3: ...".
 * @return Empty when the reason names no line.
 */
std::string LineOfReason(std::string const& reason);

/**
 * @brief True for the exit code of a program that ended by itself, with or without an error
 *        (0 to 128; ppokit-run itself ends with 0 to 3). Above, or below 0, the system ended
 *        it: a signal on POSIX (editor::Process gives 128 + its number, 137 for a process
 *        killed for lack of memory), a crash on Windows (an NTSTATUS code such as 0xC0000005,
 *        negative as an int). The one rule of the Studio and of ppokit-run (sweep, tune).
 */
bool EndedByItself(int exitCode) noexcept;

/** @brief The system whose exit codes are read. */
enum class ExitCodes
{
    /** @brief 128 + N for a program ended by signal N. */
    Posix,
    /** @brief The code of the fault for a program that crashed; nothing tells a program ended from outside. */
    Windows,
};

/** @brief The exit codes of the system this program runs on. */
#if defined(_WIN32)
inline constexpr ExitCodes HostExitCodes = ExitCodes::Windows;
#else
inline constexpr ExitCodes HostExitCodes = ExitCodes::Posix;
#endif

/**
 * @brief Explains a program that ended with a failure.
 * @param what The program, as the status names it: one word for a button of the top bar
 *        ("Train", "Play"), which the sentence may then tell to press, else what it is
 *        ("The timeline build").
 * @param code Its exit code (not 0).
 * @param lines What it wrote, in order.
 * @param root Folder of the project: paths in it are shown from there.
 * @param codes The system the program ran on.
 */
ProgramFailure ExplainFailure(std::string const& what, int code, std::vector<std::string> const& lines,
    std::filesystem::path const& root, ExitCodes codes = HostExitCodes);

} // namespace ppokit::editor
