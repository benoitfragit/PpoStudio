// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/editor/program_failure.cpp
 * @brief Reads why a program failed from its last refusal and its exit code (documented in the header).
 */
#include "ppokit/editor/program_failure.hpp"

#include <cstddef>
#include <string_view>

namespace ppokit::editor {
namespace {

/** @brief ppokit-run starts the line of a refusal with its name. */
constexpr std::string_view RunnerPrefix = "ppokit-run: ";
/** @brief The refusals of ppokit-run said here in other words; tests/integration/ppokit_run/command_line.cpp holds it to them. */
constexpr std::string_view NoPolicyRefusal = "no policy at ";
constexpr std::string_view NoBestRefusal = "no BEST policy yet in ";
constexpr std::string_view BestSuiteStart = " for suite '";
constexpr std::string_view LockHeldRefusal = "cannot acquire training writer lock in ";
constexpr std::string_view InvalidJsonRefusal = ": invalid JSON: ";
/** @brief How a refusal ends when only a new agent can be trained; tests/competition.py holds ppokit-run to it. */
constexpr std::string_view FreshStartAdvice = "start from scratch (--fresh)";
/** @brief What the JSON library writes before its message. */
constexpr std::string_view JsonCodeStart = "[json.exception.";
constexpr std::string_view JsonCodeEnd = "] ";

/** @brief Largest exit code of a program that ended by itself (EndedByItself). */
constexpr int LargestOwnExitCode = 128;
/** @brief A program ended by signal N exits with 128 + N (editor::Process, as a shell does); N is at most 64. */
constexpr int LastSignal = 64;
/** @brief The signals that end a program from outside, by their POSIX numbers: SIGHUP, SIGINT, SIGKILL, SIGTERM. */
constexpr int OutsideSignals[] = {1, 2, 9, 15};

bool StartsWith(std::string_view text, std::string_view prefix) noexcept
{
    return text.substr(0, prefix.size()) == prefix;
}

void ReplaceAll(std::string& text, std::string const& part, std::string_view replacement)
{
    if (part.empty())
    {
        return;
    }
    for (std::size_t found = text.find(part); found != std::string::npos; found = text.find(part, found + replacement.size()))
    {
        text.replace(found, part.size(), replacement);
    }
}

/** @brief `text` with the paths of the project shown from its folder: "checkpoints/policy.ppokit". */
std::string FromProject(std::string text, std::filesystem::path const& root)
{
    if (root.empty())
    {
        return text;
    }
    // The program writes the folder as it was given, with the separators of the system or with slashes.
    for (std::string const& folder : {root.u8string(), root.generic_u8string()})
    {
        ReplaceAll(text, folder + '/', "");
        ReplaceAll(text, folder + '\\', "");
    }
    return text;
}

/** @brief `text` without its options of the command line: "start from scratch (--fresh)" gives "start from scratch". */
std::string WithoutOptions(std::string text)
{
    for (std::size_t option = text.find(" (--"); option != std::string::npos; option = text.find(" (--", option))
    {
        std::size_t const end = text.find(')', option);
        if (end == std::string::npos) break;
        text.erase(option, end + 1 - option);
    }
    return text;
}

/** @brief `sentence` ended by a period, unless it already ends a sentence. */
std::string Ended(std::string sentence)
{
    if (!sentence.empty() && std::string_view(".!?").find(sentence.back()) == std::string_view::npos)
    {
        sentence += '.';
    }
    return sentence;
}

/** @brief The signal a POSIX exit code stands for; 0 when the program ended by itself, or with a code that is no signal. */
int SignalOf(int code) noexcept
{
    return code > LargestOwnExitCode && code <= LargestOwnExitCode + LastSignal ? code - LargestOwnExitCode : 0;
}

/** @brief Whether `what` is the name of a button of the top bar ("Train"), which a sentence may tell to press. */
bool IsButton(std::string const& what) noexcept
{
    return !what.empty() && what.find(' ') == std::string::npos;
}

} // namespace

std::string LastRefusal(std::vector<std::string> const& lines)
{
    for (std::size_t line = lines.size(); line-- > 0;)
    {
        if (StartsWith(lines[line], RunnerPrefix))
        {
            return lines[line].substr(RunnerPrefix.size());
        }
    }
    return {};
}

std::string PlainReason(std::string const& error)
{
    std::size_t const start = error.find(JsonCodeStart);
    std::size_t const end = start == std::string::npos ? std::string::npos : error.find(JsonCodeEnd, start);
    if (end == std::string::npos)
    {
        return error;
    }
    return error.substr(0, start) + error.substr(end + JsonCodeEnd.size());
}

std::string LineOfReason(std::string const& reason)
{
    constexpr std::string_view Marker = "at line ";
    std::size_t const found = reason.find(Marker);
    if (found == std::string::npos)
    {
        return {};
    }
    std::size_t const start = found + Marker.size();
    std::size_t const end = reason.find_first_not_of("0123456789", start);
    std::string const number = reason.substr(start, end == std::string::npos ? std::string::npos : end - start);
    return number.empty() ? std::string() : "line " + number;
}

bool EndedByItself(int exitCode) noexcept
{
    return exitCode >= 0 && exitCode <= LargestOwnExitCode;
}

ProgramFailure ExplainFailure(std::string const& what, int code, std::vector<std::string> const& lines,
    std::filesystem::path const& root, ExitCodes codes)
{
    if (!EndedByItself(code))
    {
        // The system ended it: that says more than a line written before.
        int const signal = codes == ExitCodes::Posix ? SignalOf(code) : 0;
        for (int const outside : OutsideSignals)
        {
            if (signal == outside)
            {
                return {FailureCause::Killed, {}, what + " was killed from outside (often a lack of memory)."};
            }
        }
        // On Windows every such code is the one of a fault (0xC0000005); on POSIX, any other signal.
        if (signal != 0 || codes == ExitCodes::Windows)
        {
            return {FailureCause::Crashed, {}, what + " crashed: see the Console."};
        }
    }
    std::string const refusal = FromProject(LastRefusal(lines), root);
    if (refusal.empty())
    {
        return {FailureCause::Unknown, {}, what + " ended with exit code " + std::to_string(code) + ": see the Console."};
    }
    if (StartsWith(refusal, NoPolicyRefusal))
    {
        std::string const file = refusal.substr(NoPolicyRefusal.size());
        return {FailureCause::NoPolicy, file, "No agent file at " + Ended(file) + " Choose another one in Launch settings."};
    }
    if (StartsWith(refusal, NoBestRefusal))
    {
        std::string suite;
        std::size_t const named = refusal.rfind(BestSuiteStart);
        if (named != std::string::npos && refusal.back() == '\'')
        {
            suite = refusal.substr(named + BestSuiteStart.size(), refusal.size() - named - BestSuiteStart.size() - 1);
        }
        return {FailureCause::NoBest, suite, "No BEST agent yet" + (suite.empty() ? std::string() : " for '" + suite + "'") + "."};
    }
    // The lock is held by a training or by a timeline build, and a timeline quotes it inside its own refusal.
    if (refusal.find(LockHeldRefusal) != std::string::npos)
    {
        return {FailureCause::AlreadyTraining, {},
            "This project is busy in another window or a terminal: wait for it to end, or stop it there."};
    }
    if (std::size_t const invalid = refusal.find(InvalidJsonRefusal); invalid != std::string::npos)
    {
        // One line, the same for every file of the project: its page keeps the whole reason.
        std::string const file = refusal.substr(0, invalid);
        std::string const line = LineOfReason(refusal.substr(invalid + InvalidJsonRefusal.size()));
        return {FailureCause::UnreadableFile, file,
            "Nothing was started: " + file + " cannot be read" + (line.empty() ? std::string() : ", " + line)
                + ". Fix the file, then " + (IsButton(what) ? "press " + what : std::string("try again")) + "."};
    }
    if (refusal.size() >= FreshStartAdvice.size()
        && refusal.compare(refusal.size() - FreshStartAdvice.size(), FreshStartAdvice.size(), FreshStartAdvice) == 0)
    {
        return {FailureCause::NeedsFreshStart, {}, what + " failed: " + Ended(WithoutOptions(refusal))};
    }
    return {FailureCause::Refused, {}, what + " failed: " + Ended(PlainReason(refusal))};
}

} // namespace ppokit::editor
