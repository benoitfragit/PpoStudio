// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/editor/console_lines.cpp
 * @brief Sorting of the console lines by the words they use.
 */
#include "ppokit/editor/console_lines.hpp"

#include <algorithm>
#include <cctype>

namespace ppokit::editor {
namespace {

bool SameLetter(char first, char second) noexcept
{
    return std::tolower(static_cast<unsigned char>(first)) == std::tolower(static_cast<unsigned char>(second));
}

bool StartsWith(std::string_view line, std::string_view start) noexcept
{
    return line.substr(0, start.size()) == start;
}

/** @brief True when the studio's end-of-program line reports a failure: "< exit code 3". */
bool FailedExit(std::string_view line) noexcept
{
    constexpr std::string_view start = "< exit code ";
    return StartsWith(line, start) && line.substr(start.size()) != "0";
}

/** @brief True for the lines of a result table, which name failures without reporting one. */
bool ExplainsFailures(std::string_view line) noexcept
{
    return line.find("seeds failed  ") != std::string_view::npos || line.find("fewer failed seeds first") != std::string_view::npos
        || line.find("a failed seed is worse than") != std::string_view::npos
        || line.find("never passed or failed is worse than") != std::string_view::npos;
}

} // namespace

bool ConsoleLineContains(std::string_view line, std::string_view search) noexcept
{
    return std::search(line.begin(), line.end(), search.begin(), search.end(), SameLetter) != line.end();
}

ConsoleLine ClassifyConsoleLine(std::string_view line) noexcept
{
    ConsoleLine sorted;
    sorted.command = StartsWith(line, "> ") || StartsWith(line, "< ");
    // "BEST" in capitals is the name of the kept policy; "best" in a sentence is not.
    sorted.evaluation = ConsoleLineContains(line, "evaluation") || line.find("BEST") != std::string_view::npos;
    // The studio prefixes what it reports itself with "! "; programs say it in words.
    sorted.warning = StartsWith(line, "! ") || FailedExit(line) || ConsoleLineContains(line, "warning")
        || ConsoleLineContains(line, "error") || ConsoleLineContains(line, "refused")
        || (ConsoleLineContains(line, "failed") && !ExplainsFailures(line));
    bool const passed = ConsoleLineContains(line, "passed") && !ConsoleLineContains(line, "not passed");
    sorted.good = !sorted.warning && (line.find("new BEST") != std::string_view::npos || (sorted.evaluation && passed));
    return sorted;
}

} // namespace ppokit::editor
