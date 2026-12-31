// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Sorting of the console lines: evaluations, warnings, good news, the studio's own
 *        lines, and the search.
 */
#include "ppokit/editor/console_lines.hpp"
#include "ppokit/editor/text_match.hpp"

#include <iostream>
#include <string>
#include <vector>

namespace {

using ppokit::editor::ClassifyConsoleLine;
using ppokit::editor::ConsoleLine;
using ppokit::editor::ContainsIgnoringCase;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

void Sorting()
{
    // The lines ppokit-run writes for a campaign (PrintCampaign) and for the BEST.
    ConsoleLine const promoted = ClassifyConsoleLine(
        "evaluation 'validation' at update 4200: 20 episodes, passed, new BEST  [stopped.rate 0.95 ok]");
    Check(promoted.evaluation && promoted.good && !promoted.warning && !promoted.command,
        "a campaign that passed and promoted its policy is an evaluation and good news");
    ConsoleLine const passed = ClassifyConsoleLine("evaluation 'validation': 20 episodes, passed  [stopped.rate 0.93 ok]");
    Check(passed.evaluation && passed.good, "a campaign that passed is good news");
    ConsoleLine const missed = ClassifyConsoleLine(
        "evaluation 'validation' at update 4000: 20 episodes, not passed  [stopped.rate 0.89 not met]");
    Check(missed.evaluation && !missed.good && !missed.warning,
        "a campaign that did not pass is an evaluation, neither good news nor a warning");
    ConsoleLine const best = ClassifyConsoleLine("BEST of 'validation': update 4200.");
    Check(best.evaluation && !best.good, "the line that names the BEST is about evaluations");
    Check(!ClassifyConsoleLine("the best return so far is 12").evaluation, "\"best\" in a sentence is not the BEST policy");

    ConsoleLine const update = ClassifyConsoleLine("update 4210  return 29.1  kl 0.009  entropy -3.14");
    Check(!update.evaluation && !update.warning && !update.good && !update.command, "an update line is a plain line");

    Check(ClassifyConsoleLine("Warning: the rollout was truncated").warning, "a warning is one, whatever its case");
    Check(!ClassifyConsoleLine("  rank settings             weights          seeds failed      mean").warning
            && !ClassifyConsoleLine("Against current / base, training seed by training seed (a failed seed is worse than any score):").warning
            && ClassifyConsoleLine("  failed tried__base__seed1: no").warning,
        "a result table that mentions failures is no warning, a failure is");
    Check(ClassifyConsoleLine("error: network.json: unknown block").warning, "an error is a warning to look at");
    Check(ClassifyConsoleLine("the task has no Gaussian action: training refused").warning, "a refusal is a warning");
    Check(ClassifyConsoleLine("! scenario.json: parse error at line 3").warning, "what the studio reports itself is a warning");
    ConsoleLine const failedCampaign = ClassifyConsoleLine("evaluation 'validation': failed to load the policy, passed 0");
    Check(failedCampaign.warning && !failedCampaign.good, "a line that says both failed and passed is not good news");

    ConsoleLine const started = ClassifyConsoleLine("> ppokit-run train --project T6");
    Check(started.command && !started.warning, "the command the studio started is its own line");
    ConsoleLine const ended = ClassifyConsoleLine("< exit code 0");
    Check(ended.command && !ended.warning, "a program that ended well is not a warning");
    ConsoleLine const crashed = ClassifyConsoleLine("< exit code 3");
    Check(crashed.command && crashed.warning, "a program that ended with a failure code is a warning");
    ConsoleLine const nothing = ClassifyConsoleLine("");
    Check(!nothing.command && !nothing.evaluation && !nothing.warning && !nothing.good, "an empty line is nothing");
}

void Search()
{
    Check(ContainsIgnoringCase("update 4210  return 29.1", ""), "an empty search matches every line");
    Check(ContainsIgnoringCase("Evaluation 'validation': passed", "VALIDATION"), "the search ignores the case");
    Check(!ContainsIgnoringCase("update 4210", "update 4211"), "a text the line does not hold does not match");
    Check(!ContainsIgnoringCase("", "x"), "an empty line holds no text");
}

/** @brief What a filter shows, read from the lines themselves. */
std::vector<std::size_t> Expected(std::vector<std::string> const& lines, ppokit::editor::ConsoleFilter filter, std::string const& search)
{
    using ppokit::editor::ConsoleFilter;
    std::vector<std::size_t> shown;
    for (std::size_t line = 0; line < lines.size(); ++line)
    {
        ConsoleLine const sorted = ClassifyConsoleLine(lines[line]);
        bool const kept = filter == ConsoleFilter::All || (filter == ConsoleFilter::Evaluations ? sorted.evaluation : sorted.warning);
        if (kept && ContainsIgnoringCase(lines[line], search)) shown.push_back(line);
    }
    return shown;
}

/** @brief The filters follow the console as it grows, drops its oldest lines, is cleared and is searched. */
void Filters()
{
    using ppokit::editor::ConsoleFilter;
    std::string const kinds[] = {"update 12  return 0.5", "evaluation 'v': passed, new BEST", "! warning: slow", "< exit code 3",
        "evaluation 'v' failed"};
    ppokit::editor::ConsoleLog log(40);
    for (std::size_t step = 0; step < 200; ++step)
    {
        for (std::size_t line = 0; line <= step % 4; ++line) log.Add(kinds[(step * 3 + line) % 5] + " " + std::to_string(step));
        if (step % 3 == 0) log.Trim();
        if (step == 120) log.Clear();
        for (std::string const& search : {std::string(), std::string("EVAL"), std::to_string(step % 7)})
        {
            if (step % 5 == 0 && !search.empty()) continue;
            for (ConsoleFilter const filter : {ConsoleFilter::All, ConsoleFilter::Evaluations, ConsoleFilter::Warnings})
            {
                Check(log.Shown(filter, search) == Expected(log.Lines(), filter, search),
                    "filter " + std::to_string(static_cast<int>(filter)) + " of '" + search + "' at step " + std::to_string(step));
            }
        }
    }
    log.Trim();
    Check(log.Lines().size() == 40, "the oldest lines leave the console");
}

} // namespace

int main()
{
    Filters();
    Sorting();
    Search();
    if (failures != 0)
    {
        std::cerr << failures << " console line check(s) failed\n";
        return 1;
    }
    std::cout << "PPOKit console lines tests passed\n";
    return 0;
}
