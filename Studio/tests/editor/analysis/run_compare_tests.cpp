// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "ppokit/editor/run_compare.hpp"
#include "ppokit/editor/run_report.hpp"

#include <cmath>
#include <iostream>
#include <limits>

using namespace ppokit;

int main()
{
    runtime::RunLog a;
    a.header.task = "test";
    a.header.channels.push_back({"x", "X", 1});
    for (unsigned i = 1; i <= 8; ++i)
    {
        runtime::UpdateRecord row;
        row.update = i;
        row.ppo = {{"entropy", 1}, {"approx_kl", 0}, {"explained_variance", .8}};
        row.rewards.episodes = 2;
        row.rewards.steps = 10;
        row.rewards.episodeReturnMean = i;
        a.updates.push_back(row);
    }
    runtime::EvaluationRecord eval;
    eval.update = 7;
    eval.suite = "test";
    eval.metrics = {{"<goal>", 0.9}};
    a.evaluations.push_back(eval);
    int failures = 0;
    auto check = [&](bool ok, char const* name) {
        if (!ok) { std::cerr << name << '\n'; ++failures; }
    };
    auto compare = [&](auto const& b) { return editor::CompareRuns(a, b, {}, {}, ""); };
    auto rejects = [&](auto const& b, char const* reason) {
        auto const result = compare(b);
        check(!result.comparable && result.messages.front().find(reason) != std::string::npos, reason);
    };
    auto result = compare(a);
    check(result.curves.size() == 5 && result.curves.front().a.values == result.curves.front().b.values, "identity");
    editor::RunReportOptions options;
    options.comparison = &result;
    auto const html = editor::RunReportHtml(a, options);
    check(html.find("&lt;goal&gt;") != std::string::npos && html.find("<goal>") == std::string::npos, "escape");
    rejects(a, "suite");
    auto b = a;
    b.updates.back().rewards.episodeReturnMean += 1;
    rejects(b, "suite");
    b.updates[5].stage = "hard";
    rejects(b, "stage");
    b = a;
    b.updates.erase(b.updates.begin()+4);
    rejects(b, "gap");
    check(std::isnan(compare(b).curves.front().b.values[4]), "gap alignment");
    b = a;
    b.updates[3].update = 3;
    rejects(b, "duplicate");
    b = a;
    b.weightChanges.push_back({2, {1}, {2}});
    rejects(b, "weight");
    b.weightChanges = {{9,{1},{2}}, {6,{1},{3}}, {7,{3},{1}}};
    rejects(b, "weight");
    b = a;
    b.updates.back().ppo.clear();
    rejects(b, "missing");
    b = a;
    b.updates.back().ppo.emplace_back("critic_rows", 0);
    rejects(b, "inactive");
    b = a;
    b.updates.back().ppo.front().second = std::numeric_limits<double>::infinity();
    rejects(b, "finite");

    // Runs of different lengths: the last updates both have, and never a claim of comparability.
    b = a;
    b.updates.resize(7);
    for (auto& row : b.updates) row.rewards.episodeReturnMean += 10;
    rejects(b, "A ended at update 8 and B at update 7");
    check(compare(b).messages[1] == "Updates 3-7, observed return per episode: A 5 / B 15.", "common window");
    check(compare(b).messages[2].find("--until-update") != std::string::npos, "how to pair");
    check(editor::CompareRuns(b, a, {}, {}, "").messages[1] == "Updates 3-7, observed return per episode: A 15 / B 5.",
        "common window, shorter reference");
    // What the longer run did afterwards does not matter, a change inside the window does.
    auto longer = a;
    longer.updates.back().stage = "hard";
    longer.weightChanges = {{8, {1}, {2}}, {9, {2}, {3}}};
    result = editor::CompareRuns(longer, b, {}, {}, "");
    check(result.messages.front().find("A ended at update 8") != std::string::npos, "later change ignored");
    longer.weightChanges = {{7, {1}, {2}}};
    result = editor::CompareRuns(longer, b, {}, {}, "");
    check(!result.comparable && result.messages.front().find("weight change") != std::string::npos, "common change");
    check(result.messages.front().find("last common updates") != std::string::npos, "which window");
    longer.weightChanges = {{8, {1}, {2}}, {2, {2}, {1}}};
    result = editor::CompareRuns(longer, b, {}, {}, "");
    check(result.messages.front().find("invalid") != std::string::npos, "disordered weight history");
    b.updates.resize(4);
    rejects(b, "too few updates");
    b.updates.clear();
    rejects(b, "too few updates");
    return failures != 0;
}
