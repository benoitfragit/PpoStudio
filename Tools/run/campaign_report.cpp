// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The verdict of a campaign for the console and for the journal.
 */
#include "campaign_report.hpp"

#include <iostream>
#include <string>
#include <vector>

namespace ppokit::tools {

namespace {

/** @brief Gates or goal conditions as the journal writes them. */
std::vector<runtime::EvaluationGate> ToConditions(std::vector<eval::GateResult> const& results)
{
    std::vector<runtime::EvaluationGate> conditions;
    for (eval::GateResult const& result : results)
    {
        char const* comparison = result.gate.comparison == eval::Comparison::GreaterOrEqual ? ">=" : "<=";
        conditions.push_back({result.gate.metric, comparison, result.gate.threshold, result.value, result.passed});
    }
    return conditions;
}

} // namespace

runtime::EvaluationRecord ToRecord(std::uint64_t update, eval::EvaluationReport const& report, bool promoted)
{
    runtime::EvaluationRecord record;
    record.update = update;
    record.suite = report.suite;
    record.episodes = report.episodes.size();
    record.passed = report.Passed();
    record.promoted = promoted;
    for (std::string const& name : eval::BuiltInMetrics())
    {
        record.metrics.emplace_back(name, report.Metric(name));
    }
    for (eval::NamedValue const& aggregate : report.aggregates)
    {
        record.metrics.emplace_back(aggregate.name, aggregate.value);
    }
    record.goalReached = report.GoalReached();
    record.gates = ToConditions(report.gates);
    record.goal = ToConditions(report.goal);
    return record;
}

void PrintCampaign(eval::EvaluationReport const& report, std::optional<std::uint64_t> update, bool promoted)
{
    std::cout << "evaluation '" << report.suite << "'";
    if (update)
    {
        std::cout << " at update " << *update;
    }
    std::cout << ": " << report.episodes.size() << " episodes, " << (report.Passed() ? "passed" : "not passed");
    if (promoted)
    {
        std::cout << ", new BEST";
    }
    if (!report.goal.empty())
    {
        std::cout << (report.GoalReached() ? ", goal reached" : ", goal not reached");
    }
    for (std::vector<eval::GateResult> const* conditions : {&report.gates, &report.goal})
    {
        for (eval::GateResult const& gate : *conditions)
        {
            std::cout << "  [" << gate.gate.metric << " " << gate.value << (gate.passed ? " ok" : " not met") << "]";
        }
    }
    std::cout << std::endl;
}

CampaignResult PlayWith(CampaignHelpers* helpers, Campaign const& campaign, CampaignFiles const& files,
    CampaignPlayers const& players, std::size_t threads, PlayControl& control)
{
    if (helpers != nullptr) return helpers->Play(campaign, files, players, threads, control);
    return PlayCampaign(campaign, players, threads, control);
}

} // namespace ppokit::tools
