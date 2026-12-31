// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "learning_plateau.hpp"

#include "ppokit/editor/number_text.hpp"
#include "ppokit/editor/run_health.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <vector>

namespace ppokit::editor {
namespace {
using Campaigns = std::vector<runtime::EvaluationRecord const*>;

/** @brief Share of the distance to the threshold below which a gain does not count. */
constexpr double SmallGain = 0.05;
/** @brief Standard errors a change between the two halves must exceed. */
constexpr double ClearGain = 2.0;

/** @brief First update of the uninterrupted stage (rehearsals aside) and reward weights the run ends with. */
std::uint64_t RegimeStart(runtime::RunLog const& log, std::optional<std::uint64_t> learnedSince)
{
    auto row = log.updates.rbegin();
    for (auto next = row + 1; next != log.updates.rend(); row = next++)
        if ((learnedSince ? next->update < *learnedSince : next->stage != row->stage) || next->update + 1 != row->update) break;
    std::uint64_t start = row->update;
    for (auto const& change : log.weightChanges)
        if (change.fromUpdate <= log.updates.back().update) start = std::max(start, change.fromUpdate);
    return start;
}

/** @brief The only gate of `campaign` with this metric and comparison, when it failed on the same threshold. */
runtime::EvaluationGate const* FailedGate(runtime::EvaluationRecord const& campaign,
    runtime::EvaluationGate const& wanted)
{
    runtime::EvaluationGate const* found = nullptr;
    for (auto const& gate : campaign.gates)
    {
        if (gate.metric != wanted.metric || gate.comparison != wanted.comparison) continue;
        if (found) return nullptr;
        found = &gate;
    }
    return found && !found->passed && found->threshold == wanted.threshold && std::isfinite(found->value)
        ? found : nullptr;
}

struct Half final
{
    double mean = 0;
    /** @brief Squared standard error of the mean. */
    double error = 0;
};

Half Measure(std::vector<double> const& values, std::size_t begin, std::size_t count)
{
    Half half;
    for (std::size_t i = begin; i < begin + count; ++i) half.mean += values[i];
    half.mean /= static_cast<double>(count);
    for (std::size_t i = begin; i < begin + count; ++i)
        half.error += (values[i] - half.mean) * (values[i] - half.mean);
    half.error /= static_cast<double>(count * (count - 1));
    return half;
}

std::optional<std::string> Stalled(Campaigns const& campaigns, runtime::EvaluationGate const& gate)
{
    std::vector<double> values;
    for (auto const* campaign : campaigns)
    {
        auto const* failed = FailedGate(*campaign, gate);
        if (!failed) return {};
        values.push_back(failed->value);
    }
    auto const count = values.size() / 2;
    auto const early = Measure(values, 0, count);
    auto const late = Measure(values, values.size() - count, count);
    double const gain = gate.comparison == ">=" ? late.mean - early.mean : early.mean - late.mean;
    double const noise = ClearGain * std::sqrt(early.error + late.error);
    double const small = SmallGain * std::abs(gate.threshold - early.mean);
    // A clear fall is no plateau either.
    if (!std::isfinite(gain) || !std::isfinite(noise) || std::abs(gain) > std::max(noise, small)) return {};
    // A late jump, up or down, widens the noise of its own half: judge the latest value against the
    // early half alone, two deviations beyond its extremes.
    auto const [lowest, highest] = std::minmax_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(count));
    double const margin = std::max(small, ClearGain * std::sqrt(early.error * static_cast<double>(count)));
    if (values.back() > *highest + margin || values.back() < *lowest - margin) return {};
    return "Suite " + campaigns.back()->suite + " failed " + gate.metric + " " + gate.comparison + " "
        + GeneralText(gate.threshold, 6) + " at " + std::to_string(values.size()) + " evaluations in a row, updates "
        + std::to_string(campaigns.front()->update) + "-" + std::to_string(campaigns.back()->update)
        + ", with no clear change (mean of the first half " + GeneralText(early.mean, 6) + ", of the second " + GeneralText(late.mean, 6) + ").";
}
} // namespace

std::optional<std::string> StalledGate(runtime::RunLog const& log, std::optional<std::uint64_t> learnedSince)
{
    if (log.updates.empty()) return {};
    auto const start = RegimeStart(log, learnedSince);
    auto const last = log.updates.back().update;
    std::map<std::string, Campaigns> suites;
    for (auto const& campaign : log.evaluations)
        if (campaign.update >= start && campaign.update <= last) suites[campaign.suite].push_back(&campaign);
    for (auto& [suite, campaigns] : suites)
    {
        if (campaigns.size() < PlateauEvaluations) continue;
        bool const ordered = std::adjacent_find(campaigns.begin(), campaigns.end(),
            [](auto const* a, auto const* b) { return a->update >= b->update; }) == campaigns.end();
        if (!ordered) continue;
        // Shortest recent window with enough campaigns over enough updates.
        std::size_t first = campaigns.size() - PlateauEvaluations;
        while (first > 0 && campaigns.back()->update - campaigns[first]->update < PlateauUpdates) --first;
        if (campaigns.back()->update - campaigns[first]->update < PlateauUpdates) continue;
        campaigns.erase(campaigns.begin(), campaigns.begin() + static_cast<std::ptrdiff_t>(first));
        // The latest campaign must be current: no older than the longest interval of the window.
        std::uint64_t interval = HealthWindow;
        for (std::size_t i = 1; i < campaigns.size(); ++i)
            interval = std::max(interval, campaigns[i]->update - campaigns[i - 1]->update);
        if (last - campaigns.back()->update > interval) continue;
        for (auto const& gate : campaigns.back()->gates)
            if (auto evidence = Stalled(campaigns, gate)) return evidence;
    }
    return {};
}

} // namespace ppokit::editor
