// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "ppokit/editor/run_compare.hpp"

#include "ppokit/editor/number_text.hpp"
#include "ppokit/editor/paired_evaluation.hpp"
#include "ppokit/editor/run_health.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <map>
#include <set>

namespace ppokit::editor {
namespace {
using runtime::RunLog;
using Samples = std::map<std::uint64_t, double>;
using TaskMetrics = std::map<std::pair<std::string, std::string>, Samples>;
constexpr double Missing = std::numeric_limits<double>::quiet_NaN();
/** @brief The training statistics compared. Not every algorithm has them all: DQN has no entropy, SAC no KL. */
constexpr char const* Statistics[] = {"entropy", "approx_kl", "explained_variance"};

/** @brief Whether the algorithm of this run writes `statistic` in its journal. */
bool Writes(RunLog const& log, std::string const& statistic)
{
    return std::any_of(log.updates.begin(), log.updates.end(), [&statistic](auto const& row) {
        return std::any_of(row.ppo.begin(), row.ppo.end(), [&statistic](auto const& sample) { return sample.first == statistic; });
    });
}

TaskMetrics Evaluations(RunLog const& log, std::string const& suite)
{
    TaskMetrics metrics;
    for (auto const& event : log.evaluations)
    {
        if (event.update >= (1ULL << 53)) continue;
        if (!suite.empty() && event.suite != suite) continue;
        for (auto const& [name, value] : event.metrics)
        {
            auto& samples = metrics[{event.suite, name}];
            if (!samples.emplace(event.update, value).second) samples[event.update] = Missing;
        }
    }
    return metrics;
}

Series TaskSeries(std::string const& name, Samples const& samples)
{
    Series result{name, name, {}, {}};
    for (auto const& [update, value] : samples)
    {
        result.updates.push_back(static_cast<double>(update));
        result.values.push_back(value);
    }
    return result;
}

// Union of observed updates. One separator suffices even for a billion missing updates.
void Align(ComparisonCurve& curve)
{
    auto& [a, b] = curve;
    std::set<double> axis(a.updates.begin(), a.updates.end());
    axis.insert(b.updates.begin(), b.updates.end());
    std::vector<double> updates;
    for (double x : axis)
    {
        if (!updates.empty() && x - updates.back() > 1) updates.push_back(updates.back() + 1);
        updates.push_back(x);
    }
    for (Series* series : {&a, &b})
    {
        std::vector<double> values(updates.size(), Missing);
        std::size_t i = 0;
        for (std::size_t j = 0; j < updates.size(); ++j)
        {
            if (i < series->updates.size() && series->updates[i] == updates[j])
                values[j] = series->values[i++];
        }
        series->updates = updates;
        series->values = std::move(values);
    }
}

std::string Window(RunLog const& log, std::vector<double>& weights, double& mean)
{
    if (log.updates.size() < HealthWindow) return "too few updates";
    auto const first = log.updates.end() - HealthWindow;
    std::set<std::string> names;
    for (auto const& channel : log.header.channels)
    {
        if (!names.insert(channel.name).second || !std::isfinite(channel.weight)) return "invalid weights";
        weights.push_back(channel.weight);
    }
    std::uint64_t previous = 0;
    for (auto const& change : log.weightChanges)
    {
        if (change.fromUpdate <= previous || change.previous != weights || change.weights.size() != weights.size()
            || !std::all_of(change.weights.begin(), change.weights.end(), [](double w) { return std::isfinite(w); }))
            return "invalid weight history";
        previous = change.fromUpdate;
        if (change.fromUpdate > log.updates.back().update)
        {
            if (&change != &log.weightChanges.back()) return "invalid pending weight history";
            break;
        }
        if (change.fromUpdate >= first->update) return "weight change in window";
        weights = change.weights;
    }
    double count = 0, total = 0;
    for (auto it = first; it != log.updates.end(); ++it)
    {
        if (it->stage != first->stage) return "stage change in window";
        auto const& rewards = it->rewards;
        if (!rewards.episodes || !std::isfinite(rewards.episodeReturnMean)) return "missing or non-finite return";
        if (!rewards.steps) return "missing environment steps";
        std::set<std::string> seen;
        for (auto const& [name, value] : it->ppo)
        {
            if (!seen.insert(name).second) return "duplicate training sample";
            if (!std::isfinite(value) || ((name == "learnable_rows" || name == "critic_rows") && value <= 0))
                return "non-finite or inactive training sample";
        }
        for (auto name : Statistics)
            if (!seen.count(name) && Writes(log, name)) return "missing training sample";
        for (auto const& channel : rewards.channels)
            if (channel.nonFinite || !std::isfinite(channel.stepMean) || !std::isfinite(channel.episodeMean)
                || !std::isfinite(channel.weightedStepMean)) return "non-finite reward";
        count += static_cast<double>(rewards.episodes);
        total += static_cast<double>(rewards.episodes) * rewards.episodeReturnMean;
    }
    mean = total / count;
    return std::isfinite(mean) ? "" : "non-finite weighted return";
}

/**
 * @brief The journal as it stood at `update`: later rows and weight changes are left out.
 * @details A disordered weight history is kept whole, for Window to refuse.
 */
RunLog Until(RunLog const& log, std::uint64_t update)
{
    RunLog result;
    result.header = log.header;
    std::copy_if(log.updates.begin(), log.updates.end(), std::back_inserter(result.updates),
        [&](auto const& row) { return row.update <= update; });
    bool const ordered = std::is_sorted(log.weightChanges.begin(), log.weightChanges.end(),
        [](auto const& x, auto const& y) { return x.fromUpdate < y.fromUpdate; });
    std::copy_if(log.weightChanges.begin(), log.weightChanges.end(), std::back_inserter(result.weightChanges),
        [&](auto const& change) { return !ordered || change.fromUpdate <= update; });
    return result;
}

std::string CompareWindow(RunLog const& a, RunLog const& b, std::vector<std::string>& messages)
{
    if (a.header.task.empty() || a.header.task != b.header.task) return "different or unknown tasks";
    if (a.header.channels.size() != b.header.channels.size()) return "different reward channels";
    for (std::size_t i = 0; i < a.header.channels.size(); ++i)
        if (a.header.channels[i].name != b.header.channels[i].name) return "different reward channels";
    for (auto name : Statistics)
        if (Writes(a, name) != Writes(b, name)) return "different algorithms";
    std::vector<double> wa, wb;
    double ma = 0, mb = 0;
    if (auto reason = Window(a, wa, ma); !reason.empty()) return "A: " + reason;
    if (auto reason = Window(b, wb, mb); !reason.empty()) return "B: " + reason;
    if (wa != wb) return "different reward weights";
    if (a.updates.back().stage != b.updates.back().stage) return "different stages";
    auto const last = a.updates.back().update;
    for (std::size_t i = 1; i <= HealthWindow; ++i)
        if (a.updates[a.updates.size() - i].rewards.steps != b.updates[b.updates.size() - i].rewards.steps)
            return "different step budgets";
    messages.push_back("Updates " + std::to_string(last - HealthWindow + 1) + "-" + std::to_string(last)
        + ", observed return per episode: A " + GeneralText(ma, 8) + " / B " + GeneralText(mb, 8) + ".");
    return {};
}

/** @brief Compares the last updates both runs have; runs of different lengths have no paired evaluation. */
std::string CompareCommonWindow(RunLog const& a, RunLog const& b, std::vector<std::string>& messages)
{
    if (a.updates.empty() || b.updates.empty()) return "too few updates";
    auto const lastA = a.updates.back().update;
    auto const lastB = b.updates.back().update;
    if (lastA == lastB) return CompareWindow(a, b, messages);
    bool const longerA = lastA > lastB;
    auto reason = longerA ? CompareWindow(Until(a, lastB), b, messages) : CompareWindow(a, Until(b, lastA), messages);
    if (!reason.empty()) return reason + " (last common updates)";
    messages.push_back("These are the last updates both runs have. A run that stopped on success was "
        "stopped at a favourable moment. For a paired evaluation, train both with the same --until-update.");
    return "paired evaluation unavailable, A ended at update " + std::to_string(lastA) + " and B at update "
        + std::to_string(lastB);
}
} // namespace

RunComparison CompareRuns(RunLog const& a, RunLog const& b, std::filesystem::path const& checkpointsA,
    std::filesystem::path const& checkpointsB, std::string const& suite)
{
    RunComparison result;
    std::string reason;
    bool ordered = true;
    for (auto log : {&a, &b})
    {
        std::uint64_t previous = 0;
        for (auto const& row : log->updates)
        {
            if (row.update <= previous || row.update >= (1ULL << 53)) ordered = false;
            if (previous && row.update != previous + 1) reason = "gap in update numbers";
            previous = row.update;
        }
    }
    if (!ordered) reason = "duplicate, unordered or invalid update";
    else
    {
        result.curves.push_back({ReturnSeries(a), ReturnSeries(b)});
        for (auto name : Statistics)
            if (Writes(a, name) || Writes(b, name)) result.curves.push_back({MetricSeries(a, name), MetricSeries(b, name)});
        auto const other = Evaluations(b, suite);
        for (auto const& [key, samples] : Evaluations(a, suite))
        {
            auto const match = other.find(key);
            if (match == other.end()) continue;
            auto const name = key.first + " / " + key.second;
            result.curves.push_back({TaskSeries(name, samples), TaskSeries(name, match->second)});
        }
        for (auto& curve : result.curves) Align(curve);
    }
    if (reason.empty()) reason = CompareCommonWindow(a, b, result.messages);
    if (reason.empty())
        reason = suite.empty() ? "suite and evaluation seeds unverified (choose a suite)"
            : CheckEvaluations(checkpointsA, checkpointsB, suite, a, b, result.messages);
    if (ordered && !a.updates.empty() && !b.updates.empty())
        result.messages.push_back("Individual health (independent of comparison): A " + SummariseRun(RunHealth(a)).headline
            + " B " + SummariseRun(RunHealth(b)).headline);
    result.comparable = reason.empty();
    result.messages.insert(result.messages.begin(), result.comparable
        ? "Comparable observations. Learning advantage undetermined." : "Not comparable: " + reason + ".");
    result.messages.push_back("One pair of training seeds proves nothing. Repeat with independent pairs and held-out seeds.");
    return result;
}

} // namespace ppokit::editor
