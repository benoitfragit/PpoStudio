// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/editor/run_series.cpp
 * @brief Extraction of dashboard curves from a run journal.
 */
#include "ppokit/editor/run_series.hpp"

#include "learned_stage.hpp"
#include "ppokit/editor/ppo_help.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace ppokit::editor {
namespace {

constexpr double Missing = std::numeric_limits<double>::quiet_NaN();

double ChannelValue(runtime::ChannelSummary const& summary, RewardView view) noexcept
{
    switch (view)
    {
    case RewardView::WeightedStepMean:
        return summary.weightedStepMean;
    case RewardView::EpisodeMean:
        return summary.episodeMean;
    case RewardView::Cumulative:
        return summary.cumulative;
    case RewardView::StepMean:
        break;
    }
    return summary.stepMean;
}

/** @brief Per-episode values are undefined in a window without completed episode. */
bool Defined(runtime::UpdateRecord const& record, RewardView view) noexcept
{
    return view != RewardView::EpisodeMean || record.rewards.episodes != 0;
}

/** @brief A PPO statistic without points yet. */
Series NamedMetric(std::string const& name)
{
    Series curve;
    curve.name = name;
    HelpEntry const* const help = FindHelp(name);
    curve.label = help != nullptr ? help->title : name;
    return curve;
}

} // namespace

char const* RewardViewName(RewardView view) noexcept
{
    switch (view)
    {
    case RewardView::WeightedStepMean:
        return "weighted_step_mean";
    case RewardView::EpisodeMean:
        return "episode_mean";
    case RewardView::Cumulative:
        return "cumulative";
    case RewardView::StepMean:
        break;
    }
    return "step_mean";
}

std::vector<Series> RewardSeries(runtime::RunLog const& log, RewardView view)
{
    std::vector<Series> series;
    for (std::size_t channel = 0; channel < log.header.channels.size(); ++channel)
    {
        Series curve;
        curve.name = log.header.channels[channel].name;
        curve.label = log.header.channels[channel].label;
        for (runtime::UpdateRecord const& record : log.updates)
        {
            curve.updates.push_back(static_cast<double>(record.update));
            curve.values.push_back(Defined(record, view) && channel < record.rewards.channels.size()
                    ? ChannelValue(record.rewards.channels[channel], view)
                    : Missing);
        }
        series.push_back(std::move(curve));
    }
    return series;
}

Series ReturnSeries(runtime::RunLog const& log)
{
    Series curve;
    curve.name = "episode_return_mean";
    curve.label = "Return per episode";
    for (runtime::UpdateRecord const& record : log.updates)
    {
        curve.updates.push_back(static_cast<double>(record.update));
        curve.values.push_back(record.rewards.episodes != 0 ? record.rewards.episodeReturnMean : Missing);
    }
    return curve;
}

std::vector<ChannelShare> ReturnBreakdown(runtime::RunLog const& journal)
{
    std::optional<LearnedStage> const learned = WithoutRehearsals(journal);
    runtime::RunLog const& log = learned ? learned->log : journal;
    std::vector<runtime::UpdateRecord const*> recent;
    for (auto record = log.updates.rbegin(); record != log.updates.rend() && recent.size() < HealthWindow; ++record)
    {
        if (record->rewards.episodes != 0) recent.push_back(&*record);
    }
    std::vector<ChannelShare> shares;
    if (recent.empty())
    {
        return shares;
    }
    double total = 0.0;
    for (std::size_t channel = 0; channel < log.header.channels.size(); ++channel)
    {
        ChannelShare share;
        share.label = log.header.channels[channel].label;
        for (runtime::UpdateRecord const* const record : recent)
        {
            if (channel < record->rewards.channels.size()) share.reward += record->rewards.channels[channel].episodeMean;
        }
        share.reward /= static_cast<double>(recent.size());
        total += std::abs(share.reward);
        shares.push_back(std::move(share));
    }
    for (ChannelShare& share : shares)
    {
        share.share = total > 0.0 ? std::abs(share.reward) / total : 0.0;
    }
    return shares;
}

std::vector<std::string> MetricNames(runtime::RunLog const& log)
{
    std::vector<std::string> names;
    for (runtime::UpdateRecord const& record : log.updates)
    {
        for (auto const& [name, value] : record.ppo)
        {
            if (std::find(names.begin(), names.end(), name) == names.end())
            {
                names.push_back(name);
            }
        }
    }
    return names;
}

Series MetricSeries(runtime::RunLog const& log, std::string const& name)
{
    Series curve = NamedMetric(name);
    for (runtime::UpdateRecord const& record : log.updates)
    {
        auto const value = std::find_if(record.ppo.begin(), record.ppo.end(),
            [&name](auto const& entry) { return entry.first == name; });
        curve.updates.push_back(static_cast<double>(record.update));
        curve.values.push_back(value != record.ppo.end() ? value->second : Missing);
    }
    return curve;
}

void ExtendMetricSeries(runtime::RunLog const& log, std::vector<Series>& series)
{
    for (std::size_t update = series.empty() ? 0 : series.front().updates.size(); update < log.updates.size(); ++update)
    {
        runtime::UpdateRecord const& record = log.updates[update];
        for (Series& curve : series)
        {
            curve.updates.push_back(static_cast<double>(record.update));
            curve.values.push_back(Missing);
        }
        for (std::size_t entry = 0; entry < record.ppo.size(); ++entry)
        {
            auto const& [name, value] = record.ppo[entry];
            // The statistics keep their order from one update to the next.
            std::size_t index = entry < series.size() && series[entry].name == name ? entry : 0;
            while (index < series.size() && series[index].name != name) ++index;
            if (index == series.size())
            {
                Series curve = NamedMetric(name);
                for (std::size_t past = 0; past <= update; ++past)
                {
                    curve.updates.push_back(static_cast<double>(log.updates[past].update));
                }
                curve.values.assign(update + 1, Missing);
                series.push_back(std::move(curve));
            }
            series[index].values[update] = value;
        }
    }
}

} // namespace ppokit::editor
