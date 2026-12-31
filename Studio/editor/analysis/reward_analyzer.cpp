// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/editor/reward_analyzer.cpp
 * @brief Per-channel reward figures and verdicts of a run journal (reward_analyzer.hpp).
 */
#include "ppokit/editor/reward_analyzer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>

namespace ppokit::editor {
namespace {

/** @brief Sums of the journaled figures of one channel over several updates. */
struct ChannelSums final
{
    double steps = 0.0;
    double finiteSteps = 0.0;
    /**
     * @brief Steps, and finite steps, of the updates whose step mean is finite: an update with a
     *        non-finite value journals no usable mean, so it is left out of the mean and variance
     *        (it still counts in the non-finite figure).
     */
    double meanSteps = 0.0;
    double meanFiniteSteps = 0.0;
    double weighted = 0.0;
    double absolute = 0.0;
    double squares = 0.0;
    double active = 0.0;
    double episodes = 0.0;
    double episodeSum = 0.0;
    double discounted = 0.0;
    double correlation = 0.0;
    double minimum = 0.0;
    double maximum = 0.0;
    bool extremes = false;
    std::size_t nonFinite = 0;

    void Add(runtime::ChannelSummary const& summary, std::size_t updateSteps, std::size_t updateEpisodes)
    {
        double const count = static_cast<double>(updateSteps);
        double const finite = std::max(0.0, count - static_cast<double>(summary.nonFinite));
        steps += count;
        nonFinite += summary.nonFinite;
        absolute += summary.absoluteStepMean * finite;
        finiteSteps += finite;
        if (std::isfinite(summary.weightedStepMean))
        {
            weighted += summary.weightedStepMean * count;
            meanSteps += count;
            meanFiniteSteps += finite;
            // E[x^2] of the update: its variance plus the square of its mean (finite values).
            double const finiteMean = finite > 0.0 ? summary.weightedStepMean * count / finite : 0.0;
            squares += (summary.stepVariance + finiteMean * finiteMean) * finite;
        }
        active += summary.activeShare * count;
        double const episodeCount = static_cast<double>(updateEpisodes);
        episodes += episodeCount;
        if (std::isfinite(summary.episodeMean)) episodeSum += summary.episodeMean * episodeCount;
        discounted += summary.discountedEpisodeMean * episodeCount;
        correlation += summary.returnCorrelation * episodeCount;
        if (finite > 0.0)
        {
            minimum = extremes ? std::min(minimum, summary.stepMinimum) : summary.stepMinimum;
            maximum = extremes ? std::max(maximum, summary.stepMaximum) : summary.stepMaximum;
            extremes = true;
        }
    }
};

double Ratio(double numerator, double denominator) noexcept
{
    return denominator > 0.0 ? numerator / denominator : 0.0;
}

std::string Percent(double share)
{
    char text[32];
    // Below 10 %, one decimal: a sparse reward still shows it is active.
    std::snprintf(text, sizeof(text), share < 0.1 ? "%.1f%%" : "%.0f%%", 100.0 * share);
    return text;
}

std::string Number(double value)
{
    char text[32];
    std::snprintf(text, sizeof(text), "%.4g", value);
    return text;
}

void Say(ChannelAnalysis& channel, RewardVerdict verdict, std::string message)
{
    channel.verdicts.push_back(verdict);
    channel.messages.push_back(std::move(message));
}

/** @brief The verdicts of every channel of a stage (the constants of the header). */
void Judge(StageAnalysis& stage)
{
    double totalAbsolute = 0.0;
    double totalVariance = 0.0;
    std::size_t activeChannels = 0;
    for (ChannelAnalysis const& channel : stage.channels)
    {
        totalAbsolute += channel.absoluteStepMean;
        totalVariance += channel.stepVariance;
        activeChannels += channel.activeShare > 0.0 ? 1 : 0;
    }
    bool const enoughSteps = stage.steps >= AnalyzerMinimumSteps;
    bool const enoughEpisodes = stage.episodes >= AnalyzerMinimumEpisodes;
    for (ChannelAnalysis& channel : stage.channels)
    {
        channel.share = Ratio(channel.absoluteStepMean, totalAbsolute);
        if (channel.nonFinite != 0)
        {
            Say(channel, RewardVerdict::NonFinite,
                std::to_string(channel.nonFinite) + " step(s) gave a non-finite value: the environment computes it "
                    "from an invalid state (division by zero, overflow).");
        }
        if (!enoughSteps)
        {
            continue;
        }
        if (channel.activeShare == 0.0)
        {
            Say(channel, RewardVerdict::NeverActive,
                "Never active: it adds nothing to any return. Its condition never holds, or its weight is 0.");
            continue;
        }
        if (activeChannels > 1 && channel.share > DominantShare)
        {
            Say(channel, RewardVerdict::Dominant,
                "Dominant: " + Percent(channel.share) + " of the reward. The other channels hardly matter next to it; "
                    "check their weights.");
        }
        bool const constant = channel.stepMaximum - channel.stepMinimum
            <= 1e-9 * std::max(1.0, std::abs(channel.stepMaximum));
        if (channel.activeShare >= SaturatedActivity && constant)
        {
            Say(channel, RewardVerdict::Saturated,
                "Saturated: the same value (" + Number(channel.stepMaximum) + ") at every step. It acts only through "
                    "the length of the episodes (a time cost); if it is not meant as one, it may sit on a bound of "
                    "the environment.");
        }
        if (activeChannels > 1 && Ratio(channel.stepVariance, totalVariance) > NoisyVarianceShare
            && channel.share < NoisySignalShare)
        {
            Say(channel, RewardVerdict::HighVariance,
                "High variance: " + Percent(Ratio(channel.stepVariance, totalVariance))
                    + " of the reward's variance for " + Percent(channel.share)
                    + " of its contribution. Its noise may hide the other channels' signal.");
        }
        if (enoughEpisodes && channel.returnCorrelation < ContradictoryCorrelation)
        {
            Say(channel, RewardVerdict::Contradictory,
                "Contradictory: episodes that collect more of it end with a lower return (correlation "
                    + Number(channel.returnCorrelation) + "). The other channels pull the other way.");
        }
    }
}

/** @param updates Places of the updates of one stage in the journal, in order; at least one. */
StageAnalysis Analyze(runtime::RunLog const& log, std::vector<std::size_t> const& updates)
{
    StageAnalysis stage;
    stage.stage = log.updates[updates.front()].stage;
    stage.firstUpdate = log.updates[updates.front()].update;
    stage.lastUpdate = log.updates[updates.back()].update;
    stage.updates = updates.size();
    std::vector<ChannelSums> sums(log.header.channels.size());
    for (std::size_t const index : updates)
    {
        runtime::UpdateRecord const& update = log.updates[index];
        if (!update.rewards.analyzed)
        {
            // Zeros there would read as measurements (a channel never active...): left out.
            ++stage.unanalyzedUpdates;
            continue;
        }
        stage.steps += update.rewards.steps;
        stage.episodes += update.rewards.episodes;
        for (std::size_t channel = 0; channel < sums.size() && channel < update.rewards.channels.size(); ++channel)
        {
            sums[channel].Add(update.rewards.channels[channel], update.rewards.steps, update.rewards.episodes);
        }
    }
    // The weights in force at the end of the stage: the last change made before its last update.
    std::vector<double> weights;
    for (runtime::RunChannel const& channel : log.header.channels) weights.push_back(channel.weight);
    for (runtime::WeightChange const& change : log.weightChanges)
    {
        if (change.fromUpdate <= stage.lastUpdate && change.weights.size() == weights.size()) weights = change.weights;
    }
    if (stage.unanalyzedUpdates == stage.updates)
    {
        return stage;
    }
    for (std::size_t channel = 0; channel < sums.size(); ++channel)
    {
        ChannelSums const& sum = sums[channel];
        ChannelAnalysis analysis;
        analysis.name = log.header.channels[channel].name;
        analysis.label = log.header.channels[channel].label;
        analysis.weight = weights[channel];
        analysis.stepMean = Ratio(sum.weighted, sum.meanSteps);
        analysis.absoluteStepMean = Ratio(sum.absolute, sum.finiteSteps);
        double const finiteMean = Ratio(sum.weighted, sum.meanFiniteSteps);
        analysis.stepVariance = std::max(0.0, Ratio(sum.squares, sum.meanFiniteSteps) - finiteMean * finiteMean);
        analysis.stepMinimum = sum.minimum;
        analysis.stepMaximum = sum.maximum;
        analysis.activeShare = Ratio(sum.active, sum.steps);
        analysis.episodeMean = Ratio(sum.episodeSum, sum.episodes);
        analysis.discountedEpisodeMean = Ratio(sum.discounted, sum.episodes);
        analysis.returnCorrelation = Ratio(sum.correlation, sum.episodes);
        analysis.nonFinite = sum.nonFinite;
        stage.channels.push_back(std::move(analysis));
    }
    Judge(stage);
    return stage;
}

} // namespace

char const* RewardVerdictName(RewardVerdict verdict) noexcept
{
    switch (verdict)
    {
    case RewardVerdict::NonFinite:
        return "non-finite";
    case RewardVerdict::NeverActive:
        return "never active";
    case RewardVerdict::Dominant:
        return "dominant";
    case RewardVerdict::Saturated:
        return "saturated";
    case RewardVerdict::HighVariance:
        return "high variance";
    case RewardVerdict::Contradictory:
        break;
    }
    return "contradictory";
}

std::vector<StageAnalysis> AnalyzeRewards(runtime::RunLog const& log, std::size_t lastUpdates)
{
    // With rehearsals the updates of a stage do not follow each other: they are gathered by name.
    std::vector<std::vector<std::size_t>> updates;
    std::size_t const count = log.updates.size();
    for (std::size_t index = lastUpdates == 0 || lastUpdates >= count ? 0 : count - lastUpdates; index < count; ++index)
    {
        auto const played = std::find_if(updates.begin(), updates.end(),
            [&](std::vector<std::size_t> const& stage) { return log.updates[stage.front()].stage == log.updates[index].stage; });
        if (played == updates.end()) updates.push_back({index});
        else played->push_back(index);
    }
    std::vector<StageAnalysis> stages;
    for (std::vector<std::size_t> const& stage : updates) stages.push_back(Analyze(log, stage));
    return stages;
}

std::string FormatRewardAnalysis(std::vector<StageAnalysis> const& stages)
{
    std::ostringstream text;
    for (StageAnalysis const& stage : stages)
    {
        bool const interrupted = stage.updates <= stage.lastUpdate - stage.firstUpdate;
        text << (interrupted ? std::to_string(stage.updates) + " of the updates " : "Updates ") << stage.firstUpdate << "-"
             << stage.lastUpdate;
        if (!stage.stage.empty()) text << ", stage '" << stage.stage << "'";
        text << ": " << stage.steps << " steps, " << stage.episodes << " episodes\n";
        if (stage.unanalyzedUpdates > 0)
        {
            text << "  " << stage.unanalyzedUpdates
                 << " update(s) journaled before the reward analyzer: left out of the figures.\n";
        }
        if (stage.channels.empty())
        {
            continue;
        }
        char line[256];
        std::snprintf(line, sizeof(line), "  %-20s %9s %11s %11s %7s %9s %11s %11s %8s\n", "channel", "weight",
            "step mean", "|step|", "share", "active", "episode", "discounted", "corr");
        text << line;
        for (ChannelAnalysis const& channel : stage.channels)
        {
            std::snprintf(line, sizeof(line), "  %-20.20s %9.4g %11.4g %11.4g %7s %9s %11.4g %11.4g %8.3f\n",
                channel.name.c_str(), channel.weight, channel.stepMean, channel.absoluteStepMean,
                Percent(channel.share).c_str(), Percent(channel.activeShare).c_str(), channel.episodeMean,
                channel.discountedEpisodeMean, channel.returnCorrelation);
            text << line;
        }
        bool any = false;
        for (ChannelAnalysis const& channel : stage.channels)
        {
            for (std::size_t index = 0; index < channel.verdicts.size(); ++index)
            {
                text << "  " << channel.name << " (" << RewardVerdictName(channel.verdicts[index])
                     << "): " << channel.messages[index] << '\n';
                any = true;
            }
        }
        if (!any) text << "  No verdict: every channel looks reasonable over these updates.\n";
    }
    if (stages.empty()) text << "No update in the journal yet.\n";
    return text.str();
}

} // namespace ppokit::editor
