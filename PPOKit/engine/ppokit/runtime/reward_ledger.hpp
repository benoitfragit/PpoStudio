// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/runtime/reward_ledger.hpp
 * @brief Per-channel reward accounting for the run journal and the studio.
 * @details A task reports named reward channels (task.json "rewards") and may bound their weighted sum.
 * The ledger receives the raw value of every channel at every step of every stream (an
 * agent, or an environment) and answers, once per update:
 *
 * - the mean per step of each channel, raw and weighted;
 * - the mean learner return per completed episode, and each channel before any final reward clamp;
 * - the running total of each weighted channel since the start of the run;
 * - for the reward analyzer (ppokit/editor/reward_analyzer.hpp): the spread, extremes and
 *   activity of each weighted channel per step, its non-finite values, its discounted sum per
 *   episode and the correlation of its episode sum with the episode return.
 *
 * Weights may change between updates (SetWeights); a step is weighted with the weights
 * in force when it is recorded. Storage is allocated at construction: Record never
 * allocates.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace ppokit::runtime {

/** @brief One channel over the last update window. */
struct ChannelSummary final
{
    /** @brief Mean raw value per step. */
    double stepMean = 0.0;
    /** @brief Mean weighted value per step (contribution to the reward). */
    double weightedStepMean = 0.0;
    /** @brief Mean weighted channel sum per completed episode, before any final reward clamp. */
    double episodeMean = 0.0;
    /** @brief Weighted sum since the start of the run. */
    double cumulative = 0.0;
    /** @brief Population variance, smallest and largest weighted value per step (0 without steps). */
    double stepVariance = 0.0;
    double stepMinimum = 0.0;
    double stepMaximum = 0.0;
    /** @brief Share of the steps where the weighted value is not zero. */
    double activeShare = 0.0;
    /** @brief Mean |weighted value| per step. */
    double absoluteStepMean = 0.0;
    /** @brief Steps whose value was not finite (left out of every other figure but the step means). */
    std::size_t nonFinite = 0;
    /** @brief Mean discounted weighted sum per completed episode (gamma of SetDiscount; 1 by default). */
    double discountedEpisodeMean = 0.0;
    /**
     * @brief Pearson correlation, over the completed episodes, between the channel's episode sum
     *        and the episode return (0 with fewer than two episodes or no spread).
     */
    double returnCorrelation = 0.0;
};

/** @brief All channels over the last update window. */
struct RewardSummary final
{
    std::vector<ChannelSummary> channels;
    /** @brief Steps and completed episodes in the window. */
    std::size_t steps = 0;
    std::size_t episodes = 0;
    /** @brief Mean of the scalar returns received by the learner over completed streams. */
    double episodeReturnMean = 0.0;
    /**
     * @brief The channels carry the analyzer's figures (variance, activity, discounted sums,
     *        correlation): false for an update read from a journal written before them.
     */
    bool analyzed = true;
};

class RewardLedger final
{
public:
    /**
     * @param weights Initial weight of each channel (task.json defaults).
     * @param streams Number of trajectories recorded in parallel (agents, environments).
     * @throws std::invalid_argument without channels or streams.
     */
    RewardLedger(std::vector<double> weights, std::size_t streams)
        : weights_(std::move(weights)), streams_(streams), episode_(streams * weights_.size(), 0.0),
          episodeReturns_(streams, 0.0), windowRaw_(weights_.size(), 0.0), windowWeighted_(weights_.size(), 0.0),
          windowEpisodes_(weights_.size(), 0.0), cumulative_(weights_.size(), 0.0),
          windowSquares_(weights_.size(), 0.0), windowMinimum_(weights_.size(), 0.0),
          windowMaximum_(weights_.size(), 0.0), windowActive_(weights_.size(), 0),
          windowAbsolute_(weights_.size(), 0.0), windowNonFinite_(weights_.size(), 0),
          windowFinite_(weights_.size(), 0), discounted_(streams * weights_.size(), 0.0),
          discount_(streams, 1.0), windowDiscounted_(weights_.size(), 0.0),
          windowChannelReturn_(weights_.size(), 0.0), windowChannelSquares_(weights_.size(), 0.0)
    {
        if (weights_.empty() || streams == 0)
        {
            throw std::invalid_argument("PPOKit reward ledger: at least one channel and one stream are required");
        }
    }

    std::size_t Channels() const noexcept { return weights_.size(); }
    std::vector<double> const& Weights() const noexcept { return weights_; }

    /** @brief Discount of the discounted episode sums (the training gamma); 1 until set. */
    void SetDiscount(double gamma)
    {
        if (!(gamma >= 0.0 && gamma <= 1.0))
        {
            throw std::invalid_argument("PPOKit reward ledger: the discount is within [0, 1]");
        }
        gamma_ = gamma;
    }

    /**
     * @brief Weights of the following steps (the caller applies them at an update boundary).
     * @throws std::invalid_argument for a wrong count.
     */
    void SetWeights(std::vector<double> const& weights)
    {
        if (weights.size() != weights_.size())
        {
            throw std::invalid_argument("PPOKit reward ledger: " + std::to_string(weights_.size())
                + " weights expected, " + std::to_string(weights.size()) + " given");
        }
        weights_ = weights;
    }

    /**
     * @brief Restore the recorded channel totals when starting a new collection session.
     * @param checkpoint Summary at the resumed update, or null when its prior totals are unknown.
     */
    void RestoreCumulative(RewardSummary const* checkpoint)
    {
        if (checkpoint && checkpoint->channels.size() != Channels())
            throw std::invalid_argument("PPOKit reward ledger: checkpoint channel count differs");
        for (std::size_t channel = 0; channel < Channels(); ++channel)
        {
            cumulative_[channel] = checkpoint ? checkpoint->channels[channel].cumulative
                                              : std::numeric_limits<double>::quiet_NaN();
        }
    }

    /** @brief Raw channel values of one step of `stream` (Channels() values). */
    void Record(std::size_t stream, double const* channels)
    {
        RequireStream(stream);
        double reward = 0.0;
        for (std::size_t channel = 0; channel < weights_.size(); ++channel)
        {
            double const weighted = weights_[channel] * channels[channel];
            reward += weighted;
            windowRaw_[channel] += channels[channel];
            windowWeighted_[channel] += weighted;
            episode_[stream * weights_.size() + channel] += weighted;
            cumulative_[channel] += weighted;
            Observe(stream, channel, weighted);
        }
        episodeReturns_[stream] += reward;
        discount_[stream] *= gamma_;
        ++windowSteps_;
    }

    /**
     * @brief Record the weighted channels and the scalar reward of the transition.
     * @param stream Agent or trajectory that produced the transition.
     * @param weightedChannels Contributions in task order, before any final task-level clamp.
     * @param learnerReward Reward stored in the rollout. Omit only for tasks using the sum of contributions.
     * @details The raw value is recovered as weighted / weight; it is unknown (NaN, a gap in
     * the studio) for a channel whose weight is zero.
     */
    void RecordWeighted(std::size_t stream, double const* weightedChannels,
        std::optional<double> learnerReward = std::nullopt)
    {
        RequireStream(stream);
        episodeReturns_[stream] += learnerReward ? *learnerReward
            : std::accumulate(weightedChannels, weightedChannels + weights_.size(), 0.0);
        for (std::size_t channel = 0; channel < weights_.size(); ++channel)
        {
            double const weighted = weightedChannels[channel];
            double const raw = weights_[channel] != 0.0 ? weighted / weights_[channel]
                                                        : std::numeric_limits<double>::quiet_NaN();
            windowRaw_[channel] += raw;
            windowWeighted_[channel] += weighted;
            episode_[stream * weights_.size() + channel] += weighted;
            cumulative_[channel] += weighted;
            Observe(stream, channel, weighted);
        }
        discount_[stream] *= gamma_;
        ++windowSteps_;
    }

    /** @brief Closes the episode of `stream`: its channel sums count in the episode means. */
    void EndEpisode(std::size_t stream)
    {
        RequireStream(stream);
        double const episodeReturn = episodeReturns_[stream];
        // The correlation counts an episode only when its return and every channel sum are
        // finite, so that all channels and the return are measured over the same episodes.
        bool correlated = std::isfinite(episodeReturn);
        for (std::size_t channel = 0; channel < weights_.size(); ++channel)
        {
            correlated = correlated && std::isfinite(episode_[stream * weights_.size() + channel]);
        }
        for (std::size_t channel = 0; channel < weights_.size(); ++channel)
        {
            double& sum = episode_[stream * weights_.size() + channel];
            double& discounted = discounted_[stream * weights_.size() + channel];
            if (correlated)
            {
                windowChannelReturn_[channel] += sum * episodeReturn;
                windowChannelSquares_[channel] += sum * sum;
                windowChannelSums_[channel] += sum;
            }
            windowEpisodes_[channel] += sum;
            windowDiscounted_[channel] += discounted;
            sum = 0.0;
            discounted = 0.0;
        }
        if (correlated)
        {
            windowReturnSquares_ += episodeReturn * episodeReturn;
            windowFiniteReturns_ += episodeReturn;
            ++windowCorrelated_;
        }
        completedReturns_ += episodeReturn;
        episodeReturns_[stream] = 0.0;
        discount_[stream] = 1.0;
        ++windowEpisodeCount_;
    }

    /**
     * @brief Drops the running episode of `stream` without counting it: the host abandoned it
     *        (it reset the environment between two rollouts).
     * @details Its steps stay in the step means and in the cumulative totals, which describe
     * what the learner received. Only the sums of the episode are discarded, so that the next
     * episode of the stream does not include the abandoned one.
     */
    void AbandonEpisode(std::size_t stream)
    {
        RequireStream(stream);
        for (std::size_t channel = 0; channel < weights_.size(); ++channel)
        {
            episode_[stream * weights_.size() + channel] = 0.0;
            discounted_[stream * weights_.size() + channel] = 0.0;
        }
        episodeReturns_[stream] = 0.0;
        discount_[stream] = 1.0;
    }
    /**
     * @brief Summary of the steps and episodes since the previous call, then a new window.
     * @details Episodes still running keep accumulating into the next window; the
     * cumulative totals never reset.
     */
    RewardSummary Summarize()
    {
        RewardSummary summary;
        summary.steps = windowSteps_;
        summary.episodes = windowEpisodeCount_;
        summary.episodeReturnMean = Mean(completedReturns_, windowEpisodeCount_);
        summary.channels.resize(weights_.size());
        for (std::size_t channel = 0; channel < weights_.size(); ++channel)
        {
            ChannelSummary& entry = summary.channels[channel];
            entry.stepMean = Mean(windowRaw_[channel], windowSteps_);
            entry.weightedStepMean = Mean(windowWeighted_[channel], windowSteps_);
            entry.episodeMean = Mean(windowEpisodes_[channel], windowEpisodeCount_);
            entry.cumulative = cumulative_[channel];
            std::size_t const finite = windowFinite_[channel];
            double const finiteMean = finite == 0 ? 0.0 : windowFiniteSums_[channel] / static_cast<double>(finite);
            entry.stepVariance = finite == 0
                ? 0.0
                : std::max(0.0, windowSquares_[channel] / static_cast<double>(finite) - finiteMean * finiteMean);
            entry.stepMinimum = finite == 0 ? 0.0 : windowMinimum_[channel];
            entry.stepMaximum = finite == 0 ? 0.0 : windowMaximum_[channel];
            entry.activeShare = Mean(static_cast<double>(windowActive_[channel]), windowSteps_);
            entry.absoluteStepMean = Mean(windowAbsolute_[channel], finite);
            entry.nonFinite = windowNonFinite_[channel];
            entry.discountedEpisodeMean = Mean(windowDiscounted_[channel], windowEpisodeCount_);
            entry.returnCorrelation = Correlation(channel);
            windowRaw_[channel] = 0.0;
            windowWeighted_[channel] = 0.0;
            windowEpisodes_[channel] = 0.0;
            windowSquares_[channel] = 0.0;
            windowFiniteSums_[channel] = 0.0;
            windowActive_[channel] = 0;
            windowAbsolute_[channel] = 0.0;
            windowNonFinite_[channel] = 0;
            windowFinite_[channel] = 0;
            windowDiscounted_[channel] = 0.0;
            windowChannelReturn_[channel] = 0.0;
            windowChannelSquares_[channel] = 0.0;
            windowChannelSums_[channel] = 0.0;
        }
        windowSteps_ = 0;
        windowEpisodeCount_ = 0;
        completedReturns_ = 0.0;
        windowReturnSquares_ = 0.0;
        windowFiniteReturns_ = 0.0;
        windowCorrelated_ = 0;
        return summary;
    }

    /** @brief Weighted channel sums of the window being collected (the live status shows them). */
    std::vector<double> const& WindowWeighted() const noexcept { return windowWeighted_; }
    std::size_t WindowSteps() const noexcept { return windowSteps_; }
    std::size_t WindowEpisodes() const noexcept { return windowEpisodeCount_; }

private:
    static double Mean(double sum, std::size_t count) noexcept
    {
        return count == 0 ? 0.0 : sum / static_cast<double>(count);
    }

    /** @brief The analyzer's figures of one weighted value of `channel` recorded for `stream`. */
    void Observe(std::size_t stream, std::size_t channel, double weighted) noexcept
    {
        if (!std::isfinite(weighted))
        {
            ++windowNonFinite_[channel];
            return;
        }
        if (windowFinite_[channel] == 0)
        {
            windowMinimum_[channel] = weighted;
            windowMaximum_[channel] = weighted;
        }
        windowMinimum_[channel] = std::min(windowMinimum_[channel], weighted);
        windowMaximum_[channel] = std::max(windowMaximum_[channel], weighted);
        ++windowFinite_[channel];
        windowFiniteSums_[channel] += weighted;
        windowSquares_[channel] += weighted * weighted;
        windowAbsolute_[channel] += std::abs(weighted);
        windowActive_[channel] += weighted != 0.0 ? 1 : 0;
        discounted_[stream * weights_.size() + channel] += discount_[stream] * weighted;
    }

    /** @brief Pearson correlation of the episode sums of `channel` with the episode returns of the window. */
    double Correlation(std::size_t channel) const noexcept
    {
        if (windowCorrelated_ < 2)
        {
            return 0.0;
        }
        double const count = static_cast<double>(windowCorrelated_);
        double const channelMean = windowChannelSums_[channel] / count;
        double const returnMean = windowFiniteReturns_ / count;
        double const covariance = windowChannelReturn_[channel] / count - channelMean * returnMean;
        double const channelVariance = windowChannelSquares_[channel] / count - channelMean * channelMean;
        double const returnVariance = windowReturnSquares_ / count - returnMean * returnMean;
        double const scale = std::sqrt(std::max(0.0, channelVariance) * std::max(0.0, returnVariance));
        // Below this spread the sums are constant up to rounding: no correlation to speak of.
        if (!(scale > 1e-12))
        {
            return 0.0;
        }
        return std::clamp(covariance / scale, -1.0, 1.0);
    }

    void RequireStream(std::size_t stream) const
    {
        if (stream >= streams_)
        {
            throw std::out_of_range("PPOKit reward ledger: stream " + std::to_string(stream) + " out of "
                + std::to_string(streams_));
        }
    }

    std::vector<double> weights_;
    std::size_t streams_;
    /** @brief Weighted channel sums of the running episode of each stream. */
    std::vector<double> episode_;
    std::vector<double> episodeReturns_;
    double completedReturns_ = 0.0;
    std::vector<double> windowRaw_;
    std::vector<double> windowWeighted_;
    std::vector<double> windowEpisodes_;
    std::vector<double> cumulative_;
    std::size_t windowSteps_ = 0;
    std::size_t windowEpisodeCount_ = 0;
    /** @brief Analyzer figures of the window, per channel (finite weighted values only). */
    std::vector<double> windowSquares_;
    std::vector<double> windowMinimum_;
    std::vector<double> windowMaximum_;
    std::vector<std::size_t> windowActive_;
    std::vector<double> windowAbsolute_;
    std::vector<std::size_t> windowNonFinite_;
    std::vector<std::size_t> windowFinite_;
    std::vector<double> windowFiniteSums_ = std::vector<double>(weights_.size(), 0.0);
    /** @brief Discounted sums of the running episode of each stream, and the discount of its next step. */
    std::vector<double> discounted_;
    std::vector<double> discount_;
    std::vector<double> windowDiscounted_;
    double gamma_ = 1.0;
    /** @brief Sums of the window's completed episodes for the correlation with their return. */
    std::vector<double> windowChannelReturn_;
    std::vector<double> windowChannelSquares_;
    std::vector<double> windowChannelSums_ = std::vector<double>(weights_.size(), 0.0);
    double windowReturnSquares_ = 0.0;
    double windowFiniteReturns_ = 0.0;
    std::size_t windowCorrelated_ = 0;
};

} // namespace ppokit::runtime
