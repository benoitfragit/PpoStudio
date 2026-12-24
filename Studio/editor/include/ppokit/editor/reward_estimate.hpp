// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file reward_estimate.hpp
 * @brief What each reward can add up to over one episode, before any training.
 * @details task.json names the rewards and their weights, not how many points the game gives nor
 * when. `ppokit-run rewards --probe` therefore plays the environment at random for a moment and
 * reports, for each channel, the points it saw and the steps that gave them. From that, the
 * weight, gamma and the longest episode, EstimateReward gives the sum over an episode and what
 * is left of it seen from the first step. It is an estimate: how often a reward comes is the
 * frequency of random play, and a reward given once is counted at the last step.
 */
#pragma once

#include "ppokit/schema/project.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::editor {

/** @brief When the game gives a reward, as random play saw it. */
enum class RewardTiming
{
    /** @brief Not once: nothing can be said of it. */
    NeverSeen,
    EveryStep,
    Sometimes,
    /** @brief Never twice in an episode, but not always at its end (a door opened). */
    Once,
    /** @brief Only at the step that ends an episode. */
    AtTheEnd,
};

/** @brief One channel over the episodes played at random, without its weight. */
struct RewardSample final
{
    std::string name;
    /** @brief Steps played, all agents together, and those of them that were the last
     *         one of an agent in an episode (it is over for the team, or the agent is lost). */
    std::size_t steps = 0;
    std::size_t endSteps = 0;
    /** @brief Steps that gave points, and those of them that ended an episode. */
    std::size_t given = 0;
    std::size_t givenAtTheEnd = 0;
    /** @brief Most steps of one episode that gave points to the same agent. */
    std::size_t mostTimes = 0;
    /** @brief Episodes in which it was given, to any agent. */
    std::size_t episodes = 0;
    /** @brief Steps whose value was not a finite number: they are in no other figure. */
    std::size_t notFinite = 0;
    /** @brief Sum of the points, the part of the steps that ended an episode, the least and most given at once. */
    double points = 0.0;
    double pointsAtTheEnd = 0.0;
    double least = 0.0;
    double most = 0.0;
    /** @brief task.json "potential": the channel is a potential, not points. */
    bool potential = false;
};

/** @brief What `ppokit-run rewards --probe` reports. */
struct RewardProbe final
{
    std::vector<RewardSample> channels;
    std::size_t episodes = 0;
    /** @brief The longest episode played to its end, in steps; when none ended, the steps played. */
    std::size_t longestEpisode = 0;
    /** @brief The game itself cut the longest episode: longestEpisode is then its time limit. */
    bool reachedTimeLimit = false;
};

/** @brief One reward over the longest episode. */
struct RewardEstimate final
{
    RewardTiming timing = RewardTiming::NeverSeen;
    /** @brief Weighted points each time the reward is given (mean). */
    double each = 0.0;
    /** @brief The least and the most of them, weighted. */
    double least = 0.0;
    double most = 0.0;
    /** @brief Weighted points over the episode, without gamma. */
    double sum = 0.0;
    /** @brief The same sum seen from the first step: points k steps ahead count gamma^k. */
    double fromStart = 0.0;
};

/** @brief When `sample` was given. */
RewardTiming TimingOf(RewardSample const& sample) noexcept;

/**
 * @brief Estimates one reward over an episode of `steps` steps.
 * @details A reward given once counts as such, when it is given. For another one, the points of the last step
 * (a crash that shares its channel with a cost of each step) are counted once, the others at each step.
 * @param gamma Discount of the training, within [0, 1].
 */
RewardEstimate EstimateReward(RewardSample const& sample, double weight, double gamma, std::size_t steps) noexcept;

/** @brief The probe as one line of JSON ("ppokit.reward-probe/1"). */
std::string RewardProbeJson(RewardProbe const& probe);

/** @brief Reads RewardProbeJson. @throws std::runtime_error when `text` is not one. */
RewardProbe ParseRewardProbe(std::string const& text);

/**
 * @brief The probe among the lines a program printed: a game may print lines of its own.
 * @return Nothing when no line holds a probe.
 */
std::optional<RewardProbe> FindRewardProbe(std::vector<std::string> const& lines);

/** @brief The longest episode typed on the Task page (checkpoints/reward_estimate.json); nothing when none was. */
std::optional<std::size_t> SavedLongestEpisode(schema::Project const& project);

/**
 * @brief Keeps the longest episode typed on the Task page; nothing forgets it.
 * @throws std::runtime_error when the file cannot be written.
 */
void SaveLongestEpisode(schema::Project const& project, std::optional<std::size_t> steps);

} // namespace ppokit::editor
