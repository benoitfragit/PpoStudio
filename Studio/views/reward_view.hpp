// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The page Rewards: what each reward adds up to over an episode, and what the agent is judged on.
 * @details The estimates come from the game played at random (reward_estimate.hpp), which the window starts and reads.
 * They arrive about a second after the page: their room is there from the first frame.
 */
#pragma once

#include "task_view.hpp"

#include "ppokit/editor/reward_estimate.hpp"

#include <string>

namespace ppokit::studio {

/** @brief What the page of the rewards shows, beside the task. */
struct RewardModel final
{
    /** @brief Whether the weights are changed here: a program of its own reads them where it wants. */
    bool editable = false;
    /** @brief Whether a program runs: the weights are then changed on the Progress page. */
    bool running = false;
    /** @brief What random play measured; null before, and when the game cannot be played. */
    editor::RewardProbe const* probe = nullptr;
    /** @brief Whether the game could not be played at random: no measure will come before it changes. */
    bool refused = false;
    /** @brief Discount of the training. */
    double gamma = 0.0;
    /** @brief The weights the next Train takes, or those the training keeps; empty when nothing differs. */
    std::string pending;
};

/** @brief What the page of the rewards keeps between two frames. */
struct RewardViewState final
{
    /** @brief The reward whose weight is being typed (none: empty), and what is typed. */
    std::string typed;
    double weight = 0.0;
    /** @brief Steps of the longest episode, for the estimates: the longest one played until another is typed. */
    double longestEpisode = 0.0;
};

/** @brief What was asked on the page of the rewards in a frame. */
struct RewardClick final
{
    /** @brief In the header. */
    TaskAction header = TaskAction::None;
    /** @brief The entry to add, to edit or to delete: its dialog opens. */
    std::optional<editor::TaskEdit> edit;
    /** @brief The reward whose weight is to be saved: it is RewardViewState::weight. Empty for none. */
    std::string changed;
    /** @brief A weight lost the keyboard, another one took it: in one click, both. */
    bool left = false;
    bool entered = false;
    /** @brief The longest episode is to be kept: it was typed, or put back. */
    bool keepLongest = false;
    /** @brief The links to the Evaluation page and to the rewards of the Progress page. */
    bool evaluation = false;
    bool progress = false;
};

/**
 * @brief "It is rewarded for": the rewards, their weights and what each one adds up to over the longest episode; then
 *        "It is judged on": the metrics of an episode, which the suites of the evaluation compare.
 */
RewardClick DrawRewards(TaskModel const& model, TaskViewState& state, RewardModel const& rewards, RewardViewState& typed);

} // namespace ppokit::studio
