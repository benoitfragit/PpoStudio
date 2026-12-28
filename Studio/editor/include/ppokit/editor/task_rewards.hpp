// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file task_rewards.hpp
 * @brief Changing the reward weights of task.json, and giving the changed ones to the next training.
 * @details The weights are compiled into the environment library, and a resumed training keeps
 * those of its checkpoint: a change of task.json alone does nothing before a rebuild. The Studio
 * therefore gives weights to `ppokit-run train --reward-weights`: a training from zero gets every
 * weight task.json declares, a resumed one those changed in the Studio since it last trained.
 * The names of the latter wait in checkpoints/reward_weights.json. Any other difference with the
 * checkpoint (a weight changed live, a hand edit) is kept by the training, and shown.
 * A reward computed by the project has its weight in compute.json; one computed in place of a
 * reward of the game keeps the one of task.json.
 */
#pragma once

#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::editor {

/** @brief A reward whose weight in task.json is not the one of the checkpoint. */
struct RewardWeightChange final
{
    std::string channel;
    /** @brief Its label, or its name without one. */
    std::string label;
    /** @brief The weight of the checkpoint; nothing when it does not say. */
    std::optional<double> trained;
    /** @brief The weight of task.json. */
    double wanted = 0.0;
    /** @brief The next training takes the weight of task.json; otherwise it keeps the one of the checkpoint. */
    bool taken = false;
};

/**
 * @brief The text of task.json with the weight of one reward changed; everything else is kept.
 * @param source File name quoted in error messages.
 * @throws std::runtime_error when the channel does not exist or the weight is not finite.
 */
std::string WithRewardWeight(std::string const& taskText, std::string const& source, std::string const& channel, double weight);

/** @brief The same for a reward that compute.json adds. @param task What the game writes. */
std::string WithComputedRewardWeight(std::string const& computeText, std::string const& source, std::string const& channel, double weight,
    schema::TaskSchema const& task);

/** @brief Whether the weight of a reward is in the compute.json of `project`, not in task.json. */
bool WeightInCompute(schema::Project const& project, std::string const& channel);

/**
 * @brief Changes the weight of a reward in the file of `project` that holds it, task.json or compute.json
 *        (atomically). A weight that is already there writes nothing in it.
 * @throws std::runtime_error as WithRewardWeight, or when a file cannot be read or written;
 *         the file is then unchanged.
 */
void SaveRewardWeight(schema::Project const& project, std::string const& channel, double weight);

/**
 * @brief The rewards whose weight differs between task.json and the checkpoint, in order; none
 *        without a checkpoint.
 * @param fresh The next training starts from zero.
 */
std::vector<RewardWeightChange> RewardWeightChanges(schema::Project const& project, schema::TaskSchema const& task, bool fresh);

/**
 * @brief Writes the file to give to `train --reward-weights`.
 * @return The file, or nothing when there is no weight to give.
 * @throws std::runtime_error when a file cannot be read or written.
 */
std::optional<std::filesystem::path> WriteRewardWeightsForTraining(
    schema::Project const& project, schema::TaskSchema const& task, bool fresh);

/** @brief The training has the weights it was given (its checkpoint holds them): none waits any more. */
void RewardWeightsTaken(schema::Project const& project) noexcept;

} // namespace ppokit::editor
