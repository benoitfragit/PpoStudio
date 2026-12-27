// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/algorithms/starting_point.hpp
 * @brief What a training that improves a copy starts from (training.json "improve", schema::Improvement).
 * @details The actor of the copy decides, but how much it explores is set again: a copy learned with the squared loss
 * never learned a deviation, and one learned with the likelihood holds that of its teacher, often none.
 */
#pragma once

#include "ppokit/algorithms/algorithm.hpp"
#include "ppokit/algorithms/replay_memory.hpp"
#include "ppokit/demonstrations/demonstrations.hpp"
#include "ppokit/graph/graph.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <stdexcept>
#include <vector>

namespace ppokit::algorithms {

/** @brief The policy file "improve" names. @throws std::runtime_error when it is not there. */
inline std::filesystem::path StartingPolicy(AlgorithmSetup const& setup)
{
    std::filesystem::path const file = setup.project / std::filesystem::u8path(setup.plan.improvement.policy);
    if (!std::filesystem::is_regular_file(file))
    {
        throw std::runtime_error("training.json: improve.policy: there is no file " + file.string()
            + ": ppokit-run improve puts the copy there");
    }
    return file;
}

/**
 * @brief Gives every state the same deviation: the one of "improve", a share of half the range of each command, within the
 *        limits the training keeps it in (beyond those of the head it would have no gradient, and stay there).
 * @param axes The component of the action of each output of `head`.
 */
inline void ResetDeviations(graph::HeadNode& head, std::vector<std::size_t> const& axes, AlgorithmSetup const& setup)
{
    bool const byState = head.StateDependentLogStd();
    if (byState) std::fill(head.LogStdLayer()->Weights().value.begin(), head.LogStdLayer()->Weights().value.end(), 0.F);
    core::PpoSettings const ppo = setup.plan.Settings();
    double const lowest = byState ? head.LogStdBounds().minimum : ppo.minimumLogStd;
    double const highest = byState ? head.LogStdBounds().maximum : ppo.maximumLogStd;
    std::vector<float>& logDeviations = byState ? head.LogStdLayer()->Biases().value : head.LogStd().value;
    for (std::size_t output = 0; output < axes.size(); ++output)
    {
        double scale = 1.0;
        for (schema::ActionGroup const& group : setup.task.actions)
        {
            bool const holds = axes[output] >= group.offset && axes[output] < group.offset + group.Size();
            // The output of a tanh is already a share of the range.
            if (holds && group.mapping == schema::ActionMapping::Clip) scale = 0.5 * (group.upperBound - group.lowerBound);
        }
        logDeviations[output] = static_cast<float>(std::clamp(std::log(setup.plan.improvement.deviation * scale), lowest, highest));
    }
}

/**
 * @brief The demonstrations as the first steps of a replay memory. Their share falls by itself as the agent plays.
 * @details The state after the last decision of an episode is not in the file: that decision is left out, unless it
 * ended the game, which leaves no state after it. An action is kept as the algorithm keeps its own: on [-1, 1].
 * @throws std::runtime_error for demonstrations without rewards, or too many for the memory.
 */
inline void RememberDemonstrations(demonstrations::Demonstrations const& lines, schema::TaskSchema const& task,
    std::size_t capacity, ReplayMemory& memory)
{
    for (schema::RewardChannel const& channel : task.rewards)
    {
        if (channel.potential)
        {
            throw std::runtime_error("the reward " + channel.name + " is a potential (task.json): a training pays how much it changes, and the "
                "demonstrations hold its value. Write \"demonstrations\": false in \"improve\" of training.json to start from the copy alone");
        }
    }
    for (demonstrations::File const& file : lines.Files())
    {
        if (!file.tellsRewards)
        {
            throw std::runtime_error(file.path.filename().string() + ": " + file.withoutRewards + ". Record it again (ppokit-run demonstrate), correct it, or write \"demonstrations\": false "
                "in \"improve\" of training.json to start from the copy alone");
        }
    }
    if (lines.Lines() > capacity)
    {
        throw std::runtime_error("training.json: sac.replay_steps: a memory of " + std::to_string(capacity)
            + " steps does not hold the " + std::to_string(lines.Lines()) + " decisions of the demonstrations: raise it");
    }
    std::vector<float> action(task.actionSize);
    for (demonstrations::Episode const& episode : lines.Episodes())
    {
        for (std::size_t line = episode.first; line < episode.first + episode.lines; ++line)
        {
            bool const last = line + 1 == episode.first + episode.lines;
            if (last && !lines.Ended(line)) continue;
            for (schema::ActionGroup const& group : task.actions)
            {
                for (std::size_t axis = group.offset; axis < group.offset + group.Size(); ++axis)
                {
                    action[axis] = static_cast<float>(
                        2.0 * (lines.Command(line)[axis] - group.lowerBound) / (group.upperBound - group.lowerBound) - 1.0);
                }
            }
            memory.Add(0, lines.Observation(line), action.data(), lines.Reward(line), last ? nullptr : lines.Observation(line + 1));
        }
    }
}

} // namespace ppokit::algorithms
