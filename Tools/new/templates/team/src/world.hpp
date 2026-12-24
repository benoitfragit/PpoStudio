// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file world.hpp
 * @brief The world of @NAME@: what the environment publishes after each step for the viewer
 *        and the replays, and what the Visualiseur reads. task.json "world" declares the same
 *        groups, in the same order.
 * @details The world of a team has one row per agent. Each row holds the agent's own place
 * ("agent") and a copy of what belongs to the whole team ("targets", "score"): a view reads
 * the team's part in the first row. The policy never sees the world.
 */
#pragma once

#include <cstddef>

namespace @NAME@_world {

/** @brief Names of the groups: the ports of a frame and of the observer. */
inline constexpr char AgentGroup[] = "agent";
inline constexpr char TargetsGroup[] = "targets";
inline constexpr char ScoreGroup[] = "score";

/** @brief Targets a row can hold: the largest team. */
inline constexpr std::size_t TargetCapacity = 3;

/** @brief Values of "agent": its place in the arena ([-1, 1] on both axes), 1 when present, 1 when crowded. */
enum AgentValue : std::size_t
{
    AgentX,
    AgentY,
    AgentPresent,
    AgentCrowded,
    AgentValues
};

/** @brief Values of one target of "targets": its place, 1 when an agent covers it, 1 when it exists. */
enum TargetValue : std::size_t
{
    TargetX,
    TargetY,
    TargetCovered,
    TargetShown,
    TargetValues
};

/**
 * @brief Values of "score": targets covered, targets of the episode, steps played, steps
 *        allowed, and the distance within which an agent covers a target.
 */
enum ScoreValue : std::size_t
{
    CoveredCount,
    TargetCount,
    Step,
    StepLimit,
    CoverRadius,
    ScoreValues
};

/** @brief Places of the groups in an agent's world row. */
inline constexpr std::size_t AgentOffset = 0;
inline constexpr std::size_t TargetsOffset = AgentOffset + AgentValues;
inline constexpr std::size_t TargetsSize = TargetCapacity * TargetValues;
inline constexpr std::size_t ScoreOffset = TargetsOffset + TargetsSize;
inline constexpr std::size_t Size = ScoreOffset + ScoreValues;

} // namespace @NAME@_world
