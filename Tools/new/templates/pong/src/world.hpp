// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file world.hpp
 * @brief The world of @NAME@: what the environment publishes after each step for the viewer
 *        and the replays, and what the Visualiseur reads. task.json "world" declares the same
 *        groups, in the same order.
 * @details The world is not the observation: the policy never sees it. It is the court in
 * its own units (the unit square, y upwards), so that a view draws it without knowing how
 * the observation is scaled.
 */
#pragma once

#include <cstddef>

namespace @NAME@_world {

/** @brief Names of the groups: the ports of a frame and of the observer. */
inline constexpr char BallGroup[] = "ball";
inline constexpr char PaddleGroup[] = "paddle";
inline constexpr char ScoreGroup[] = "score";

/** @brief Values of "ball": its centre. */
enum BallValue : std::size_t
{
    BallX,
    BallY,
    BallValues
};

/** @brief Values of "paddle": its centre along the bottom edge and half its width. */
enum PaddleValue : std::size_t
{
    PaddleX,
    PaddleHalfWidth,
    PaddleValues
};

/** @brief Values of "score": returns so far, returns of a success, 1 on the step that lost the ball. */
enum ScoreValue : std::size_t
{
    Hits,
    GoalHits,
    Missed,
    ScoreValues
};

/** @brief Places of the groups in the world row. */
inline constexpr std::size_t BallOffset = 0;
inline constexpr std::size_t PaddleOffset = BallOffset + BallValues;
inline constexpr std::size_t ScoreOffset = PaddleOffset + PaddleValues;
inline constexpr std::size_t Size = ScoreOffset + ScoreValues;

} // namespace @NAME@_world
