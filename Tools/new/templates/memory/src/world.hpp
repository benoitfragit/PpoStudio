// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file world.hpp
 * @brief The world of @NAME@: what the environment publishes after each step for the viewer
 *        and the replays, and what the Visualiseur reads. task.json "world" declares the same
 *        group.
 * @details The world shows what the policy cannot see: which side the lamp showed stays in
 * it for the whole episode, while the observation holds it at the first step only.
 */
#pragma once

#include <cstddef>

namespace @NAME@_world {

/** @brief Name of the group: the port of a frame and of the observer. */
inline constexpr char RunnerGroup[] = "runner";

/** @brief Sides, as the world writes them: of the lamp, and of the door taken (None before the doors). */
inline constexpr float LeftSide = -1.F;
inline constexpr float NoSide = 0.F;
inline constexpr float RightSide = 1.F;

/**
 * @brief Values of "runner": the cell it stands on, the cells of the corridor, the side the
 *        lamp showed, 1 while the lamp is lit, the door taken, 1 when it was the right one.
 */
enum RunnerValue : std::size_t
{
    RunnerCell,
    CorridorCells,
    LampSide,
    LampLit,
    DoorTaken,
    DoorCorrect,
    RunnerValues
};

inline constexpr std::size_t RunnerOffset = 0;
inline constexpr std::size_t Size = RunnerOffset + RunnerValues;

} // namespace @NAME@_world
