// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/runtime/step_end.hpp
 * @brief Whether an episode goes on after a step, really ended, or was stopped from outside.
 */
#pragma once

#include <cstdint>

namespace ppokit::runtime {

/** @brief How a transition relates to the end of its episode. */
enum class StepEnd : std::uint8_t
{
    /** @brief The episode continues. */
    Running,
    /** @brief The episode really ended (crash, landing, mission outcome): the future is worth zero. */
    Terminated,
    /** @brief The episode was stopped from outside (time limit): the future still had value. */
    Truncated,
};

/** @brief True when the transition is the last one of its episode. */
constexpr bool EndsEpisode(StepEnd end) noexcept
{
    return end != StepEnd::Running;
}

} // namespace ppokit::runtime
