// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/runtime/step_outcome.hpp
 * @brief What a game says after each step: its reward, and whether its episode goes on.
 * @details The part of the collection that a game writes itself, without the learning engine.
 */
#pragma once

#include "ppokit/runtime/step_end.hpp"

namespace ppokit::runtime {

/** @brief Result of one task step. */
template<typename Scalar>
struct StepOutcome final
{
    /** @brief Total (weighted) reward of the step. */
    Scalar reward{};
    StepEnd end = StepEnd::Running;
};

} // namespace ppokit::runtime
