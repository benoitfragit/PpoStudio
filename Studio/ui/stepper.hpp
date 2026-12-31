// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Where a form in several steps is: the names of its steps on one line, the done ones ticked.
 */
#pragma once

#include <imgui.h>

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::studio {

/**
 * @brief Draws the steps on one line; a click on one that can be shown asks for it.
 * @param names Names of the steps, in order.
 * @param shown Position of the step shown.
 * @param reachable Number of steps that can be shown: those done, and the one after them.
 * @return The step clicked in this frame, if any.
 */
std::optional<std::size_t> Stepper(std::vector<std::string> const& names, std::size_t shown, std::size_t reachable);

/** @brief Height Stepper takes, in pixels. */
float StepperHeight();

} // namespace ppokit::studio
