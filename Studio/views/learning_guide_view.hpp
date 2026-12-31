// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief "How it learns" on the Overview: the steps of one update drawn as boxes, and the diagram of a team.
 */
#pragma once

#include "overview_view.hpp"

#include <cstddef>

namespace ppokit::studio {

/**
 * @brief Draws the steps of an update with the numbers of the project, then what MAPPO changes for a team.
 * @param guide What to draw; its pipeline is not empty.
 * @param chosen Position of the step explained under the boxes; a click on another one changes it.
 */
void DrawLearningGuide(OverviewGuide const& guide, std::size_t& chosen);

} // namespace ppokit::studio
