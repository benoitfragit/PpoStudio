// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief A choice among a few, all in sight: the parts of a page, the networks, the suites.
 */
#pragma once

#include <imgui.h>

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::studio {

/** @brief One of the choices of Segments. */
struct Segment final
{
    std::string label;
    /** @brief Tooltip: what the choice shows. */
    std::string help;
    /** @brief A dot after the name: something is to look at there. */
    bool marked = false;
};

/**
 * @brief Draws the choices side by side in one frame, the chosen one tinted; a list to open when they do not fit the line.
 * @param id ImGui identifier of the control.
 * @param chosen Position of the choice made.
 * @return The choice clicked in this frame when it is another one.
 */
std::optional<std::size_t> Segments(char const* id, std::vector<Segment> const& choices, std::size_t chosen);

/** @brief Width Segments takes, in pixels, when it is drawn side by side. */
float SegmentsWidth(std::vector<Segment> const& choices);

/** @brief Middle of a choice of the control drawn last, in screen coordinates; the middle of the list when they did not fit. */
ImVec2 SegmentCenter(std::size_t index);

} // namespace ppokit::studio
