// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The line under the canvas of the network editor: whether the network trains, and what was just said.
 * @details It is always one line high, whatever it says: the canvas over it never moves. The state is on the left,
 * the last message on the right; what does not fit ends with "..." and is whole in its tooltip.
 */
#pragma once

#include "ppokit/editor/run_health.hpp"

#include <imgui.h>

#include <string>

namespace ppokit::studio {

/** @brief What the line says. */
struct GraphState final
{
    /** @brief Color of the dot: green when the network trains as drawn, amber when something is to fix. */
    editor::Health health = editor::Health::Good;
    /** @brief The state ("Ready to train.", "Block gru_1, in: input port is not wired."). */
    std::string sentence;
    /** @brief More about it, in the tooltip; empty for nothing more. */
    std::string detail;
    /** @brief The problem is about a place of the drawing: "Show" goes there. */
    bool showable = false;
    /** @brief What the last action gave, or why the network cannot be changed; empty for nothing. */
    std::string message;
    /** @brief The message says why something was not done: it is drawn in the amber of what is to fix. */
    bool refusal = false;
    /** @brief The file changed under a drawing that is not saved: the page offers to open the file instead. */
    bool offerFile = false;
};

/** @brief What was clicked in the line. */
enum class GraphStateClick
{
    None,
    /** @brief Go to the place of the problem. */
    Show,
    /** @brief Open the file and lose the drawing. */
    TakeFile,
};

/** @brief Height of the line, in pixels: the same whatever it says. */
float GraphStateHeight();

/**
 * @brief Draws the line, `width` pixels wide.
 * @param takeFile Receives the middle of "Open the file and lose this drawing", in screen pixels; zero when not offered.
 */
GraphStateClick DrawGraphState(GraphState const& state, float width, ImVec2& takeFile);

} // namespace ppokit::studio
