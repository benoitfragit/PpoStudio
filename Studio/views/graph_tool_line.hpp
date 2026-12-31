// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The one line of tools over the canvas of the network editor.
 * @details On the left the network shown, "Add block" and what changes the drawing; at the right end the zoom.
 * It only draws and says what was clicked: GraphEditorView does it. Every tool keeps its place, usable or not.
 */
#pragma once

#include "ppokit/editor/graph_document.hpp"

#include <imgui.h>

#include <optional>
#include <string>

namespace ppokit::studio {

/** @brief What the line shows. */
struct GraphTools final
{
    editor::Network network = editor::Network::Actor;
    /** @brief Why the network cannot be changed: what changes it is dimmed and says so. Empty when it can. */
    std::string locked;
    /** @brief A block or a wire is selected. */
    bool selection = false;
    bool canUndo = false;
    bool canRedo = false;
    /** @brief The critic of a team is shown: what it sees of the team has its button. */
    bool teamOffered = false;
    /** @brief The panel shows the blocks to add, or the team critic: the button that opens it is lit. */
    bool blocksShown = false;
    bool teamShown = false;
    /** @brief 1 for 100 %. */
    float zoom = 1.F;
};

/** @brief One tool of the line. */
enum class GraphTool
{
    AddBlock,
    Remove,
    Undo,
    Redo,
    TeamCritic,
    ZoomOut,
    ZoomReset,
    ZoomIn,
    Fit,
};

/** @brief What was clicked in this frame. */
struct GraphToolClick final
{
    std::optional<editor::Network> network;
    std::optional<GraphTool> tool;
};

/** @brief Middles of the buttons drawn last, in screen pixels, for headless input tests. */
struct GraphToolPlaces final
{
    ImVec2 addBlock{};
    ImVec2 remove{};
    /** @brief Zero when the button is not drawn. */
    ImVec2 teamCritic{};
};

/** @brief Draws the line in the current window, over its whole width. */
GraphToolClick DrawGraphTools(GraphTools const& tools, GraphToolPlaces& places);

} // namespace ppokit::studio
