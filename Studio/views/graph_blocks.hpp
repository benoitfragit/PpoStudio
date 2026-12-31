// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief What the parts of the network editor read of a block: its pins, what it gives, its place in the graph.
 */
#pragma once

#include "graph_edits.hpp"

#include <imgui.h>

#include <cstddef>
#include <string>
#include <vector>

namespace ppokit::studio {

/** @brief Actor, critic and observers each have their own canvas. */
inline constexpr std::size_t NetworkCount = 3;
/** @brief Place of a network in the arrays that hold something for each. */
int NetworkIndex(editor::Network network) noexcept;

/** @brief The block `name` of a network, or null. */
editor::EditorNode const* FindNode(editor::GraphDocument const& document, editor::Network network,
    std::string const& name);

/** @brief A boolean parameter such as "keys"; false when absent or not a boolean. */
bool FlagParameter(editor::EditorNode const& node, char const* key);

/**
 * @brief Whether a block draws an output pin: heads and observer components have none; on the canvas of the
 *        observers only the inputs feed others.
 */
bool HasOutputPin(editor::Network network, editor::BlockInfo const* info) noexcept;
/** @brief The input pins of a block, in order; the last one of a Concat or of an Add is free for a new wire. */
std::vector<std::string> InputPortsOf(GraphEdits const& edits, editor::EditorNode const& node);
/** @brief Port as stored in a wire: the single port "in" is written without a name. */
std::string StoredPort(std::string const& port);
/** @brief Number of an input such as "in2" (a Concat, an Add); 0 for any other port. */
std::size_t PortNumber(std::string const& port);

/** @brief What a block gives ("vector[32]"); empty while the network does not validate. */
std::string ShapeText(editor::Validation const& validation, editor::Network network, std::string const& node);
/** @brief How to read the output of a block that lays it out ("8 filters x 36 positions"), or nothing. */
std::string LayoutText(editor::Validation const& validation, editor::Network network, std::string const& node);

/** @brief Text of a fault, in the amber of "to fix". */
ImVec4 FaultText() noexcept;

} // namespace ppokit::studio
