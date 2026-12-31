// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The Console page: what the programs write, filtered by subject and by a search.
 * @details It only draws: the caller owns the lines and empties them when the page asks for it.
 */
#pragma once

#include "ppokit/editor/console_lines.hpp"

#include <array>

namespace ppokit::studio {

/** @brief What the page lists, and how: kept by the caller from one frame to the next. */
struct ConsoleState final
{
    editor::ConsoleFilter filter = editor::ConsoleFilter::All;
    /** @brief Text of the search field. */
    std::array<char, 96> search{};
    /** @brief The last line stays in view while the program writes. */
    bool follow = true;
};

/** @brief What the user asked in this frame. */
struct ConsoleClick final
{
    /** @brief Empty the console. */
    bool clear = false;
};

/** @brief Draws the page in the current window, down to its bottom. */
ConsoleClick DrawConsole(editor::ConsoleLog const& log, ConsoleState& state);

} // namespace ppokit::studio
