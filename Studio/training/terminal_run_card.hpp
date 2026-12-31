// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The card of a training started from a terminal that the Studio follows and steers (Progress > "...").
 */
#pragma once

#include <cstdint>

namespace ppokit::studio {

/** @brief What was clicked on the card. */
enum class TerminalRunClick : std::uint8_t
{
    None,
    /** @brief The argument that gives the run to the Studio goes to the clipboard. */
    Copy,
    Stop,
    Disconnect,
};

/**
 * @brief Draws the card.
 * @param connected The run joined the Studio; else it waits for a command with its argument.
 */
TerminalRunClick DrawTerminalRun(bool connected);

} // namespace ppokit::studio
