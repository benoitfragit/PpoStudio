// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The lines of the narrow panel beside the network: a name on the left, its value in one column on the right.
 * @details The lists of settings of the pages (settings_rows.hpp) put the value under its name when the room is as
 * narrow as this panel; here both stay on one line, and what a setting does is behind its "?".
 */
#pragma once

#include <string>

namespace ppokit::studio {

/** @brief What the name of a line says beside itself. */
enum class PanelNameState
{
    Plain,
    /** @brief Amber: what the field holds is refused. */
    Refused,
};

/**
 * @brief Draws the name of a setting; the next item is its field: it starts in the column of the values and takes
 *        the width left.
 * @param help What the setting does, behind a "?"; nullptr for a name that says it all.
 */
void PanelName(char const* name, char const* help = nullptr, PanelNameState state = PanelNameState::Plain);

/** @brief A line that is only read: its name, and its value, on several lines in its column when it is long. */
void PanelValue(char const* name, std::string const& value, char const* help = nullptr);

} // namespace ppokit::studio
