// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief What the views of the page Progress draw alike: the line over a curve.
 */
#pragma once

#include "ppokit/editor/ppo_help.hpp"
#include "ppokit/editor/run_health.hpp"

#include <string>

namespace ppokit::studio {

/**
 * @brief Ends the line of the title of the card just opened (BeginCard): a faint remark after the title, cut to the
 *        room there is and whole in its tooltip, and the last value of the curve at the right end.
 */
void TitleValue(std::string const& value, std::string const& remark = {}, editor::Health health = editor::Health::Unknown);

/**
 * @brief The line over a curve that shares its card with others: its name, its "?", its last value at the right end.
 * @param name Plain name of what the curve shows.
 * @param help The explanation behind the "?", with the technical name; nullptr for none.
 */
void CurveName(char const* name, editor::HelpEntry const* help, std::string const& value = {});

} // namespace ppokit::studio
