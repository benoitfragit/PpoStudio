// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/team_critic_panel.hpp
 * @brief "Team critic", in the panel of the network editor: what the critic of a team sees.
 * @details Draws an editor::TeamCriticForm and returns the change the user asked for; the editor
 * applies it, with its undo history. Drawing needs a current ImGui context, nothing else.
 */
#pragma once

#include "ppokit/editor/team_critic.hpp"

#include <imgui.h>

#include <map>
#include <optional>
#include <string>

#include <nlohmann/json.hpp>

namespace ppokit::studio {

class TeamCriticPanel final
{
public:
    /**
     * @brief Draws the fields.
     * @return The keys of the section to change (GraphDocument::SetTeamCritic), or null to remove
     *         the section; nothing when the user changed nothing in this frame.
     */
    std::optional<nlohmann::ordered_json> Draw(editor::TeamCriticForm const& form);

    /** @brief Middle of the field `key` ("features", "own"...) in the last Draw; (0, 0) when not drawn. */
    ImVec2 FieldCenter(std::string const& key) const;

private:
    std::map<std::string, ImVec2> centers_;
};

} // namespace ppokit::studio
