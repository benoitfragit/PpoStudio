// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/editor/team_critic.hpp
 * @brief What the user may choose for the "team_critic" section of a team, without a window.
 * @details The section says what the critic of a team sees: the actor block that describes one
 * agent, and the group of task.json "critic" that takes each part. The choices are those the
 * parser of training accepts (schema::TeamCriticBlocks, schema::TeamCriticGroups): the editor
 * has no rule of its own.
 */
#pragma once

#include "ppokit/editor/graph_document.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace ppokit::editor {

/** @brief The section as written, and what each of its fields may hold. */
struct TeamCriticForm final
{
    /** @brief One part of what the critic sees, and the group that takes it. */
    struct Part final
    {
        schema::TeamCriticPart part;
        /** @brief As written, e.g. "critic.own"; empty when missing. */
        std::string group;
        /** @brief Groups of the right size, in task.json order; empty until a block is chosen. */
        std::vector<std::string> choices;
    };

    /** @brief False for a task without a team or without a "critic" input: nothing can be chosen. */
    bool team = false;
    /** @brief Whether the network file has the section. */
    bool written = false;
    /** @brief The actor block that describes one agent, as written; empty when missing. */
    std::string features;
    /** @brief The actor blocks for which each part has a group of the right size, and no group is left. */
    std::vector<schema::TeamCriticBlock> blocks;
    /** @brief "pad_features": a block narrower than the groups is accepted, completed with zeros. */
    bool padding = false;
    /** @brief Whether padding is on, or would offer other blocks: otherwise it is not worth showing. */
    bool paddingMatters = false;
    std::vector<Part> parts;
    /** @brief Keys the parser refuses and no other field can repair: unknown, or a "pad_features" that is not true or false. */
    std::vector<std::string> refused;
    /** @brief Why no block is offered, as a sentence; empty when some are. */
    std::string problem;
};

/** @brief True for a task whose critic sees a whole team: several agents and a "critic" input. */
bool IsTeamTask(schema::TaskSchema const& task) noexcept;

/** @brief Reads the section of `document` and what may be chosen for it. */
TeamCriticForm ReadTeamCriticForm(GraphDocument const& document, schema::TaskSchema const& task);

/**
 * @brief The change that gives `group` to a part, for GraphDocument::SetTeamCritic.
 * @details A group already given to another part changes places with the one this part had, so
 * that a mistake is corrected with one choice.
 */
nlohmann::ordered_json TeamCriticGroupChange(TeamCriticForm const& form, std::string const& part,
    std::string const& group);

} // namespace ppokit::editor
