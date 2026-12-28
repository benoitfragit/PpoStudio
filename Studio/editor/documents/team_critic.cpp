// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/editor/team_critic.cpp
 * @brief Implementation of the choices of a team critic (ppokit/editor/team_critic.hpp).
 */
#include "ppokit/editor/team_critic.hpp"

#include <algorithm>

namespace ppokit::editor {
namespace {

using Json = nlohmann::ordered_json;

/** @brief A text of the section; empty when absent or not a text. */
std::string TextOf(Json const& section, char const* key)
{
    auto const found = section.is_object() ? section.find(key) : section.end();
    return found != section.end() && found->is_string() ? found->get<std::string>() : std::string();
}

/** @brief The blocks for which each part that takes a row of the agent can have a group of its own. */
std::vector<schema::TeamCriticBlock> FittingBlocks(std::vector<schema::TeamCriticBlock> const& blocks,
    schema::TaskSchema const& task, bool padding)
{
    std::vector<schema::TeamCriticBlock> fitting;
    for (schema::TeamCriticBlock const& block : blocks)
    {
        std::size_t rows = 0;
        std::size_t groups = 0;
        for (schema::TeamCriticPart const& part : schema::TeamCriticParts())
        {
            if (part.fraction) continue;
            ++rows;
            groups = schema::TeamCriticGroups(task, part, block.width, padding).size();
        }
        if (groups >= rows) fitting.push_back(block);
    }
    return fitting;
}

} // namespace

bool IsTeamTask(schema::TaskSchema const& task) noexcept
{
    return task.maximumAgents > 1 && task.critic.has_value();
}

TeamCriticForm ReadTeamCriticForm(GraphDocument const& document, schema::TaskSchema const& task)
{
    Json const& section = document.TeamCritic();
    TeamCriticForm form;
    form.team = IsTeamTask(task);
    form.written = !section.is_null();
    form.features = TextOf(section, "features");
    form.padding = section.is_object() && section.value("pad_features", Json()) == true;
    for (schema::TeamCriticPart const& part : schema::TeamCriticParts())
    {
        form.parts.push_back({part, TextOf(section, part.key), {}});
    }
    if (!form.team)
    {
        form.problem = "This section is for a team: the task has one agent, or no \"critic\" input.";
        return form;
    }
    std::vector<schema::TeamCriticBlock> blocks;
    try
    {
        blocks = document.TeamCriticBlocks(task);
    }
    catch (schema::SchemaError const&)
    {
        form.problem = "Another problem of the network comes first.";
        return form;
    }
    form.blocks = FittingBlocks(blocks, task, form.padding);
    form.paddingMatters = form.padding || FittingBlocks(blocks, task, true).size() > form.blocks.size();
    if (form.blocks.empty())
    {
        form.problem = "No block of the actor has the size of the critic groups of task.json.";
    }
    auto const chosen = std::find_if(blocks.begin(), blocks.end(),
        [&form](schema::TeamCriticBlock const& block) { return block.name == form.features; });
    if (chosen != blocks.end())
    {
        for (TeamCriticForm::Part& part : form.parts)
        {
            part.choices = schema::TeamCriticGroups(task, part.part, chosen->width, form.padding);
        }
    }
    return form;
}

Json TeamCriticGroupChange(TeamCriticForm const& form, std::string const& part, std::string const& group)
{
    Json changes = Json::object();
    auto const changed = std::find_if(form.parts.begin(), form.parts.end(),
        [&part](TeamCriticForm::Part const& candidate) { return part == candidate.part.key; });
    for (TeamCriticForm::Part const& other : form.parts)
    {
        if (changed != form.parts.end() && other.part.key != part && other.group == group)
        {
            // Without a former group, the other part is left to choose.
            changes[other.part.key] = changed->group.empty() ? Json() : Json(changed->group);
        }
    }
    changes[part] = group;
    return changes;
}

} // namespace ppokit::editor
