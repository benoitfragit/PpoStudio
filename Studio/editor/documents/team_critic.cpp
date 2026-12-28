// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/editor/team_critic.cpp
 * @brief Implementation of the choices of a team critic (ppokit/editor/team_critic.hpp).
 */
#include "ppokit/editor/team_critic.hpp"

#include <algorithm>
#include <set>

namespace ppokit::editor {
namespace {

using Json = nlohmann::ordered_json;

/** @brief A text of the section; empty when absent or not a text. */
std::string TextOf(Json const& section, char const* key)
{
    auto const found = section.is_object() ? section.find(key) : section.end();
    return found != section.end() && found->is_string() ? found->get<std::string>() : std::string();
}

/** @brief The blocks for which every part can have a group of its own, and every group a part. */
std::vector<schema::TeamCriticBlock> FittingBlocks(std::vector<schema::TeamCriticBlock> const& blocks,
    schema::TaskSchema const& task, bool padding)
{
    std::vector<schema::TeamCriticBlock> fitting;
    for (schema::TeamCriticBlock const& block : blocks)
    {
        // The parts are of two kinds, a row of the agent or a fraction: each kind takes the same groups.
        std::size_t rows = 0;
        std::size_t fractions = 0;
        std::vector<std::string> rowGroups;
        std::vector<std::string> fractionGroups;
        for (schema::TeamCriticPart const& part : schema::TeamCriticParts())
        {
            ++(part.fraction ? fractions : rows);
            (part.fraction ? fractionGroups : rowGroups) = schema::TeamCriticGroups(task, part, block.width, padding);
        }
        std::set<std::string> taken(rowGroups.begin(), rowGroups.end());
        taken.insert(fractionGroups.begin(), fractionGroups.end());
        if (rowGroups.size() >= rows && fractionGroups.size() >= fractions && taken.size() == task.critic->groups.size())
        {
            fitting.push_back(block);
        }
    }
    return fitting;
}

/** @brief The keys of the section that no field of the form can repair. */
std::vector<std::string> RefusedKeys(Json const& section)
{
    std::vector<std::string> refused;
    if (!section.is_object()) return refused;
    std::vector<schema::TeamCriticPart> const& parts = schema::TeamCriticParts();
    for (auto const& [key, value] : section.items())
    {
        bool const known = key == "features" || std::any_of(parts.begin(), parts.end(),
            [&key = key](schema::TeamCriticPart const& part) { return key == part.key; });
        if (!known && !(key == "pad_features" && value.is_boolean())) refused.push_back(key);
    }
    return refused;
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
    form.refused = RefusedKeys(section);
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
    std::size_t const groups = task.critic->groups.size();
    if (groups != form.parts.size())
    {
        form.problem = "task.json \"critic\" needs one group for each part: " + std::to_string(form.parts.size())
            + ", not " + std::to_string(groups) + ".";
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
        form.problem = "No block of the actor fits the critic groups of task.json: three must have its size, two must hold "
                       "one value.";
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
