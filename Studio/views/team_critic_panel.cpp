// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Implementation of the "Team critic" panel (team_critic_panel.hpp).
 */
#include "team_critic_panel.hpp"

#include "panel_rows.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

namespace ppokit::studio {
namespace {

using Json = nlohmann::ordered_json;

/** @brief What a part of the section is, in the words of the panel. */
struct PartText final
{
    char const* key;
    char const* label;
    char const* help;
};

constexpr PartText PartTexts[] = {
    {"own", "Agent", "The values of the block for the agent the critic judges. Zeros once it is out."},
    {"mean", "Mean", "The mean of these values over the agents still in play."},
    {"max", "Maximum", "The largest of each value over the agents still in play."},
    {"living_fraction", "In play", "Agents still in play, divided by the most the task allows."},
    {"team_fraction", "Team size", "Agents of the team, divided by the most the task allows."},
};

/** @brief "critic.own" as "own": the title over the fields says what they are. */
char const* ShortName(std::string const& group) noexcept
{
    constexpr char Prefix[] = "critic.";
    std::size_t const length = std::strlen(Prefix);
    return group.compare(0, length, Prefix) == 0 ? group.c_str() + length : group.c_str();
}

} // namespace

std::optional<Json> TeamCriticPanel::Draw(editor::TeamCriticForm const& form)
{
    std::optional<Json> change;
    centers_.clear();
    if (!form.problem.empty())
    {
        MutedWrapped(form.problem.c_str());
        ImGui::Spacing();
    }
    if (!form.team)
    {
        if (form.written && ImGui::Button("Remove this section")) change = Json();
        centers_["remove"] = ItemCenter();
        return change;
    }
    for (std::string const& key : form.refused)
    {
        ImGui::PushID(key.c_str());
        // The button first: the panel is narrow, and a key may be long.
        if (ImGui::Button("Remove")) change = Json{{key, nullptr}};
        centers_["remove " + key] = ItemCenter();
        ImGui::SameLine();
        ImGui::TextColored(HealthColor(editor::Health::Watch), "%s: not valid", key.c_str());
        ImGui::PopID();
    }
    bool const offered = std::any_of(form.blocks.begin(), form.blocks.end(),
        [&form](schema::TeamCriticBlock const& block) { return block.name == form.features; });
    PanelName("Block", "The block of the actor that describes an agent: the critic sees what it gives for every agent of the team.",
        !form.features.empty() && !offered ? PanelNameState::Refused : PanelNameState::Plain);
    if (ImGui::BeginCombo("##features", form.features.empty() ? "(choose)" : form.features.c_str()))
    {
        for (schema::TeamCriticBlock const& block : form.blocks)
        {
            std::string const label = block.name + "  (" + std::to_string(block.width) + " values)###" + block.name;
            if (ImGui::Selectable(label.c_str(), block.name == form.features) && block.name != form.features)
            {
                change = Json{{"features", block.name}};
            }
        }
        ImGui::EndCombo();
    }
    centers_["features"] = ItemCenter();
    if (form.paddingMatters)
    {
        bool padding = form.padding;
        PanelName("Add zeros", "On: a block may have fewer values than the inputs of the critic; the places left hold zeros.");
        if (ImGui::Checkbox("##padding", &padding))
        {
            change = Json{{"pad_features", padding ? Json(true) : Json()}};
        }
        centers_["pad_features"] = ItemCenter();
    }
    if (!Fold("Critic inputs", std::to_string(form.parts.size()).c_str(), true)) return change;
    for (editor::TeamCriticForm::Part const& part : form.parts)
    {
        auto const text = std::find_if(std::begin(PartTexts), std::end(PartTexts),
            [&part](PartText const& candidate) { return std::strcmp(candidate.key, part.part.key) == 0; });
        bool const known = text != std::end(PartTexts);
        bool const fits = std::find(part.choices.begin(), part.choices.end(), part.group) != part.choices.end();
        bool const refused = !part.group.empty() && !part.choices.empty() && !fits;
        PanelName(known ? text->label : part.part.key, known ? text->help : nullptr,
            refused ? PanelNameState::Refused : PanelNameState::Plain);
        ImGui::PushID(part.part.key);
        ImGui::BeginDisabled(part.choices.empty());
        if (ImGui::BeginCombo("##group", part.group.empty() ? "(choose)" : ShortName(part.group)))
        {
            for (std::string const& group : part.choices)
            {
                if (ImGui::Selectable(ShortName(group), group == part.group) && group != part.group)
                {
                    change = editor::TeamCriticGroupChange(form, part.part.key, group);
                }
            }
            ImGui::EndCombo();
        }
        centers_[part.part.key] = ItemCenter();
        ImGui::EndDisabled();
        ImGui::PopID();
    }
    return change;
}

ImVec2 TeamCriticPanel::FieldCenter(std::string const& key) const
{
    auto const found = centers_.find(key);
    return found == centers_.end() ? ImVec2() : found->second;
}

} // namespace ppokit::studio
