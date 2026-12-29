// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/team_critic_panel.cpp
 * @brief Implementation of the "Team critic" panel (studio/team_critic_panel.hpp).
 */
#include "team_critic_panel.hpp"

#include "studio_theme.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <vector>

namespace ppokit::studio {
namespace {

using Json = nlohmann::ordered_json;

/** @brief Room for the name of a part, left of its field, in font sizes. */
constexpr float LabelWidthInEms = 5.F;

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

ImVec2 ItemCenter()
{
    ImVec2 const minimum = ImGui::GetItemRectMin();
    ImVec2 const maximum = ImGui::GetItemRectMax();
    return ImVec2((minimum.x + maximum.x) * 0.5F, (minimum.y + maximum.y) * 0.5F);
}

/** @brief The name of a field, amber when what the field holds is refused; the field takes the width left. */
void FieldLabel(char const* label, bool fault)
{
    ImGui::TextColored(fault ? HealthColor(editor::Health::Watch) : MutedText, "%s", label);
    ImGui::SetNextItemWidth(-std::numeric_limits<float>::min());
}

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
    FieldLabel("Block that describes an agent",
        !form.features.empty() && !offered);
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
    ItemTooltip("A block of the actor. The critic sees what it gives for every agent of the team.");
    if (form.paddingMatters)
    {
        bool padding = form.padding;
        if (ImGui::Checkbox("Complete with zeros", &padding))
        {
            change = Json{{"pad_features", padding ? Json(true) : Json()}};
        }
        centers_["pad_features"] = ItemCenter();
        ItemTooltip("Accepts a block with fewer values than the critic groups: the places left hold zeros.");
    }
    ImGui::Spacing();
    ImGui::SeparatorText("Critic input of");
    for (editor::TeamCriticForm::Part const& part : form.parts)
    {
        auto const text = std::find_if(std::begin(PartTexts), std::end(PartTexts),
            [&part](PartText const& candidate) { return std::strcmp(candidate.key, part.part.key) == 0; });
        bool const known = text != std::end(PartTexts);
        bool const fits = std::find(part.choices.begin(), part.choices.end(), part.group) != part.choices.end();
        float const start = ImGui::GetCursorPosX();
        ImGui::AlignTextToFramePadding();
        FieldLabel(known ? text->label : part.part.key, !part.group.empty() && !part.choices.empty() && !fits);
        ImGui::SameLine(start + ImGui::GetFontSize() * LabelWidthInEms);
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
        if (known) ItemTooltip(text->help);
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
