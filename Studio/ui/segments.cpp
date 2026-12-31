// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Drawing of a choice among a few (documented in the header).
 */
#include "segments.hpp"

#include "studio_theme.hpp"
#include "view_layout.hpp"

#include <algorithm>

namespace ppokit::studio {
namespace {

/** @brief Room on each side of a name, in font sizes: the dot of a choice stands in it, so that it moves nothing when it appears. */
constexpr float PaddingInEms = 0.8F;
/** @brief How much of the accent tints the choice made. */
constexpr float ChosenTint = 0.24F;

std::vector<ImVec2> lastCenters;

float WidthOf(Segment const& choice)
{
    float const em = ImGui::GetFontSize();
    return ImGui::CalcTextSize(choice.label.c_str()).x + em * 2.F * PaddingInEms;
}

/** @brief One choice, in its part of the frame. @return True when it was clicked. */
bool DrawChoice(Segment const& choice, bool chosen)
{
    float const em = ImGui::GetFontSize();
    ImVec2 const corner = ImGui::GetCursorScreenPos();
    ImVec2 const size(WidthOf(choice), ImGui::GetFrameHeight());
    bool const pressed = ImGui::InvisibleButton("choice", size);
    bool const hovered = ImGui::IsItemHovered();
    ItemTooltip(choice.help.c_str());
    ImDrawList& drawList = *ImGui::GetWindowDrawList();
    ImVec2 const opposite(corner.x + size.x, corner.y + size.y);
    if (chosen || hovered)
        drawList.AddRectFilled(corner, opposite, ImGui::GetColorU32(chosen
            ? ImVec4(PrimaryAccent.x, PrimaryAccent.y, PrimaryAccent.z, ChosenTint) : RaisedSurface), ImGui::GetStyle().FrameRounding);
    ImGui::SetCursorScreenPos(ImVec2(corner.x + em * PaddingInEms, corner.y + ImGui::GetStyle().FramePadding.y));
    ImGui::TextColored(chosen || hovered ? ImGui::GetStyleColorVec4(ImGuiCol_Text) : MutedText, "%s", choice.label.c_str());
    if (choice.marked) DrawPageMark(PageMark::Problem, ImVec2(opposite.x - em * PaddingInEms * 0.5F, corner.y + size.y * 0.5F));
    ImGui::SetCursorScreenPos(corner);
    ImGui::Dummy(size);
    return pressed;
}

/** @brief The choices as a list to open: the window is too narrow for all of them. */
std::optional<std::size_t> DrawList(char const* id, std::vector<Segment> const& choices, std::size_t chosen)
{
    std::optional<std::size_t> picked;
    ImGui::SetNextItemWidth(-1.F);
    if (ImGui::BeginCombo(id, chosen < choices.size() ? choices[chosen].label.c_str() : ""))
    {
        for (std::size_t index = 0; index < choices.size(); ++index)
        {
            if (ImGui::Selectable((choices[index].label + "###" + std::to_string(index)).c_str(), index == chosen)) picked = index;
            ItemTooltip(choices[index].help.c_str());
        }
        ImGui::EndCombo();
    }
    lastCenters.assign(choices.size(), ItemCenter());
    return picked;
}

} // namespace

float SegmentsWidth(std::vector<Segment> const& choices)
{
    float width = 0.F;
    for (Segment const& choice : choices) width += WidthOf(choice);
    return width;
}

std::optional<std::size_t> Segments(char const* id, std::vector<Segment> const& choices, std::size_t chosen)
{
    std::optional<std::size_t> clicked;
    float const width = SegmentsWidth(choices);
    if (width > ImGui::GetContentRegionAvail().x)
    {
        clicked = DrawList(id, choices, chosen);
        return clicked != chosen ? clicked : std::nullopt;
    }
    lastCenters.clear();
    ImGui::PushID(id);
    ImGui::BeginGroup();
    ImVec2 const corner = ImGui::GetCursorScreenPos();
    ImVec2 const opposite(corner.x + width, corner.y + ImGui::GetFrameHeight());
    ImGui::GetWindowDrawList()->AddRectFilled(corner, opposite, ImGui::GetColorU32(PanelSurface), ImGui::GetStyle().FrameRounding);
    for (std::size_t index = 0; index < choices.size(); ++index)
    {
        if (index != 0) ImGui::SameLine(0.F, 0.F);
        // Known by its rank: a count in its name may change during a click.
        ImGui::PushID(static_cast<int>(index));
        if (DrawChoice(choices[index], index == chosen)) clicked = index;
        ImGui::PopID();
        lastCenters.push_back(ItemCenter());
    }
    ImGui::GetWindowDrawList()->AddRect(corner, opposite, ImGui::GetColorU32(FrameOutline), ImGui::GetStyle().FrameRounding);
    ImGui::EndGroup();
    ImGui::PopID();
    return clicked != chosen ? clicked : std::nullopt;
}

ImVec2 SegmentCenter(std::size_t index)
{
    return index < lastCenters.size() ? lastCenters[index] : ImVec2(0.F, 0.F);
}

} // namespace ppokit::studio
