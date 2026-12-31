// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Drawing of the menu of a project (documented in the header).
 */
#include "side_menu.hpp"

#include "studio_theme.hpp"

namespace ppokit::studio {
namespace {

/** @brief Height of a line, room on its sides and between its icon and its name, in text lines. */
constexpr float LineHeight = 1.9F;
constexpr float SideRoom = 0.7F;
constexpr float IconRoom = 0.6F;
/** @brief Side of the icon, in text lines. */
constexpr float IconSide = 1.25F;
/** @brief Width of the bar beside the line shown, and share of the line it takes. */
constexpr float BarWidth = 0.16F;
constexpr float BarShare = 0.5F;

std::vector<ImVec2> centers;

} // namespace

std::optional<std::size_t> SideMenu(std::vector<MenuEntry> const& entries, std::size_t shown)
{
    std::optional<std::size_t> clicked;
    centers.clear();
    float const line = ImGui::GetTextLineHeight();
    ImVec2 const size(ImGui::GetContentRegionAvail().x, line * LineHeight);
    ImDrawList& drawList = *ImGui::GetWindowDrawList();
    for (std::size_t index = 0; index < entries.size(); ++index)
    {
        MenuEntry const& entry = entries[index];
        bool const selected = index == shown;
        ImVec2 const corner = ImGui::GetCursorScreenPos();
        if (ImGui::InvisibleButton(entry.label, size) && !selected) clicked = index;
        bool const lit = selected || ImGui::IsItemHovered();
        // A problem must be readable at once: no hover delay.
        ItemTooltip(entry.help.c_str(), entry.mark == PageMark::Problem ? ImGuiHoveredFlags_None : ImGuiHoveredFlags_DelayShort);
        float const middle = corner.y + size.y * 0.5F;
        centers.push_back(ImVec2(corner.x + size.x * 0.5F, middle));
        ImVec2 const opposite(corner.x + size.x, corner.y + size.y);
        if (lit) drawList.AddRectFilled(corner, opposite, ImGui::GetColorU32(RaisedSurface), ImGui::GetStyle().FrameRounding);
        if (selected)
        {
            float const half = size.y * BarShare * 0.5F;
            drawList.AddRectFilled(ImVec2(corner.x, middle - half), ImVec2(corner.x + line * BarWidth, middle + half),
                ImGui::GetColorU32(PrimaryAccent), line * BarWidth);
        }
        float const icon = line * IconSide;
        PaintIcon(drawList, entry.icon, ImVec2(corner.x + line * SideRoom, middle - icon * 0.5F), icon,
            ImGui::GetColorU32(selected ? PrimaryAccent : MutedText));
        drawList.AddText(ImVec2(corner.x + line * (SideRoom + IconRoom) + icon, middle - line * 0.5F),
            ImGui::GetColorU32(lit ? ImGui::GetStyleColorVec4(ImGuiCol_Text) : MutedText), entry.label);
        DrawPageMark(entry.mark, ImVec2(opposite.x - line * SideRoom, middle));
    }
    return clicked;
}

ImVec2 SideMenuCenter(std::size_t entry)
{
    return entry < centers.size() ? centers[entry] : ImVec2(0.F, 0.F);
}

} // namespace ppokit::studio
