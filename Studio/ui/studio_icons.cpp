// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The buttons, the tiles and the lines that show an icon.
 */
#include "studio_icons.hpp"

#include "studio_theme.hpp"
#include "view_layout.hpp"

#include <imgui_internal.h> // A label drawn as ImGui draws those of its own buttons: the public header does not have it.

#include <algorithm>
#include <cmath>

namespace ppokit::studio {
namespace {

/** @brief Resting glyph color: a quiet blue-white, so that accent colors keep their meaning. */
constexpr ImU32 GlyphRest = IM_COL32(211, 225, 242, 255);
/** @brief Icon of a pill button, relative to the frame height. */
constexpr float PillIconScale = 0.8F;
/** @brief The arrow of a button in two parts: its width and its icon, relative to the frame height. */
constexpr float ArrowWidthScale = 0.8F;
constexpr float ArrowIconScale = 0.7F;
/** @brief Rounding of a tile, in font sizes; its icon and the room under it, as shares of its height. */
constexpr float TileRoundingInEms = 0.6F;
constexpr float TileIconShare = 0.5F;
constexpr float TileGapShare = 0.02F;

ImU32 Color(ImVec4 color)
{
    return ImGui::ColorConvertFloat4ToU32(color);
}

/** @brief The label of a button, drawn and logged as ImGui does for its own. */
void DrawLabel(ImVec2 position, ImVec4 color, char const* label, char const* end)
{
    if (ImGui::GetCurrentContext()->LogEnabled) ImGui::LogSetNextTextDecoration("[", "]");
    ImGui::PushStyleColor(ImGuiCol_Text, color);
    ImGui::RenderText(position, label, end, false);
    ImGui::PopStyleColor();
}

/** @brief The shared circle-or-pill hover background of the icon buttons. */
ImU32 HoverBackground(bool active)
{
    return ImGui::GetColorU32(active ? ImGuiCol_ButtonActive : ImGuiCol_ButtonHovered);
}

/** @brief A button with an icon and a label, rounded where `corners` says (ImDrawFlags_RoundCorners...). */
bool PillButton(char const* label, StudioIcon icon, char const* tooltip, bool enabled, bool primary, ImDrawFlags corners)
{
    ImGuiStyle const& style = ImGui::GetStyle();
    float const height = ImGui::GetFrameHeight();
    float const iconSize = height * PillIconScale;
    char const* const labelEnd = VisibleEnd(label);
    ImVec2 const text = ImGui::CalcTextSize(label, labelEnd);
    float const width = IconLabelButtonWidth(label);
    ImVec2 const topLeft = ImGui::GetCursorScreenPos();
    ImGui::BeginDisabled(!enabled);
    bool const pressed = ImGui::InvisibleButton(label, ImVec2(width, height));
    bool const hovered = ImGui::IsItemHovered();
    bool const active = ImGui::IsItemActive();
    ImGui::EndDisabled();

    ImVec4 fill = ImGui::GetStyleColorVec4(ImGuiCol_Button);
    ImVec4 ink = ImGui::GetStyleColorVec4(ImGuiCol_Text);
    if (primary && enabled)
    {
        fill = PrimaryAccent;
        ink = BackgroundSurface;
    }
    if (enabled && (hovered || active))
    {
        fill = primary ? PrimaryAccent : ImGui::GetStyleColorVec4(active ? ImGuiCol_ButtonActive : ImGuiCol_ButtonHovered);
    }
    if (!enabled)
    {
        ink = ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled);
    }
    ImDrawList& drawList = *ImGui::GetWindowDrawList();
    ImVec2 const bottomRight(topLeft.x + width, topLeft.y + height);
    drawList.AddRectFilled(topLeft, bottomRight, Color(fill), style.FrameRounding, corners);
    if (!primary || !enabled)
    {
        drawList.AddRect(topLeft, bottomRight, Color(FrameOutline), style.FrameRounding, corners);
    }
    ImVec2 const iconCorner(topLeft.x + style.FramePadding.x, topLeft.y + (height - iconSize) * 0.5F);
    PaintIcon(drawList, icon, iconCorner, iconSize, Color(ink));
    DrawLabel(ImVec2(iconCorner.x + iconSize + style.ItemInnerSpacing.x, topLeft.y + (height - text.y) * 0.5F), ink, label, labelEnd);
    ItemTooltip(tooltip);
    return pressed && enabled;
}

} // namespace

bool IconButton(char const* id, StudioIcon icon, char const* tooltip, bool enabled)
{
    float const size = ImGui::GetFrameHeight();
    ImVec2 const topLeft = ImGui::GetCursorScreenPos();
    ImGui::BeginDisabled(!enabled);
    bool const pressed = ImGui::InvisibleButton(id, ImVec2(size, size));
    bool const hovered = ImGui::IsItemHovered();
    bool const active = ImGui::IsItemActive();
    ImGui::EndDisabled();
    ImDrawList& drawList = *ImGui::GetWindowDrawList();
    if (enabled && (hovered || active))
    {
        drawList.AddCircleFilled(ImVec2(topLeft.x + size * 0.5F, topLeft.y + size * 0.5F), size * 0.5F,
            HoverBackground(active));
    }
    ImU32 glyph = GlyphRest;
    if (!enabled)
    {
        glyph = ImGui::GetColorU32(ImGuiCol_TextDisabled);
    }
    else if (hovered || active)
    {
        glyph = Color(PrimaryAccent);
    }
    PaintIcon(drawList, icon, topLeft, size, glyph);
    ItemTooltip(tooltip);
    return pressed && enabled;
}

float IconLabelButtonWidth(char const* label)
{
    ImGuiStyle const& style = ImGui::GetStyle();
    float const iconSize = ImGui::GetFrameHeight() * PillIconScale;
    return style.FramePadding.x * 2.F + iconSize + style.ItemInnerSpacing.x
        + ImGui::CalcTextSize(label, VisibleEnd(label)).x;
}

bool IconLabelButton(char const* label, StudioIcon icon, char const* tooltip, bool enabled, bool primary)
{
    return PillButton(label, icon, tooltip, enabled, primary, ImDrawFlags_RoundCornersAll);
}

float SplitArrowWidth()
{
    return ImGui::GetFrameHeight() * ArrowWidthScale;
}

SplitClick SplitIconLabelButton(char const* label, StudioIcon icon, char const* tooltip, char const* arrowTooltip, bool enabled,
    ImVec2& arrowCenter)
{
    ImVec2 const topLeft = ImGui::GetCursorScreenPos();
    float const height = ImGui::GetFrameHeight();
    float const width = SplitArrowWidth();
    ImVec2 const arrow(topLeft.x + IconLabelButtonWidth(label), topLeft.y);
    // One item for what follows on the line.
    ImGui::BeginGroup();
    bool const pressed = PillButton(label, icon, tooltip, enabled, false, ImDrawFlags_RoundCornersLeft);
    ImGui::SetCursorScreenPos(arrow);
    ImGui::PushID(label);
    ImGui::BeginDisabled(!enabled);
    bool const opened = ImGui::InvisibleButton("arrow", ImVec2(width, height));
    bool const hovered = ImGui::IsItemHovered();
    bool const active = ImGui::IsItemActive();
    ImGui::EndDisabled();
    ImGui::PopID();
    ItemTooltip(arrowTooltip);
    ImGui::EndGroup();
    ImDrawList& drawList = *ImGui::GetWindowDrawList();
    // One pixel over the outline of the button: a single line stands between the two parts.
    ImVec2 const left(arrow.x - 1.F, arrow.y);
    ImVec2 const bottomRight(arrow.x + width, arrow.y + height);
    float const rounding = ImGui::GetStyle().FrameRounding;
    bool const lit = enabled && (hovered || active);
    drawList.AddRectFilled(left, bottomRight, ImGui::GetColorU32(!lit ? ImGuiCol_Button : active ? ImGuiCol_ButtonActive : ImGuiCol_ButtonHovered),
        rounding, ImDrawFlags_RoundCornersRight);
    drawList.AddRect(left, bottomRight, Color(FrameOutline), rounding, ImDrawFlags_RoundCornersRight);
    float const size = height * ArrowIconScale;
    PaintIcon(drawList, StudioIcon::Unfolded, ImVec2(arrow.x + (width - size) * 0.5F, arrow.y + (height - size) * 0.5F), size,
        ImGui::GetColorU32(enabled ? ImGuiCol_Text : ImGuiCol_TextDisabled));
    arrowCenter = ImVec2(arrow.x + width * 0.5F, arrow.y + height * 0.5F);
    return pressed ? SplitClick::Button : opened && enabled ? SplitClick::Arrow : SplitClick::None;
}

bool IconTile(char const* label, StudioIcon icon, char const* tooltip, ImVec2 size, bool selected)
{
    // Whole pixels: a border drawn between two of them fades in places.
    ImVec2 const cursor = ImGui::GetCursorScreenPos();
    ImVec2 const topLeft(std::floor(cursor.x), std::floor(cursor.y));
    bool const pressed = ImGui::InvisibleButton(label, size);
    bool const lit = ImGui::IsItemHovered() || ImGui::IsItemActive() || selected;
    ImDrawList& drawList = *ImGui::GetWindowDrawList();
    ImVec2 const bottomRight(topLeft.x + std::floor(size.x), topLeft.y + std::floor(size.y));
    float const rounding = ImGui::GetFontSize() * TileRoundingInEms;
    drawList.AddRectFilled(topLeft, bottomRight, Color(lit ? RaisedSurface : PanelSurface), rounding);
    drawList.AddRect(topLeft, bottomRight, Color(lit ? PrimaryAccent : FrameOutline), rounding, ImDrawFlags_None, lit ? 1.5F : 1.F);
    // The icon and its caption are centred together.
    char const* const labelEnd = VisibleEnd(label);
    ImVec2 const text = ImGui::CalcTextSize(label, labelEnd);
    float const iconSize = size.y * TileIconShare;
    float const gap = size.y * TileGapShare;
    float const top = topLeft.y + (size.y - iconSize - gap - text.y) * 0.5F;
    PaintIcon(drawList, icon, ImVec2(topLeft.x + (size.x - iconSize) * 0.5F, top), iconSize, lit ? Color(PrimaryAccent) : GlyphRest);
    drawList.PushClipRect(topLeft, bottomRight, true);
    DrawLabel(ImVec2(topLeft.x + std::max(0.F, (size.x - text.x) * 0.5F), top + iconSize + gap),
        ImGui::GetStyleColorVec4(ImGuiCol_Text), label, labelEnd);
    drawList.PopClipRect();
    ItemTooltip(tooltip);
    return pressed;
}

void IconText(StudioIcon icon, ImVec4 color)
{
    float const size = ImGui::GetTextLineHeight();
    ImVec2 const topLeft = ImGui::GetCursorScreenPos();
    ImGui::Dummy(ImVec2(size, size));
    PaintIcon(*ImGui::GetWindowDrawList(), icon, topLeft, size, Color(color));
}

} // namespace ppokit::studio
