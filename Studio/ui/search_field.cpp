// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Drawing of the search field (documented in the header).
 */
#include "search_field.hpp"

#include "studio_icons.hpp"
#include "studio_theme.hpp"

#include <imgui.h>

#include <limits>

namespace ppokit::studio {

bool SearchField(char const* id, char const* hint, char* text, std::size_t size, float width)
{
    ImGuiStyle const& style = ImGui::GetStyle();
    float const icon = ImGui::GetFontSize();
    ImVec2 const padding = style.FramePadding;
    ImVec2 const corner = ImGui::GetCursorScreenPos();
    ImGui::SetNextItemWidth(width > 0.F ? width : -std::numeric_limits<float>::min());
    // The text starts after the icon.
    ImGui::PushStyleVarX(ImGuiStyleVar_FramePadding, padding.x + icon + style.ItemInnerSpacing.x);
    bool const changed = ImGui::InputTextWithHint(id, hint, text, size);
    ImGui::PopStyleVar();
    PaintIcon(*ImGui::GetWindowDrawList(), StudioIcon::Search, ImVec2(corner.x + padding.x, corner.y + padding.y), icon,
        ImGui::GetColorU32(ImGui::IsItemActive() ? PrimaryAccent : FaintText));
    return changed;
}

} // namespace ppokit::studio
