// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Drawing of what the views of the page Progress share (documented in the header).
 */
#include "progress_parts.hpp"

#include "help_tooltip.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include <imgui.h>

#include <algorithm>

namespace ppokit::studio {
namespace {

ImVec2 MonoSize(std::string const& text)
{
    PushMonoFont();
    ImVec2 const size = ImGui::CalcTextSize(text.c_str());
    PopMonoFont();
    return size;
}

ImVec4 ValueColor(editor::Health health)
{
    return health == editor::Health::Unknown ? ImGui::GetStyleColorVec4(ImGuiCol_Text) : HealthColor(health);
}

} // namespace

void TitleValue(std::string const& value, std::string const& remark, editor::Health health)
{
    ImVec2 const content = ImGui::GetCursorScreenPos();
    // The title is the item drawn last.
    ImVec2 const title = ImGui::GetItemRectMin();
    float const titleEnd = ImGui::GetItemRectMax().x;
    float const gap = ImGui::GetStyle().ItemSpacing.x;
    CardTitleEnd(MonoSize(value));
    float const valueStart = ImGui::GetCursorScreenPos().x;
    MonoText(value.c_str(), ValueColor(health));
    if (!remark.empty() && valueStart - titleEnd > 2.F * gap)
    {
        ImGui::SetCursorScreenPos(ImVec2(titleEnd + gap, title.y));
        TrimmedText(remark.c_str(), valueStart - titleEnd - 2.F * gap, FaintText);
    }
    ImGui::SetCursorScreenPos(content);
}

void CurveName(char const* name, editor::HelpEntry const* help, std::string const& value)
{
    float const right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    ImGui::TextColored(MutedText, "%s", name);
    if (help != nullptr)
    {
        HelpMark(nullptr);
        HelpTooltip(*help);
    }
    if (value.empty()) return;
    ImGui::SameLine();
    float const start = ImGui::GetCursorScreenPos().x;
    float const width = MonoSize(value).x;
    if (right - width > start) ImGui::SetCursorScreenPos(ImVec2(right - width, ImGui::GetCursorScreenPos().y));
    PushMonoFont();
    TrimmedText(value.c_str(), std::max(right - ImGui::GetCursorScreenPos().x, 1.F), ImGui::GetStyleColorVec4(ImGuiCol_Text));
    PopMonoFont();
}

} // namespace ppokit::studio
