// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Drawing of the lines of the panel beside the network (documented in the header).
 */
#include "panel_rows.hpp"

#include "studio_theme.hpp"
#include "view_layout.hpp"

#include <imgui.h>

#include <limits>

namespace ppokit::studio {
namespace {

/** @brief Width of the column of the names, in font sizes: the longest one and its "?" fit. */
constexpr float NameColumnInEms = 7.6F;

} // namespace

void PanelName(char const* name, char const* help, PanelNameState state)
{
    float const start = ImGui::GetCursorPosX();
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(state == PanelNameState::Refused ? HealthColor(editor::Health::Watch) : MutedText, "%s", name);
    if (help != nullptr) HelpMark(help);
    ImGui::SameLine(start + ImGui::GetFontSize() * NameColumnInEms);
    ImGui::SetNextItemWidth(-std::numeric_limits<float>::min());
}

void PanelValue(char const* name, std::string const& value, char const* help)
{
    PanelName(name, help);
    ImGui::AlignTextToFramePadding();
    ImGui::PushTextWrapPos(0.F);
    ImGui::TextUnformatted(value.c_str());
    ImGui::PopTextWrapPos();
}

} // namespace ppokit::studio
