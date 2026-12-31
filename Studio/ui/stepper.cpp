// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Drawing of the steps of a form (documented in the header).
 */
#include "stepper.hpp"

#include "studio_icons.hpp"
#include "studio_theme.hpp"

#include <imgui_internal.h>

#include <algorithm>

namespace ppokit::studio {
namespace {

/** @brief Diameter of the number of a step, and shortest line between two steps, in font sizes. */
constexpr float CircleInEms = 1.6F;
constexpr float ShortestLineInEms = 1.F;

ImU32 Color(ImVec4 color)
{
    return ImGui::ColorConvertFloat4ToU32(color);
}

/** @brief A text at its place, logged as those Dear ImGui lays out itself. */
void DrawText(ImVec2 position, ImVec4 color, std::string const& text)
{
    ImGui::PushStyleColor(ImGuiCol_Text, color);
    ImGui::RenderText(position, text.c_str(), nullptr, false);
    ImGui::PopStyleColor();
}

/** @brief The circle of a step: a tick once it is done, its number otherwise; filled for the step shown. */
void DrawCircle(ImVec2 center, float radius, std::size_t index, bool shown, bool done)
{
    ImDrawList& drawList = *ImGui::GetWindowDrawList();
    if (shown) drawList.AddCircleFilled(center, radius, Color(PrimaryAccent));
    else drawList.AddCircle(center, radius, Color(done ? PrimaryAccent : FrameOutline), 0, 1.5F);
    if (done && !shown)
    {
        PaintIcon(drawList, StudioIcon::Check, ImVec2(center.x - radius, center.y - radius), radius * 2.F, Color(PrimaryAccent));
        return;
    }
    std::string const number = std::to_string(index + 1);
    ImVec2 const text = ImGui::CalcTextSize(number.c_str());
    DrawText(ImVec2(center.x - text.x * 0.5F, center.y - text.y * 0.5F), shown ? BackgroundSurface : MutedText, number);
}

} // namespace

float StepperHeight()
{
    return ImGui::GetFontSize() * CircleInEms + ImGui::GetStyle().ItemSpacing.y * 2.F;
}

std::optional<std::size_t> Stepper(std::vector<std::string> const& names, std::size_t shown, std::size_t reachable)
{
    float const em = ImGui::GetFontSize();
    float const circle = em * CircleInEms;
    float const gap = ImGui::GetStyle().ItemInnerSpacing.x;
    float words = 0.F;
    for (std::string const& name : names) words += circle + gap + ImGui::CalcTextSize(name.c_str()).x;
    // The lines between the steps take what the words leave.
    float const lines = static_cast<float>(names.size() - 1);
    float const line = std::max(em * ShortestLineInEms, (ImGui::GetContentRegionAvail().x - words) / std::max(1.F, lines) - 2.F * gap);
    std::optional<std::size_t> clicked;
    ImGui::PushID("stepper");
    for (std::size_t index = 0; index < names.size(); ++index)
    {
        ImVec2 const corner = ImGui::GetCursorScreenPos();
        ImVec2 const text = ImGui::CalcTextSize(names[index].c_str());
        ImVec2 const size(circle + gap + text.x, circle);
        bool const open = index < reachable;
        ImGui::BeginDisabled(!open);
        if (ImGui::InvisibleButton(names[index].c_str(), size)) clicked = index;
        ImGui::EndDisabled();
        if (!open) ItemTooltip("Finish the steps before it first.");
        bool const lit = index == shown || (open && ImGui::IsItemHovered());
        DrawCircle(ImVec2(corner.x + circle * 0.5F, corner.y + circle * 0.5F), circle * 0.5F, index, index == shown, open && index + 1 < reachable);
        DrawText(ImVec2(corner.x + circle + gap, corner.y + (circle - text.y) * 0.5F),
            lit ? ImGui::GetStyleColorVec4(ImGuiCol_Text) : MutedText, names[index]);
        if (index + 1 == names.size()) break;
        float const start = corner.x + size.x + gap;
        ImGui::GetWindowDrawList()->AddLine(ImVec2(start, corner.y + circle * 0.5F), ImVec2(start + line, corner.y + circle * 0.5F),
            Color(index + 1 < reachable ? PrimaryAccent : FrameOutline));
        ImGui::SameLine(0.F, line + 2.F * gap);
    }
    ImGui::PopID();
    ImGui::Dummy(ImVec2(0.F, ImGui::GetStyle().ItemSpacing.y));
    return clicked;
}

} // namespace ppokit::studio
