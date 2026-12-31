// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Drawing of the line under the canvas of the network editor (documented in the header).
 */
#include "graph_state_line.hpp"

#include "graph_blocks.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include <algorithm>

namespace ppokit::studio {
namespace {

constexpr char ShowLabel[] = "Show";
constexpr char TakeFileLabel[] = "Open the file and lose this drawing";
/** @brief Share of the line the message has when the state is too long to leave it more. */
constexpr float MessageShare = 0.5F;
/** @brief Radius of the dot of the state, and space after it, in font sizes. */
constexpr float DotRadiusInEms = 0.22F;
constexpr float DotGapInEms = 0.5F;

/** @brief The dot of the state, on the line of the text that follows. */
void DrawDot(editor::Health health)
{
    float const em = ImGui::GetFontSize();
    ImVec2 const corner = ImGui::GetCursorScreenPos();
    float const radius = em * DotRadiusInEms;
    ImGui::GetWindowDrawList()->AddCircleFilled(ImVec2(corner.x + radius, corner.y + ImGui::GetTextLineHeight() * 0.5F),
        radius, ImGui::GetColorU32(HealthColor(health)));
    ImGui::Dummy(ImVec2(radius * 2.F, ImGui::GetTextLineHeight()));
    ImGui::SameLine(0.F, em * DotGapInEms);
}

} // namespace

float GraphStateHeight()
{
    return ImGui::GetFrameHeight();
}

GraphStateClick DrawGraphState(GraphState const& state, float width, ImVec2& takeFile)
{
    GraphStateClick click = GraphStateClick::None;
    takeFile = ImVec2();
    ImGuiStyle const& style = ImGui::GetStyle();
    float const gap = ImGui::GetFontSize();
    ImVec2 const corner = ImGui::GetCursorScreenPos();
    float const right = corner.x + width - style.FramePadding.x;
    float const textY = corner.y + style.FramePadding.y;

    // The message takes what the state leaves; when both are long, each has its share and ends with "...".
    float const link = state.offerFile ? ImGui::CalcTextSize(TakeFileLabel).x : 0.F;
    float const linkRoom = state.offerFile ? link + gap : 0.F;
    float const show = state.showable ? ImGui::CalcTextSize(ShowLabel).x + style.ItemSpacing.x : 0.F;
    float const dot = ImGui::GetFontSize() * (DotRadiusInEms * 2.F + DotGapInEms);
    float const wholeState = dot + ImGui::CalcTextSize(state.sentence.c_str()).x + show + gap;
    float const left = width - style.FramePadding.x * 2.F - linkRoom - wholeState;
    float const wished = state.message.empty() ? 0.F : ImGui::CalcTextSize(state.message.c_str()).x;
    float const message = std::clamp(wished, 0.F, std::max(left, std::max(0.F, width * MessageShare - linkRoom)));
    float const messageStart = right - linkRoom - message;

    ImGui::SetCursorScreenPos(ImVec2(corner.x + style.FramePadding.x, textY));
    ImGui::BeginGroup();
    DrawDot(state.health);
    float const sentence = messageStart - gap - show - ImGui::GetCursorScreenPos().x;
    TrimmedText(state.sentence.c_str(), sentence, ImGui::GetStyleColorVec4(ImGuiCol_Text));
    if (!state.detail.empty()) ItemTooltip(state.detail.c_str());
    if (state.showable)
    {
        ImGui::SameLine();
        if (ImGui::TextLink(ShowLabel)) click = GraphStateClick::Show;
        ItemTooltip("Shows the block to fix.");
    }
    ImGui::EndGroup();
    if (message > 0.F)
    {
        ImGui::SetCursorScreenPos(ImVec2(messageStart, textY));
        TrimmedText(state.message.c_str(), message, state.refusal ? FaultText() : MutedText);
    }
    if (state.offerFile)
    {
        ImGui::SetCursorScreenPos(ImVec2(right - link, textY));
        if (ImGui::TextLink(TakeFileLabel)) click = GraphStateClick::TakeFile;
        takeFile = ItemCenter();
    }
    ImGui::SetCursorScreenPos(corner);
    ImGui::Dummy(ImVec2(width, GraphStateHeight()));
    return click;
}

} // namespace ppokit::studio
