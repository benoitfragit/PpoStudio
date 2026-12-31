// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Drawing of the list of the stages (documented in the header).
 */
#include "stage_list.hpp"

#include "studio_theme.hpp"
#include "view_layout.hpp"

#include <imgui.h>

#include <algorithm>

namespace ppokit::studio {
namespace {

/** @brief Room between the edge of a line and its words, in font sizes. */
constexpr float LinePaddingInEms = 0.5F;

/** @brief What a mark is called at the end of its line, its color and its tooltip. */
struct MarkWords final
{
    char const* word = "";
    ImVec4 color;
    char const* help = nullptr;
};

MarkWords WordsOf(StageRow::Mark mark)
{
    switch (mark)
    {
    case StageRow::Mark::Done: return {"done", HealthColor(editor::Health::Good), "The training passed this stage."};
    case StageRow::Mark::Current: return {"now", PrimaryAccent, "The training is at this stage."};
    case StageRow::Mark::ToCome: return {"", MutedText, "The training has not reached this stage."};
    case StageRow::Mark::None: break;
    }
    return {"", ImGui::GetStyleColorVec4(ImGuiCol_Text), nullptr};
}

/** @brief One line. @return Whether it was clicked. */
bool DrawLine(StageRow const& stage, std::size_t index, bool shown, float numberWidth)
{
    ImGuiStyle const& style = ImGui::GetStyle();
    float const padding = ImGui::GetFontSize() * LinePaddingInEms;
    ImVec2 const corner = ImGui::GetCursorScreenPos();
    ImVec2 const size(ImGui::GetContentRegionAvail().x, ImGui::GetFrameHeight());
    MarkWords const mark = WordsOf(stage.mark);
    bool const clicked = ImGui::Selectable(("###stage-" + std::to_string(index)).c_str(), shown, ImGuiSelectableFlags_None, size);
    ItemTooltip(mark.help);
    float const top = corner.y + (size.y - ImGui::GetTextLineHeight()) * 0.5F;
    float const nameStart = corner.x + padding + numberWidth + style.ItemInnerSpacing.x;
    float const markStart = corner.x + size.x - padding - ImGui::CalcTextSize(mark.word).x;
    ImGui::SetCursorScreenPos(ImVec2(corner.x + padding, top));
    FaintLine(std::to_string(index + 1).c_str());
    ImGui::SetCursorScreenPos(ImVec2(nameStart, top));
    TrimmedText(stage.name.c_str(), markStart - style.ItemInnerSpacing.x - nameStart,
        stage.mark == StageRow::Mark::ToCome && !shown ? MutedText : ImGui::GetStyleColorVec4(ImGuiCol_Text));
    if (mark.word[0] != '\0')
    {
        ImGui::SetCursorScreenPos(ImVec2(markStart, top));
        ImGui::TextColored(mark.color, "%s", mark.word);
    }
    ImGui::SetCursorScreenPos(corner);
    ImGui::Dummy(size);
    return clicked;
}

} // namespace

std::optional<std::size_t> DrawStageList(std::vector<StageRow> const& stages, std::size_t shown, std::size_t linesInSight)
{
    std::optional<std::size_t> clicked;
    float const pitch = ImGui::GetFrameHeightWithSpacing();
    auto const lines = static_cast<float>(std::min(stages.size(), linesInSight));
    if (ImGui::BeginChild("stage-list", ImVec2(0.F, lines * pitch - ImGui::GetStyle().ItemSpacing.y * 0.5F), ImGuiChildFlags_None, ImGuiWindowFlags_NoBackground))
    {
        // Follow a new selection, but leave the scrollbar alone while browsing a long plan.
        auto* const state = ImGui::GetStateStorage();
        ImGuiID const key = ImGui::GetID("listed-stage");
        bool const reveal = ImGui::IsWindowAppearing() || state->GetInt(key, -1) != static_cast<int>(shown);
        state->SetInt(key, static_cast<int>(shown));
        float const numberWidth = ImGui::CalcTextSize(std::to_string(stages.size()).c_str()).x;
        for (std::size_t index = 0; index < stages.size(); ++index)
        {
            if (DrawLine(stages[index], index, index == shown, numberWidth)) clicked = index;
            if (index == shown && reveal) ImGui::SetScrollHereY();
        }
    }
    ImGui::EndChild();
    return clicked;
}

} // namespace ppokit::studio
