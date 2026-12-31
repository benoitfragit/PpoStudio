// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Drawing of "How it learns" (documented in the header).
 */
#include "learning_guide_view.hpp"

#include "studio_theme.hpp"
#include "view_layout.hpp"

#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace ppokit::studio {
namespace {

/** @brief Height of a box of "How it learns", in text lines (its title, its caption and a margin). */
constexpr float BoxHeightInLines = 3.F;
/** @brief Room left around the text of a box, on each side, in font sizes. */
constexpr float BoxPaddingInEms = 0.6F;
/** @brief Space between two boxes, where the arrow is drawn, in font sizes. */
constexpr float ArrowGapInEms = 1.8F;
/** @brief Size of the head of an arrow, in font sizes. */
constexpr float ArrowHeadInEms = 0.35F;
/** @brief Offset of each box behind a stack (several agents), in font sizes. */
constexpr float StackOffsetInEms = 0.25F;
/** @brief The title of an explanation is this much larger than body text. */
constexpr float StepTitleScale = 1.1F;
/** @brief Half of a length: what centres one thing in another. */
constexpr float Half = 0.5F;
/** @brief Thickness of an arrow and of the outline of the chosen box; other outlines are 1 pixel. */
constexpr float BoldLine = 1.5F;
constexpr float ThinLine = 1.F;
/** @brief Half-width of an arrow head, as a share of its length. */
constexpr float ArrowHeadSpread = 0.7F;
/** @brief Space between a box and the arrow that leaves or reaches it, in font sizes. */
constexpr float ArrowClearanceInEms = 0.2F;
/** @brief Gap between the two boxes of a pair, as a multiple of the gap of the pipeline. */
constexpr float PairGapScale = 1.5F;
/** @brief Text lines a box shows: its title and its caption. */
constexpr float BoxTextLines = 2.F;
/** @brief Smallest side of a box: ImGui refuses an invisible button without a size. */
constexpr float SmallestBoxSide = 1.F;

/** @brief A diagram box at `corner`: drawn where it is, the cursor is not moved for the next item. */
struct BoxPlace final
{
    ImVec2 corner;
    ImVec2 size;
};

/** @brief The widest title or caption of `boxes`, with the padding of a box: the narrowest box that holds them. */
float BoxWidthFor(std::vector<editor::GuideBox> const& boxes)
{
    float widest = 0.F;
    for (editor::GuideBox const& box : boxes)
    {
        widest = std::max({widest, ImGui::CalcTextSize(box.title.c_str()).x, ImGui::CalcTextSize(box.caption.c_str()).x});
    }
    return widest + ImGui::GetFontSize() * BoxPaddingInEms * 2.F;
}

/** @brief One line of a box, centered in its width; an item, so that it is read like any text. */
void CenteredLine(std::string const& text, float left, float width, float top, ImVec4 color)
{
    float const textWidth = ImGui::CalcTextSize(text.c_str()).x;
    ImGui::SetCursorScreenPos(ImVec2(left + std::max(0.F, (width - textWidth) * Half), top));
    ImGui::TextColored(color, "%s", text.c_str());
}

/** @brief The outlines of the boxes behind a stack: several agents. */
void DrawStackBehind(ImDrawList& drawList, BoxPlace const& place, float offset)
{
    float const rounding = ImGui::GetStyle().FrameRounding;
    for (int depth = 2; depth >= 1; --depth)
    {
        float const shift = offset * static_cast<float>(depth);
        ImVec2 const topLeft(place.corner.x + shift, place.corner.y - shift);
        ImVec2 const bottomRight(topLeft.x + place.size.x, topLeft.y + place.size.y);
        drawList.AddRectFilled(topLeft, bottomRight, ImGui::GetColorU32(PanelSurface), rounding);
        drawList.AddRect(topLeft, bottomRight, ImGui::GetColorU32(FrameOutline), rounding);
    }
}

/**
 * @brief One box of a diagram: its title and caption centered, its explanation on hover.
 * @param id ImGui identifier of the box.
 * @param box What the box says.
 * @param place Where it is drawn.
 * @param selected True outlines it in the accent: its explanation is shown under the diagram.
 * @param stacked True draws two boxes behind it, for several agents.
 * @return True when clicked.
 */
bool DrawGuideBox(char const* id, editor::GuideBox const& box, BoxPlace place, bool selected, bool stacked)
{
    ImDrawList& drawList = *ImGui::GetWindowDrawList();
    float const offset = ImGui::GetFontSize() * StackOffsetInEms;
    if (stacked)
    {
        // The stack fits in the place of the box: the front box is smaller, the others rise behind it.
        place.corner.y += offset * 2.F;
        place.size = ImVec2(place.size.x - offset * 2.F, place.size.y - offset * 2.F);
        DrawStackBehind(drawList, place, offset);
    }
    // A column without width (a collapsed or just-created window) leaves no room: ImGui asserts on a zero size.
    place.size.x = std::max(place.size.x, SmallestBoxSide);
    place.size.y = std::max(place.size.y, SmallestBoxSide);
    ImGui::SetCursorScreenPos(place.corner);
    bool const clicked = ImGui::InvisibleButton(id, place.size);
    bool const hovered = ImGui::IsItemHovered();
    ItemTooltip(box.explanation.c_str());
    ImVec2 const bottomRight(place.corner.x + place.size.x, place.corner.y + place.size.y);
    float const rounding = ImGui::GetStyle().FrameRounding;
    drawList.AddRectFilled(place.corner, bottomRight, ImGui::GetColorU32(RaisedSurface), rounding);
    drawList.AddRect(place.corner, bottomRight, ImGui::GetColorU32(hovered || selected ? PrimaryAccent : FrameOutline),
        rounding, ImDrawFlags_None, selected ? BoldLine : ThinLine);
    float const line = ImGui::GetTextLineHeight();
    float const top = place.corner.y + (place.size.y - line * BoxTextLines) * Half;
    ImGui::PushClipRect(place.corner, bottomRight, true);
    CenteredLine(box.title, place.corner.x, place.size.x, top, ImGui::GetStyleColorVec4(ImGuiCol_Text));
    CenteredLine(box.caption, place.corner.x, place.size.x, top + line, FaintText);
    ImGui::PopClipRect();
    return clicked;
}

/** @brief An arrow from `from` to `to`, in the faint color of captions. */
void DrawArrow(ImVec2 from, ImVec2 to)
{
    ImDrawList& drawList = *ImGui::GetWindowDrawList();
    ImU32 const color = ImGui::GetColorU32(FaintText);
    float const dx = to.x - from.x;
    float const dy = to.y - from.y;
    float const length = std::sqrt(dx * dx + dy * dy);
    if (length <= 0.F)
    {
        return;
    }
    float const head = ImGui::GetFontSize() * ArrowHeadInEms;
    ImVec2 const along(dx / length, dy / length);
    ImVec2 const base(to.x - along.x * head, to.y - along.y * head);
    drawList.AddLine(from, base, color, BoldLine);
    drawList.AddTriangleFilled(to, ImVec2(base.x - along.y * head * ArrowHeadSpread, base.y + along.x * head * ArrowHeadSpread),
        ImVec2(base.x + along.y * head * ArrowHeadSpread, base.y - along.x * head * ArrowHeadSpread), color);
}

/** @brief An arrow between two boxes side by side. */
void ArrowBetween(BoxPlace const& left, BoxPlace const& right)
{
    float const gap = ImGui::GetFontSize() * ArrowClearanceInEms;
    DrawArrow(ImVec2(left.corner.x + left.size.x + gap, left.corner.y + left.size.y * Half),
        ImVec2(right.corner.x - gap, right.corner.y + right.size.y * Half));
}

/** @brief Puts the cursor under a diagram drawn from `origin`, `height` pixels high. */
void EndDiagram(ImVec2 origin, float height)
{
    ImGui::SetCursorScreenPos(origin);
    ImGui::Dummy(ImVec2(0.F, height));
}

/**
 * @brief The steps of an update as boxes, as many per row as the column holds, an arrow
 *        between two boxes of a row. A click on a box chooses the step explained under them.
 */
void DrawPipeline(OverviewGuide const& guide, std::size_t& chosen)
{
    std::size_t const count = guide.pipeline.size();
    float const gap = ImGui::GetFontSize() * ArrowGapInEms;
    float const available = ImGui::GetContentRegionAvail().x;
    float const narrowest = BoxWidthFor(guide.pipeline);
    std::size_t const perRow = std::clamp<std::size_t>(
        static_cast<std::size_t>(std::max(1.F, (available + gap) / (narrowest + gap))), 1, count);
    float const width = (available - gap * static_cast<float>(perRow - 1)) / static_cast<float>(perRow);
    float const height = ImGui::GetTextLineHeight() * BoxHeightInLines;
    float const rowGap = gap * Half;
    ImVec2 const origin = ImGui::GetCursorScreenPos();
    std::vector<BoxPlace> places;
    for (std::size_t step = 0; step < count; ++step)
    {
        std::size_t const column = step % perRow;
        std::size_t const row = step / perRow;
        BoxPlace const place{ImVec2(origin.x + static_cast<float>(column) * (width + gap),
                                 origin.y + static_cast<float>(row) * (height + rowGap)),
            ImVec2(width, height)};
        std::string const id = "##step-" + std::to_string(step);
        if (DrawGuideBox(id.c_str(), guide.pipeline[step], place, chosen == step, false))
        {
            chosen = step;
        }
        if (column != 0)
        {
            ArrowBetween(places.back(), place);
        }
        places.push_back(place);
    }
    std::size_t const rows = (count + perRow - 1) / perRow;
    EndDiagram(origin, static_cast<float>(rows) * height + static_cast<float>(rows - 1) * rowGap);
}

/** @brief The step chosen: its name and what it does. */
void DrawStepExplanation(OverviewGuide const& guide, std::size_t chosen)
{
    editor::GuideBox const& step = guide.pipeline[std::min(chosen, guide.pipeline.size() - 1)];
    ImGui::Spacing();
    TitleText(step.title.c_str(), StepTitleScale);
    ImGui::TextWrapped("%s", step.explanation.c_str());
}

/** @brief Two boxes side by side with an arrow from the first to the second; the cursor goes under them. */
void DrawBoxPair(char const* id, editor::GuideBox const& from, editor::GuideBox const& to, float width, bool stacked)
{
    float const gap = ImGui::GetFontSize() * ArrowGapInEms * PairGapScale;
    float const height = ImGui::GetTextLineHeight() * BoxHeightInLines;
    ImVec2 const origin = ImGui::GetCursorScreenPos();
    BoxPlace const left{origin, ImVec2(width, height)};
    BoxPlace const right{ImVec2(origin.x + width + gap, origin.y), ImVec2(width, height)};
    ImGui::PushID(id);
    DrawGuideBox("##from", from, left, false, stacked);
    DrawGuideBox("##to", to, right, false, false);
    ImGui::PopID();
    ArrowBetween(left, right);
    EndDiagram(origin, height);
}

/** @brief A team: what MAPPO changes, then the agents feeding the shared policy and the team state feeding the critic. */
void DrawTeam(OverviewGuide const& guide)
{
    SectionHeader("A team: MAPPO", "how teammates share what they learn");
    ImGui::TextWrapped("%s", guide.teamSummary.c_str());
    ImGui::Spacing();
    float const gap = ImGui::GetFontSize() * ArrowGapInEms * PairGapScale;
    float const width = std::min(BoxWidthFor(guide.team) + ImGui::GetFontSize() * StackOffsetInEms * 2.F,
        (ImGui::GetContentRegionAvail().x - gap) * Half);
    DrawBoxPair("acting", guide.team[0], guide.team[1], width, true);
    ImGui::Spacing();
    DrawBoxPair("judging", guide.team[2], guide.team[3], width, false);
    ImGui::TextColored(FaintText, "Hover a box for what it does. At play time only the first row runs.");
}

} // namespace

void DrawLearningGuide(OverviewGuide const& guide, std::size_t& chosen)
{
    if (!guide.updateSentence.empty()) MutedWrapped(guide.updateSentence.c_str());
    ImGui::Spacing();
    DrawPipeline(guide, chosen);
    DrawStepExplanation(guide, chosen);
    if (!guide.source.empty()) FaintLine(guide.source.c_str());
    if (guide.teamAgents > 0 && guide.team.size() == 4)
    {
        ImGui::Spacing();
        DrawTeam(guide);
    }
}

} // namespace ppokit::studio
