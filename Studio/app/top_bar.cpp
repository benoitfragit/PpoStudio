// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Drawing of the line at the top of a project (documented in the header).
 */
#include "top_bar.hpp"

#include "studio_theme.hpp"
#include "view_layout.hpp"

namespace ppokit::studio {
namespace {

/** @brief Size of the name of the project, as a share of body text. */
constexpr float NameScale = 1.12F;
/** @brief Diameter of the dot before the state and before a problem, in font sizes. */
constexpr float DotInEms = 0.42F;
/** @brief Room around the message, in font sizes, and the least it needs to be on the line. */
constexpr float MessageGapInEms = 1.2F;
constexpr float LeastMessageInEms = 8.F;

std::vector<ImVec2> centers;

float ActionsWidth(TopBar const& bar)
{
    float const spacing = ImGui::GetStyle().ItemSpacing.x;
    float width = bar.last ? bar.lastWidth + spacing : 0.F;
    for (ViewAction const& action : bar.actions) width += ViewActionWidth(action) + spacing;
    return width;
}

float DotWidth()
{
    return ImGui::GetFontSize() * DotInEms + ImGui::GetStyle().ItemInnerSpacing.x;
}

/** @brief A dot of the height of a button; the next item follows it. */
void Dot(editor::Health health)
{
    float const diameter = ImGui::GetFontSize() * DotInEms;
    float const height = ImGui::GetFrameHeight();
    ImVec2 const corner = ImGui::GetCursorScreenPos();
    ImGui::Dummy(ImVec2(diameter, height));
    ImGui::GetWindowDrawList()->AddCircleFilled(ImVec2(corner.x + diameter * 0.5F, corner.y + height * 0.5F), diameter * 0.5F,
        ImGui::GetColorU32(HealthColor(health)));
    ImGui::SameLine(0.F, ImGui::GetStyle().ItemInnerSpacing.x);
}

float RemedyWidth(TopBar const& bar)
{
    return bar.remedy != nullptr ? ImGui::GetStyle().ItemSpacing.x + ButtonWidth(bar.remedy) : 0.F;
}

/** @brief Width of the whole message, with its dot and its button. */
float MessageWidth(TopBar const& bar)
{
    return (bar.problem ? DotWidth() : 0.F) + ImGui::CalcTextSize(bar.message.c_str()).x + RemedyWidth(bar);
}

/** @brief The message on the line, cut at `width` pixels. @return True when its button was clicked. */
bool DrawMessage(TopBar const& bar, float width)
{
    if (bar.problem) Dot(editor::Health::Watch);
    ImGui::AlignTextToFramePadding();
    TrimmedText(bar.message.c_str(), width - (bar.problem ? DotWidth() : 0.F) - RemedyWidth(bar),
        bar.problem ? ImGui::GetStyleColorVec4(ImGuiCol_Text) : MutedText);
    if (bar.remedy == nullptr) return false;
    ImGui::SameLine();
    return ImGui::Button(bar.remedy);
}

/** @brief The message under the line, whole. @return True when its button was clicked. */
bool DrawMessageUnder(TopBar const& bar)
{
    if (bar.problem) StatusLine(editor::Health::Watch, bar.message.c_str());
    else MutedWrapped(bar.message.c_str());
    if (bar.remedy == nullptr) return false;
    ContinueLine(ButtonWidth(bar.remedy));
    return ImGui::SmallButton(bar.remedy);
}

} // namespace

TopBarClick DrawTopBar(TopBar const& bar)
{
    TopBarClick click;
    float const gap = ImGui::GetFontSize() * MessageGapInEms;
    float const lineEnd = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    click.back = IconButton("back", StudioIcon::Back, "Back to the start screen.");
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    TitleText(bar.name.c_str(), NameScale);
    ItemTooltip(bar.folder.c_str());
    float const nameEnd = ImGui::GetItemRectMax().x;

    // The state and the actions end the line; on a narrow window they go under it.
    float const right = lineEnd - DotWidth() - ImGui::CalcTextSize(bar.state.c_str()).x - ActionsWidth(bar);
    bool const oneLine = nameEnd + gap <= right;
    float const room = (oneLine ? right - gap : lineEnd) - (nameEnd + gap);
    bool const fits = MessageWidth(bar) <= room;
    // Cut, a message still says what happened; a problem is there to be read.
    bool const under = !bar.message.empty() && !fits && (bar.problem || room < ImGui::GetFontSize() * LeastMessageInEms);
    if (!bar.message.empty() && !under)
    {
        ImGui::SameLine(0.F, gap);
        click.remedy = DrawMessage(bar, room);
    }
    if (oneLine)
    {
        ImGui::SameLine();
        ImGui::SetCursorScreenPos(ImVec2(right, ImGui::GetCursorScreenPos().y));
    }
    ImGui::BeginGroup();
    Dot(editor::Health::Good);
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(MutedText, "%s", bar.state.c_str());
    ImGui::EndGroup();
    ItemTooltip(bar.stateHelp.c_str());
    centers.clear();
    for (std::size_t index = 0; index < bar.actions.size(); ++index)
    {
        ImGui::SameLine();
        if (DrawViewAction(bar.actions[index])) click.action = index;
        centers.push_back(ItemCenter());
    }
    if (bar.last)
    {
        ImGui::SameLine();
        bar.last();
    }
    if (under) click.remedy = DrawMessageUnder(bar);
    ImGui::Separator();
    return click;
}

ImVec2 TopBarActionCenter(std::size_t index)
{
    return index < centers.size() ? centers[index] : ImVec2(0.F, 0.F);
}

} // namespace ppokit::studio
