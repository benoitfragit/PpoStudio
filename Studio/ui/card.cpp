// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Drawing of the cards and of what they hold (documented in the header).
 */
#include "card.hpp"

#include "studio_theme.hpp"
#include "view_layout.hpp"

#include <algorithm>

namespace ppokit::studio {
namespace {

/** @brief Size of the number of a figure, as a share of body text. */
constexpr float FigureScale = 1.5F;
/** @brief Side of the icon of an empty page, and room above and under it, in font sizes. */
constexpr float EmptyIconInEms = 3.4F;
constexpr float EmptyRoomInEms = 1.6F;

/** @brief Whether the line of figures begun is in sight: nothing of it is drawn otherwise. */
bool figuresShown = false;

} // namespace

void BeginCard(char const* id, char const* title, char const* subtitle, char const* help)
{
    ImGui::PushStyleVar(ImGuiStyleVar_ChildBorderSize, 1.F);
    ImGui::PushStyleColor(ImGuiCol_ChildBg, PanelSurface);
    ImGui::PushStyleColor(ImGuiCol_Border, Hairline);
    ImGui::BeginChild(id, ImVec2(0.F, 0.F),
        ImGuiChildFlags_Borders | ImGuiChildFlags_AlwaysUseWindowPadding | ImGuiChildFlags_AutoResizeY | ImGuiChildFlags_NavFlattened);
    ImGui::PopStyleColor(2);
    ImGui::PopStyleVar();
    if (title == nullptr) return;
    ImGui::BeginGroup();
    TitleText(title);
    if (help != nullptr) HelpMark(help);
    if (subtitle != nullptr && subtitle[0] != '\0')
    {
        ContinueLine(ImGui::CalcTextSize(subtitle).x);
        ImGui::PushTextWrapPos(0.F);
        FaintLine(subtitle);
        ImGui::PopTextWrapPos();
    }
    ImGui::EndGroup();
    ImGui::Spacing();
}

void EndCard()
{
    ImGui::EndChild();
}

void CardTitleEnd(ImVec2 size)
{
    float const titleMiddle = ImGui::GetWindowPos().y + ImGui::GetStyle().WindowPadding.y - ImGui::GetScrollY() + ImGui::GetTextLineHeight() * 0.5F;
    ImGui::SetCursorScreenPos(ImVec2(ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x - size.x, titleMiddle - size.y * 0.5F));
}

bool CardAddButton(char const* help, bool enabled)
{
    constexpr char Label[] = "Add";
    ImVec2 const content = ImGui::GetCursorScreenPos();
    CardTitleEnd(ImVec2(IconLabelButtonWidth(Label), ImGui::GetFrameHeight()));
    bool const add = IconLabelButton(Label, StudioIcon::New, help, enabled);
    ImGui::SetCursorScreenPos(content);
    return add;
}

void BeginFigures(char const* id, int count)
{
    figuresShown = ImGui::BeginTable(id, std::max(count, 1), ImGuiTableFlags_SizingStretchSame);
}

void DrawFigure(Figure const& figure)
{
    if (!figuresShown) return;
    ImGui::TableNextColumn();
    ImGui::BeginGroup();
    FaintLine(figure.label.c_str());
    ImVec4 const color = figure.health == editor::Health::Unknown ? ImGui::GetStyleColorVec4(ImGuiCol_Text) : HealthColor(figure.health);
    ImGui::PushStyleColor(ImGuiCol_Text, color);
    TitleText(figure.value.c_str(), FigureScale);
    ImGui::PopStyleColor();
    if (!figure.caption.empty()) MutedWrapped(figure.caption.c_str());
    ImGui::EndGroup();
    ItemTooltip(figure.help.c_str());
}

void EndFigures()
{
    if (figuresShown) ImGui::EndTable();
    figuresShown = false;
}

bool FoldLine(char const* label, char const* summary, bool& open)
{
    float const em = ImGui::GetFontSize();
    float const height = ImGui::GetFrameHeight();
    ImVec2 const corner = ImGui::GetCursorScreenPos();
    char const* const end = VisibleEnd(label);
    float const gap = ImGui::GetStyle().ItemInnerSpacing.x;
    float const words = ImGui::CalcTextSize(label, end).x;
    float const extra = summary != nullptr && summary[0] != '\0' ? gap + ImGui::CalcTextSize(summary).x : 0.F;
    ImVec2 const size(std::min(em + gap + words + extra, ImGui::GetContentRegionAvail().x), height);
    if (ImGui::InvisibleButton(label, size)) open = !open;
    bool const hovered = ImGui::IsItemHovered();
    ImVec4 const color = hovered || open ? ImGui::GetStyleColorVec4(ImGuiCol_Text) : MutedText;
    PaintIcon(*ImGui::GetWindowDrawList(), open ? StudioIcon::Unfolded : StudioIcon::Folded,
        ImVec2(corner.x - em * 0.15F, corner.y + (height - em) * 0.5F), em, ImGui::GetColorU32(hovered ? PrimaryAccent : color));
    // Text of the window: it can be read and copied like any other.
    ImGui::SetCursorScreenPos(ImVec2(corner.x + em + gap, corner.y + ImGui::GetStyle().FramePadding.y));
    ImGui::PushStyleColor(ImGuiCol_Text, color);
    ImGui::TextUnformatted(label, end);
    ImGui::PopStyleColor();
    if (extra > 0.F)
    {
        ImGui::SameLine(0.F, gap);
        FaintLine(summary);
    }
    ImGui::SetCursorScreenPos(corner);
    ImGui::Dummy(size);
    return open;
}

bool Fold(char const* label, char const* summary, bool openAtFirst)
{
    ImGuiStorage* const storage = ImGui::GetStateStorage();
    ImGui::PushID("fold");
    ImGuiID const key = ImGui::GetID(label);
    bool open = storage->GetBool(key, openAtFirst);
    FoldLine(label, summary, open);
    // Kept from the first time on: a change of what the fold holds does not close it under the pointer.
    storage->SetBool(key, open);
    ImGui::PopID();
    return open;
}

bool EmptyState(StudioIcon icon, char const* sentence, char const* detail, EmptyAction const& action)
{
    float const em = ImGui::GetFontSize();
    float const width = ImGui::GetContentRegionAvail().x;
    ImGui::Dummy(ImVec2(0.F, em * EmptyRoomInEms));
    float const side = em * EmptyIconInEms;
    ImVec2 const cursor = ImGui::GetCursorScreenPos();
    PaintIcon(*ImGui::GetWindowDrawList(), icon, ImVec2(cursor.x + (width - side) * 0.5F, cursor.y), side, ImGui::GetColorU32(FaintText));
    ImGui::Dummy(ImVec2(0.F, side));
    CenteredText(sentence, ImGui::GetStyleColorVec4(ImGuiCol_Text), 1.F, true);
    if (detail != nullptr) CenteredText(detail, MutedText);
    bool clicked = false;
    if (action.label != nullptr)
    {
        bool const link = action.look == EmptyAction::Look::Link;
        float const taken = link ? ImGui::CalcTextSize(action.label, VisibleEnd(action.label)).x : ButtonWidth(action.label);
        ImGui::Spacing();
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.F, (width - taken) * 0.5F));
        ImGui::BeginDisabled(!action.enabled);
        clicked = (link ? ImGui::TextLink(action.label) : AccentButton(action.label)) && action.enabled;
        ImGui::EndDisabled();
        ItemTooltip(action.help);
    }
    ImGui::Dummy(ImVec2(0.F, em * EmptyRoomInEms));
    return clicked;
}

} // namespace ppokit::studio
