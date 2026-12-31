// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Drawing of the parts shared by the views (documented in the header).
 */
#include "view_layout.hpp"

#include "studio_theme.hpp"

#include <imgui.h>
#include <imgui_internal.h> // The text cut with an ellipsis: the public header does not have it.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

namespace ppokit::studio {
namespace {

/** @brief Diameter of the dot of a status line, in font sizes. */
constexpr float StatusDotInEms = 0.42F;
/** @brief Thickness of a thin bar, in font sizes. */
constexpr float ThinBarInEms = 0.25F;
/** @brief Room under which the detail of a state is left out of its line, in font sizes. */
constexpr float SmallestDetailInEms = 4.F;
/** @brief How long a link that copied something reads "Copied". */
constexpr double CopiedSeconds = 2.0;

/** @brief The colored dot before a state, as an item of the height of the text. */
void DrawStatusDot(editor::Health health)
{
    float const em = ImGui::GetFontSize();
    float const diameter = em * StatusDotInEms;
    ImVec2 const corner = ImGui::GetCursorScreenPos();
    ImGui::Dummy(ImVec2(diameter, em));
    ImGui::GetWindowDrawList()->AddCircleFilled(ImVec2(corner.x + diameter * 0.5F, corner.y + em * 0.5F),
        diameter * 0.5F, ImGui::GetColorU32(HealthColor(health)));
}

} // namespace

bool BeginViewColumn(char const* id)
{
    float const scale = ImGui::GetFontSize() / StudioFontSize;
    float const width = std::min(ImGui::GetContentRegionAvail().x, ViewColumnWidth * scale);
    // The column takes the height of its content: the page around it scrolls, not the column.
    return ImGui::BeginChild(id, ImVec2(width, 0.F), ImGuiChildFlags_AutoResizeY, ImGuiWindowFlags_NoBackground);
}

void EndViewColumn()
{
    ImGui::EndChild();
}

void BeginPageArea(char const* id, ImVec2 const& size)
{
    bool& scrolls = *ImGui::GetStateStorage()->GetBoolRef(ImGui::GetID(id));
    constexpr ImGuiCol Bar[] = {ImGuiCol_ScrollbarBg, ImGuiCol_ScrollbarGrab, ImGuiCol_ScrollbarGrabHovered, ImGuiCol_ScrollbarGrabActive};
    int const unseen = scrolls ? 0 : IM_ARRAYSIZE(Bar);
    for (int index = 0; index < unseen; ++index) ImGui::PushStyleColor(Bar[index], ImVec4());
    ImGui::BeginChild(id, size, ImGuiChildFlags_AlwaysUseWindowPadding, ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_AlwaysVerticalScrollbar);
    ImGui::PopStyleColor(unseen);
    scrolls = ImGui::GetScrollMaxY() > 0.F;
}

void SectionHeader(char const* title, char const* subtitle)
{
    ImGui::Spacing();
    TitleText(title);
    if (subtitle != nullptr && subtitle[0] != '\0')
    {
        float const required = ImGui::GetItemRectSize().x + ImGui::GetStyle().ItemSpacing.x
            + ImGui::CalcTextSize(subtitle).x;
        if (required <= ImGui::GetContentRegionAvail().x)
        {
            ImGui::SameLine();
        }
        ImGui::PushTextWrapPos(0.F);
        FaintLine(subtitle);
        ImGui::PopTextWrapPos();
    }
    ImGui::Separator();
}

void ContinueLine(float width, float gap)
{
    float const right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    float const space = gap < 0.F ? ImGui::GetStyle().ItemSpacing.x : gap;
    if (ImGui::GetItemRectMax().x + space + width <= right) ImGui::SameLine(0.F, space);
}

void TrimmedText(char const* text, float width, ImVec4 color, char const* help)
{
    ImVec2 const size = ImGui::CalcTextSize(text);
    bool const cut = size.x > width;
    // On a whole pixel, as ImGui draws every text. The baseline of a line of buttons is lower than the one of a line of text.
    ImVec2 const corner(std::floor(ImGui::GetCursorScreenPos().x),
        ImGui::GetCursorScreenPos().y + ImGui::GetCurrentWindow()->DC.CurrLineTextBaseOffset);
    ImVec2 const shown(cut ? std::max(width, 1.F) : size.x, size.y);
    ImGui::Dummy(ImVec2(shown.x, corner.y - ImGui::GetCursorScreenPos().y + size.y));
    ImGui::PushStyleColor(ImGuiCol_Text, color);
    float const end = corner.x + shown.x;
    // A text that fits is never cut, even where the rounding of its place leaves it a hair less than its width.
    if (cut) ImGui::RenderTextEllipsis(ImGui::GetWindowDrawList(), corner, ImVec2(end, corner.y + size.y), end, text, nullptr, &size);
    else ImGui::RenderText(corner, text, nullptr, false);
    ImGui::PopStyleColor();
    if (cut && help != nullptr) ItemTooltip((std::string(text) + "\n" + help).c_str());
    else ItemTooltip(cut ? text : help);
}

float ButtonWidth(char const* label)
{
    return ImGui::CalcTextSize(label, VisibleEnd(label)).x + ImGui::GetStyle().FramePadding.x * 2.F;
}

char const* VisibleEnd(char const* label) noexcept
{
    char const* const marker = std::strstr(label, "##");
    return marker != nullptr ? marker : label + std::strlen(label);
}

ImVec2 ItemCenter()
{
    ImVec2 const minimum = ImGui::GetItemRectMin();
    ImVec2 const maximum = ImGui::GetItemRectMax();
    return ImVec2((minimum.x + maximum.x) * 0.5F, (minimum.y + maximum.y) * 0.5F);
}

void StatusLine(editor::Health health, char const* sentence, char const* detail)
{
    float const lineEnd = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    DrawStatusDot(health);
    ImGui::SameLine();
    float const textStart = ImGui::GetCursorPosX();
    ImGui::PushTextWrapPos(0.F);
    TitleText(sentence);
    ImGui::PopTextWrapPos();
    if (detail == nullptr || detail[0] == '\0')
    {
        return;
    }
    // The detail follows the sentence when it fits on its line; else it wraps under it.
    float const spacing = ImGui::GetStyle().ItemSpacing.x;
    bool const fits = ImGui::GetItemRectMax().x + spacing + ImGui::CalcTextSize(detail).x <= lineEnd;
    if (fits)
    {
        ImGui::SameLine();
    }
    else
    {
        ImGui::SetCursorPosX(textStart);
    }
    ImGui::PushStyleColor(ImGuiCol_Text, MutedText);
    ImGui::PushTextWrapPos(0.F);
    ImGui::TextUnformatted(detail);
    ImGui::PopTextWrapPos();
    ImGui::PopStyleColor();
}

void StatusInLine(editor::Health health, std::string const& sentence, std::string const& detail, float width)
{
    float const end = ImGui::GetCursorScreenPos().x + width;
    DrawStatusDot(health);
    ImGui::SameLine();
    PushTitleFont();
    TrimmedText(sentence.c_str(), end - ImGui::GetCursorScreenPos().x, ImGui::GetStyleColorVec4(ImGuiCol_Text));
    PopTitleFont();
    if (detail.empty()) return;
    ImGui::SameLine();
    float const room = end - ImGui::GetCursorScreenPos().x;
    // Less than a word: the sentence says enough, and its line stays clean.
    if (room > ImGui::GetFontSize() * SmallestDetailInEms) TrimmedText(detail.c_str(), room, MutedText);
}

bool CopyLink(char const* label, std::string const& text)
{
    ImGui::PushID(label);
    ImGuiStorage* const storage = ImGui::GetStateStorage();
    ImGuiID const key = ImGui::GetID("copied-until");
    bool const copied = ImGui::GetTime() < static_cast<double>(storage->GetFloat(key, 0.F));
    // One identifier for both readings: the link stays the same item while its words change.
    bool const clicked = ImGui::TextLink(copied ? "Copied###link" : (std::string(label) + "###link").c_str());
    if (clicked)
    {
        ImGui::SetClipboardText(text.c_str());
        storage->SetFloat(key, static_cast<float>(ImGui::GetTime() + CopiedSeconds));
    }
    ImGui::PopID();
    return clicked;
}

void ThinBar(float fraction, float width)
{
    float const line = ImGui::GetTextLineHeight();
    float const thickness = ImGui::GetFontSize() * ThinBarInEms;
    ImVec2 const corner = ImGui::GetCursorScreenPos();
    // The bar takes the height of a line of text and is centered on it.
    ImGui::Dummy(ImVec2(width, line));
    ImVec2 const start(corner.x, corner.y + (line - thickness) * 0.5F);
    ImDrawList& drawList = *ImGui::GetWindowDrawList();
    drawList.AddRectFilled(start, ImVec2(start.x + width, start.y + thickness), ImGui::GetColorU32(FrameOutline),
        thickness * 0.5F);
    float const filled = width * std::clamp(fraction, 0.F, 1.F);
    if (filled > 0.F)
    {
        drawList.AddRectFilled(start, ImVec2(start.x + filled, start.y + thickness), ImGui::GetColorU32(PrimaryAccent),
            thickness * 0.5F);
    }
}

} // namespace ppokit::studio
