// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/view_layout.cpp
 * @brief Drawing of the parts shared by the views (documented in the header).
 */
#include "view_layout.hpp"

#include "studio_theme.hpp"

#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace ppokit::studio {
namespace {

/** @brief The title of a view is this much larger than body text. */
constexpr float ViewTitleScale = 1.3F;
/** @brief Size of the names of the tabs of a page, as a share of body text. */
constexpr float PageTabScale = 1.15F;
/** @brief Room between two tabs of a page, in font sizes. */
constexpr float PageTabGapInEms = 1.4F;
/** @brief Thickness of the line under the tab shown, in font sizes. */
constexpr float PageTabLineInEms = 0.13F;
/** @brief Radius of the dot of a page, in text lines. */
constexpr float PageMarkInLines = 0.18F;
/** @brief Diameter of the dot of a status line, in font sizes. */
constexpr float StatusDotInEms = 0.42F;
/** @brief Leave room for the name and a readable line of help beside the controls. */
constexpr float MinimumLabelInEms = 12.F;
/** @brief Width of the value column of a list of settings, in font sizes. */
constexpr float ValueColumnInEms = 12.F;
/** @brief Width of the field of a value, in font sizes: the rest of its column holds the unit. */
constexpr float ValueFieldInEms = 8.F;
/** @brief Width of the state column of a list of settings, in font sizes. */
constexpr float StateColumnInEms = 12.F;
/** @brief Padding above and under the row of a setting, in font sizes. */
constexpr float SettingRowPaddingInEms = 0.55F;
/** @brief Thickness of a thin bar, in font sizes. */
constexpr float ThinBarInEms = 0.25F;
/** @brief How long a link that copied something reads "Copied". */
constexpr double CopiedSeconds = 2.0;

/** @brief Middle of each action of the header drawn last (ViewActionCenter). */
std::vector<ImVec2> lastActionCenters;
/** @brief Tabs of the next header (SetPageTabs), the one shown, the one clicked and where they were drawn. */
std::vector<PageTab> pageTabs;
std::size_t pageTabShown = 0;
std::optional<std::size_t> pageTabClicked;
std::vector<ImVec2> pageTabCenters;

/** @brief End of the visible part of an ImGui label: its "##identifier" suffix is not shown. */
char const* VisibleEnd(char const* label) noexcept
{
    char const* const marker = std::strstr(label, "##");
    return marker != nullptr ? marker : label + std::strlen(label);
}

/** @brief Width a button takes for `label`. */
float ButtonWidth(char const* label)
{
    return ImGui::CalcTextSize(label, VisibleEnd(label)).x + ImGui::GetStyle().FramePadding.x * 2.F;
}

/** @brief Width of the actions of a header, with its note and the spacing between them. */
float ActionsWidth(std::initializer_list<ViewAction> actions, char const* note)
{
    float const spacing = ImGui::GetStyle().ItemSpacing.x;
    float width = 0.F;
    if (note != nullptr)
    {
        width += ImGui::CalcTextSize(note).x + spacing;
    }
    for (ViewAction const& action : actions)
    {
        width += ButtonWidth(action.label) + spacing;
    }
    return std::max(0.F, width - spacing);
}

/** @brief One action of a header; true when clicked. */
bool DrawAction(ViewAction const& action)
{
    ImGui::BeginDisabled(!action.enabled);
    ImGui::PushStyleColor(ImGuiCol_Border, action.emphasized && action.enabled ? PrimaryAccent : FrameOutline);
    bool const pressed = ImGui::Button(action.label);
    ImGui::PopStyleColor();
    ImGui::EndDisabled();
    ItemTooltip(action.tooltip);
    return pressed && action.enabled;
}

/** @brief One line of faint text. */
void FaintLine(char const* text)
{
    ImGui::PushStyleColor(ImGuiCol_Text, FaintText);
    ImGui::TextUnformatted(text);
    ImGui::PopStyleColor();
}

/**
 * @brief One tab: its name, a line under the one shown, and its dot. The last item is then the tab with its dot.
 * @return Right end of the name: a dot that appears does not move the next tab.
 */
float DrawPageTab(std::size_t index)
{
    PageTab const& tab = pageTabs[index];
    bool const shown = index == pageTabShown;
    float const em = ImGui::GetFontSize();
    float const nameSize = ImGui::GetStyle().FontSizeBase * PageTabScale;
    ImGui::PushFont(nullptr, nameSize);
    ImVec2 const text = ImGui::CalcTextSize(tab.label.c_str());
    float const mark = tab.mark == PageMark::None ? 0.F : em;
    ImVec2 const corner = ImGui::GetCursorScreenPos();
    ImVec2 const size(text.x + mark, ImGui::GetFrameHeight());
    ImGui::PopFont();
    ImGui::PushID("page-tab");
    if (ImGui::InvisibleButton(tab.label.c_str(), size)) pageTabClicked = index;
    ImGui::PopID();
    bool const hovered = ImGui::IsItemHovered();
    ItemTooltip(tab.help.c_str(), tab.mark == PageMark::Problem ? ImGuiHoveredFlags_None : ImGuiHoveredFlags_ForTooltip);
    pageTabCenters[index] = ImVec2(corner.x + size.x * 0.5F, corner.y + size.y * 0.5F);
    // Drawn as text of the window: the names of the pages can be read and copied like any other.
    ImGui::PushFont(nullptr, nameSize);
    ImGui::SetCursorScreenPos(ImVec2(corner.x, corner.y + (size.y - text.y) * 0.5F));
    ImGui::TextColored(shown || hovered ? ImGui::GetStyleColorVec4(ImGuiCol_Text) : MutedText, "%s", tab.label.c_str());
    ImGui::PopFont();
    if (shown)
    {
        ImGui::GetWindowDrawList()->AddRectFilled(ImVec2(corner.x, corner.y + size.y - em * PageTabLineInEms),
            ImVec2(corner.x + text.x, corner.y + size.y), ImGui::GetColorU32(PrimaryAccent));
    }
    DrawPageMark(tab.mark, ImVec2(corner.x + size.x - em * 0.3F, pageTabCenters[index].y));
    ImGui::SetCursorScreenPos(corner);
    ImGui::Dummy(size);
    return corner.x + text.x;
}

/** @brief The title of a view, or the tabs of its menu entry, then the "?" of its purpose. */
void DrawTitle(char const* title, char const* purpose)
{
    ImGui::BeginGroup();
    pageTabCenters.assign(pageTabs.size(), ImVec2(0.F, 0.F));
    if (pageTabs.empty()) TitleText(title, ViewTitleScale);
    ImVec2 const start = ImGui::GetCursorScreenPos();
    float nameEnd = 0.F;
    for (std::size_t index = 0; index < pageTabs.size(); ++index)
    {
        if (index != 0) ImGui::SetCursorScreenPos(ImVec2(nameEnd + ImGui::GetFontSize() * PageTabGapInEms, start.y));
        nameEnd = DrawPageTab(index);
    }
    if (purpose != nullptr && purpose[0] != '\0') HelpMark(purpose);
    ImGui::EndGroup();
}

} // namespace

void DrawPageMark(PageMark mark, ImVec2 center)
{
    if (mark == PageMark::None) return;
    ImDrawList& drawList = *ImGui::GetWindowDrawList();
    float const radius = ImGui::GetTextLineHeight() * PageMarkInLines;
    if (mark == PageMark::Unsaved) drawList.AddCircle(center, radius, ImGui::GetColorU32(MutedText));
    else drawList.AddCircleFilled(center, radius,
            ImGui::GetColorU32(HealthColor(mark == PageMark::Problem ? editor::Health::Watch : editor::Health::Good)));
}

void SetPageTabs(std::vector<PageTab> tabs, std::size_t shown)
{
    pageTabs = std::move(tabs);
    pageTabShown = shown;
    pageTabClicked.reset();
    pageTabCenters.clear();
}

std::optional<std::size_t> TakePageTab()
{
    pageTabs.clear();
    return std::exchange(pageTabClicked, std::nullopt);
}

ImVec2 PageTabCenter(std::size_t index)
{
    return index < pageTabCenters.size() ? pageTabCenters[index] : ImVec2(0.F, 0.F);
}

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

std::optional<std::size_t> ViewHeader(char const* title, char const* purpose,
    std::initializer_list<ViewAction> actions, char const* note)
{
    float const lineStart = ImGui::GetCursorPosX();
    float const available = ImGui::GetContentRegionAvail().x;
    DrawTitle(title, purpose);
    float const titleWidth = ImGui::GetItemRectSize().x;
    std::optional<std::size_t> clicked;
    lastActionCenters.clear();
    if (actions.size() != 0 || note != nullptr)
    {
        float const actionsWidth = ActionsWidth(actions, note);
        // Beside the title when both fit, under it on a narrow window.
        if (titleWidth + ImGui::GetStyle().ItemSpacing.x + actionsWidth <= available)
        {
            ImGui::SameLine(lineStart + available - actionsWidth);
        }
        if (note != nullptr)
        {
            ImGui::AlignTextToFramePadding();
            FaintLine(note);
            if (actions.size() != 0)
            {
                ImGui::SameLine();
            }
        }
        std::size_t index = 0;
        for (ViewAction const& action : actions)
        {
            if (index != 0)
            {
                ImGui::SameLine();
            }
            if (DrawAction(action))
            {
                clicked = index;
            }
            ImVec2 const minimum = ImGui::GetItemRectMin();
            ImVec2 const maximum = ImGui::GetItemRectMax();
            lastActionCenters.emplace_back((minimum.x + maximum.x) * 0.5F, (minimum.y + maximum.y) * 0.5F);
            ++index;
        }
    }
    ImGui::Spacing();
    return clicked;
}

ImVec2 ViewActionCenter(std::size_t index)
{
    return index < lastActionCenters.size() ? lastActionCenters[index] : ImVec2(0.F, 0.F);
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

void StatusLine(editor::Health health, char const* sentence, char const* detail)
{
    float const em = ImGui::GetFontSize();
    float const diameter = em * StatusDotInEms;
    ImVec2 const corner = ImGui::GetCursorScreenPos();
    float const lineEnd = corner.x + ImGui::GetContentRegionAvail().x;
    ImGui::Dummy(ImVec2(diameter, em));
    ImGui::GetWindowDrawList()->AddCircleFilled(ImVec2(corner.x + diameter * 0.5F, corner.y + em * 0.5F),
        diameter * 0.5F, ImGui::GetColorU32(HealthColor(health)));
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

bool BeginSettings(char const* id)
{
    float const em = ImGui::GetFontSize();
    // Two internal boundaries, each with padding on both sides.
    float const minimumWidth = em * (MinimumLabelInEms + ValueColumnInEms + StateColumnInEms)
        + 4.F * ImGui::GetStyle().CellPadding.x;
    bool const stacked = ImGui::GetContentRegionAvail().x < minimumWidth;
    bool const open = ImGui::BeginTable(id, stacked ? 1 : 3, ImGuiTableFlags_BordersInnerH);
    if (!open)
    {
        return false;
    }
    ImGui::TableSetupColumn("Setting", ImGuiTableColumnFlags_WidthStretch);
    if (!stacked)
    {
        ImGui::TableSetupColumn("Value", ImGuiTableColumnFlags_WidthFixed, em * ValueColumnInEms);
        ImGui::TableSetupColumn("State", ImGuiTableColumnFlags_WidthFixed, em * StateColumnInEms);
    }
    return true;
}

void EndSettings()
{
    ImGui::EndTable();
}

void SettingLabel(char const* label, char const* explanation)
{
    BeginSettingRow(label);
    SettingExplanation(explanation);
}

void BeginSettingRow(char const* label, bool flagged)
{
    bool const stacked = ImGui::TableGetColumnCount() == 1;
    // ImGui samples vertical padding at TableNextRow. Keep the wide layout unchanged.
    if (stacked)
    {
        ImGui::PushStyleVarY(ImGuiStyleVar_CellPadding, ImGui::GetFontSize() * SettingRowPaddingInEms);
    }
    ImGui::TableNextRow();
    if (stacked) ImGui::PopStyleVar();
    ImGui::TableNextColumn();
    if (stacked) ImGui::PushTextWrapPos(0.F);
    else ImGui::AlignTextToFramePadding();
    if (flagged)
    {
        ImGui::TextColored(HealthColor(editor::Health::Watch), "%s", label);
    }
    else
    {
        ImGui::TextUnformatted(label);
    }
    if (stacked) ImGui::PopTextWrapPos();
}

void SettingExplanation(char const* explanation)
{
    if (explanation != nullptr && explanation[0] != '\0')
    {
        HelpMark(explanation);
    }
    if (ImGui::TableGetColumnCount() > 1) ImGui::TableNextColumn();
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * ValueFieldInEms);
}

void SettingUnit(char const* unit)
{
    ImGui::SameLine();
    FaintLine(unit);
}

bool SettingState(SettingMark mark, char const* note)
{
    if (ImGui::TableGetColumnCount() > 1)
    {
        ImGui::TableNextColumn();
        ImGui::AlignTextToFramePadding();
    }
    else if (mark == SettingMark::None && note == nullptr)
    {
        return false;
    }
    if (mark != SettingMark::Changed)
    {
        char const* const text = note != nullptr ? note : (mark == SettingMark::Default ? "default" : "");
        FaintLine(text);
        return false;
    }
    FaintLine(note != nullptr ? note : "changed");
    ImGui::SameLine(0.F, 0.F);
    FaintLine(" \xC2\xB7 ");
    ImGui::SameLine(0.F, 0.F);
    // Every row has its own Reset: the row keeps them apart.
    ImGui::PushID(ImGui::TableGetRowIndex());
    bool const reset = ImGui::TextLink("Reset");
    ImGui::PopID();
    return reset;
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

bool AdvancedSettingsLink(std::size_t count, bool& shown)
{
    std::string const label = shown ? std::string("Hide advanced settings###advanced-settings")
                                    : "Show " + std::to_string(count) + " advanced setting" + (count == 1 ? "" : "s")
                                          + "###advanced-settings";
    if (ImGui::TextLink(label.c_str()))
    {
        shown = !shown;
    }
    return shown;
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

void RangeBar(float from, float to, float width)
{
    float const line = ImGui::GetTextLineHeight();
    float const thickness = ImGui::GetFontSize() * ThinBarInEms;
    ImVec2 const corner = ImGui::GetCursorScreenPos();
    ImGui::Dummy(ImVec2(width, line));
    ImVec2 const start(corner.x, corner.y + (line - thickness) * 0.5F);
    ImDrawList& drawList = *ImGui::GetWindowDrawList();
    drawList.AddRectFilled(start, ImVec2(start.x + width, start.y + thickness), ImGui::GetColorU32(FrameOutline),
        thickness * 0.5F);
    float const low = std::clamp(std::min(from, to), 0.F, 1.F);
    float const high = std::clamp(std::max(from, to), 0.F, 1.F);
    // A single value is still seen: its part is never thinner than the bar is thick.
    float const filled = std::max((high - low) * width, thickness);
    float const left = std::min(start.x + low * width, start.x + width - filled);
    drawList.AddRectFilled(ImVec2(left, start.y), ImVec2(left + filled, start.y + thickness),
        ImGui::GetColorU32(PrimaryAccent), thickness * 0.5F);
}

void FillInSentence::Place(float width)
{
    if (!started_)
    {
        started_ = true;
        return;
    }
    // After an item the cursor is at the start of the next line: the line ends where the
    // content region does.
    float const lineEnd = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    float const space = ImGui::CalcTextSize(" ").x;
    if (ImGui::GetItemRectMax().x + space + width <= lineEnd)
    {
        ImGui::SameLine(0.F, space);
    }
}

void FillInSentence::Text(char const* text)
{
    char const* word = text;
    while (*word != '\0')
    {
        char const* end = std::strchr(word, ' ');
        if (end == nullptr)
        {
            end = word + std::strlen(word);
        }
        if (end != word)
        {
            Place(ImGui::CalcTextSize(word, end).x);
            // The words sit on the baseline of the fields of the sentence.
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted(word, end);
        }
        word = *end == '\0' ? end : end + 1;
    }
}

namespace {

/** @brief The number a text says from its first to its last character; nothing for any other text. */
std::optional<double> WholeNumber(char const* text)
{
    char* end = nullptr;
    double const number = std::strtod(text, &end);
    if (end == text) return std::nullopt;
    while (*end == ' ') ++end;
    if (*end != '\0' || !std::isfinite(number)) return std::nullopt;
    return number;
}

/** @brief The number field being typed in: one at a time has the keyboard. */
struct TypedNumber final
{
    ImGuiID field = 0;
    /** @brief What the field held when it was entered. */
    double before = 0.0;
    /** @brief Whether the text typed so far is a number. */
    bool readable = true;
};

} // namespace

bool NumberField(char const* id, double& value, char const* format)
{
    static TypedNumber typed;
    double const shown = value;
    char text[64];
    std::snprintf(text, sizeof text, format, value);
    bool const edited = ImGui::InputText(id, text, sizeof text,
        ImGuiInputTextFlags_CharsScientific | ImGuiInputTextFlags_AutoSelectAll);
    ImGuiID const field = ImGui::GetItemID();
    if (ImGui::IsItemActivated()) typed = {field, shown, true};
    if (typed.field != field) return false;
    if (edited)
    {
        std::optional<double> const number = WholeNumber(text);
        typed.readable = number.has_value();
        if (number) value = *number;
    }
    if (ImGui::IsItemDeactivated())
    {
        if (!typed.readable) value = typed.before;
        typed = {};
    }
    return value != shown;
}

bool SaveShortcut()
{
    if (!ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_S) || ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopup)) return false;
    if (ImGui::GetIO().WantTextInput) ImGui::SetWindowFocus(nullptr);
    return true;
}

bool FillInSentence::Number(char const* id, double& value, char const* format, float widthInEms)
{
    float const width = ImGui::GetFontSize() * widthInEms;
    Place(width);
    ImGui::SetNextItemWidth(width);
    PushMonoFont();
    bool const changed = NumberField(id, value, format);
    PopMonoFont();
    return changed;
}

bool FillInSentence::Whole(char const* id, int& value, float widthInEms)
{
    float const width = ImGui::GetFontSize() * widthInEms;
    Place(width);
    ImGui::SetNextItemWidth(width);
    PushMonoFont();
    bool const changed = ImGui::InputInt(id, &value, 0, 0);
    PopMonoFont();
    return changed;
}

bool FillInSentence::Choice(char const* id, int& index, char const* const* labels, int count, float widthInEms)
{
    float const width = ImGui::GetFontSize() * widthInEms;
    Place(width);
    ImGui::SetNextItemWidth(width);
    return ImGui::Combo(id, &index, labels, count);
}

bool FillInSentence::Checkbox(char const* label, bool& value)
{
    ImGuiStyle const& style = ImGui::GetStyle();
    Place(ImGui::GetFrameHeight() + style.ItemInnerSpacing.x + ImGui::CalcTextSize(label, VisibleEnd(label)).x);
    return ImGui::Checkbox(label, &value);
}

bool FillInSentence::Button(char const* label)
{
    Place(ButtonWidth(label));
    return ImGui::Button(label);
}

bool FillInSentence::Link(char const* label)
{
    Place(ImGui::CalcTextSize(label, VisibleEnd(label)).x);
    // The link sits on the baseline of the fields of the sentence.
    ImGui::AlignTextToFramePadding();
    return ImGui::TextLink(label);
}

} // namespace ppokit::studio
