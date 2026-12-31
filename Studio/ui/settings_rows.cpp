// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Drawing of the lists of settings (documented in the header).
 */
#include "settings_rows.hpp"

#include "studio_icons.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include <imgui.h>
#include <imgui_internal.h> // Whether the page is locked: the public header does not say it.

#include <algorithm>
#include <string>

namespace ppokit::studio {
namespace {

/** @brief Width of the names of a page, and the least they keep on a narrow one, in font sizes. */
constexpr float NamesInEms = 18.F;
constexpr float LeastNamesInEms = 12.F;
/** @brief Room of a unit after a field, and of the icon that puts a value back, in font sizes. */
constexpr float UnitInEms = 4.6F;
constexpr float MarkInEms = 2.F;
/** @brief Room above and under a row whose value is under its name, in font sizes. */
constexpr float StackedPaddingInEms = 0.55F;
/** @brief Room above the title of a group, in font sizes. */
constexpr float GroupRoomInEms = 0.5F;

/** @brief Width of the fields of the list being drawn, in font sizes (BeginSettings). */
float fieldInEms = SettingsColumns{}.field;

bool Stacked()
{
    return ImGui::TableGetColumnCount() == 1;
}

/** @brief The icon that puts the value back, on the line of the value. */
bool DrawBack(char const* value)
{
    if (Stacked()) ContinueLine(ImGui::GetFrameHeight());
    std::string const help = value != nullptr ? "Back to " + std::string(value) : "Undo this change";
    bool const live = (ImGui::GetCurrentContext()->CurrentItemFlags & ImGuiItemFlags_Disabled) == 0;
    // Every row has its own: the row keeps them apart.
    ImGui::PushID(ImGui::TableGetRowIndex());
    bool const back = IconButton("back-to-default", StudioIcon::Undo, help.c_str(), live);
    ImGui::PopID();
    return back;
}

} // namespace

bool BeginSettings(char const* id, SettingsColumns const& columns)
{
    float const em = ImGui::GetFontSize();
    float const least = columns.names > 0.F ? columns.names : LeastNamesInEms;
    float const usual = columns.names > 0.F ? columns.names : NamesInEms;
    float const available = ImGui::GetContentRegionAvail().x;
    // Two boundaries between the columns, each with padding on both sides.
    float const others = em * (columns.field + UnitInEms + MarkInEms) + 4.F * ImGui::GetStyle().CellPadding.x;
    bool const stacked = available < em * least + others;
    fieldInEms = columns.field;
    if (!ImGui::BeginTable(id, stacked ? 1 : 3)) return false;
    if (stacked)
    {
        ImGui::TableSetupColumn("Setting", ImGuiTableColumnFlags_WidthStretch);
        return true;
    }
    // The value is beside its name, whatever the width of the page: the eye does not cross an empty line.
    ImGui::TableSetupColumn("Setting", ImGuiTableColumnFlags_WidthFixed, std::clamp(available - others, em * least, em * usual));
    ImGui::TableSetupColumn("Value", ImGuiTableColumnFlags_WidthFixed, em * (columns.field + UnitInEms));
    ImGui::TableSetupColumn("State", ImGuiTableColumnFlags_WidthStretch);
    return true;
}

bool BeginSettings(char const* id, float valueInEms)
{
    SettingsColumns columns;
    columns.field = std::max(columns.field, valueInEms - UnitInEms);
    return BeginSettings(id, columns);
}

void EndSettings()
{
    ImGui::EndTable();
}

float SettingFieldWidth()
{
    return ImGui::GetFontSize() * fieldInEms;
}

void SettingGroup(char const* title)
{
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    ImGui::Dummy(ImVec2(0.F, ImGui::GetFontSize() * GroupRoomInEms));
    ImGui::PushStyleColor(ImGuiCol_Text, MutedText);
    TitleText(title);
    ImGui::PopStyleColor();
}

void SettingLabel(char const* label, char const* explanation)
{
    BeginSettingRow(label);
    SettingExplanation(explanation);
}

void BeginSettingRow(char const* label, bool flagged)
{
    bool const stacked = Stacked();
    // ImGui samples vertical padding at TableNextRow. Keep the wide layout unchanged.
    if (stacked) ImGui::PushStyleVarY(ImGuiStyleVar_CellPadding, ImGui::GetFontSize() * StackedPaddingInEms);
    ImGui::TableNextRow();
    if (stacked) ImGui::PopStyleVar();
    ImGui::TableNextColumn();
    if (stacked) ImGui::PushTextWrapPos(0.F);
    else ImGui::AlignTextToFramePadding();
    if (flagged) ImGui::PushStyleColor(ImGuiCol_Text, HealthColor(editor::Health::Watch));
    ImGui::TextUnformatted(label);
    if (flagged) ImGui::PopStyleColor();
    if (stacked) ImGui::PopTextWrapPos();
}

void SettingExplanation(char const* explanation)
{
    if (explanation != nullptr && explanation[0] != '\0') HelpMark(explanation);
    if (!Stacked()) ImGui::TableNextColumn();
    ImGui::SetNextItemWidth(SettingFieldWidth());
}

void SettingUnit(char const* unit)
{
    ImGui::SameLine();
    FaintLine(unit);
}

bool SettingState(SettingMark mark, char const* note)
{
    if (!Stacked()) ImGui::TableNextColumn();
    if (mark == SettingMark::Changed) return DrawBack(note);
    if (note == nullptr) return false;
    if (!Stacked()) ImGui::AlignTextToFramePadding();
    FaintLine(note);
    return false;
}

bool AdvancedSettingsFold(std::size_t count, bool& shown)
{
    return FoldLine("Advanced settings###advanced-settings", std::to_string(count).c_str(), shown);
}

} // namespace ppokit::studio
