// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Drawing of the lists of settings (documented in the header).
 */
#include "settings_rows.hpp"

#include "studio_theme.hpp"
#include "view_layout.hpp"

#include <imgui.h>

#include <algorithm>
#include <string>

namespace ppokit::studio {
namespace {

/** @brief Leave room for the name and a readable line of help beside the controls. */
constexpr float MinimumLabelInEms = 12.F;
/** @brief Width of the names once there is room, in font sizes. */
constexpr float LabelColumnInEms = 18.F;
/** @brief Width of the value column of a list of settings, in font sizes. */
constexpr float ValueColumnInEms = 12.F;
/** @brief Width of the field of a value, in font sizes: the rest of its column holds the unit. */
constexpr float ValueFieldInEms = 8.F;
/** @brief Width of the state column of a list of settings, in font sizes. */
constexpr float StateColumnInEms = 12.F;
/** @brief Padding above and under the row of a setting, in font sizes. */
constexpr float SettingRowPaddingInEms = 0.55F;

} // namespace

bool BeginSettings(char const* id, float valueInEms)
{
    float const em = ImGui::GetFontSize();
    float const valueColumn = std::max(valueInEms, ValueColumnInEms);
    // Two internal boundaries, each with padding on both sides.
    float const minimumWidth = em * (MinimumLabelInEms + valueColumn + StateColumnInEms)
        + 4.F * ImGui::GetStyle().CellPadding.x;
    bool const stacked = ImGui::GetContentRegionAvail().x < minimumWidth;
    bool const open = ImGui::BeginTable(id, stacked ? 1 : 3, ImGuiTableFlags_BordersInnerH);
    if (!open)
    {
        return false;
    }
    if (stacked)
    {
        ImGui::TableSetupColumn("Setting", ImGuiTableColumnFlags_WidthStretch);
        return true;
    }
    // The value is beside its name, whatever the width of the page: the eye does not cross an empty line.
    float const room = ImGui::GetContentRegionAvail().x - minimumWidth;
    ImGui::TableSetupColumn("Setting", ImGuiTableColumnFlags_WidthFixed, em * MinimumLabelInEms + std::min(room, em * (LabelColumnInEms - MinimumLabelInEms)));
    ImGui::TableSetupColumn("Value", ImGuiTableColumnFlags_WidthFixed, em * valueColumn);
    ImGui::TableSetupColumn("State", ImGuiTableColumnFlags_WidthStretch);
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

bool AdvancedSettingsFold(std::size_t count, bool& shown)
{
    return FoldLine("Advanced settings###advanced-settings", std::to_string(count).c_str(), shown);
}

} // namespace ppokit::studio
