// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The actions that export and import an agent (documented in the header).
 */
#include "export_menu.hpp"

#include "studio_theme.hpp"
#include "view_layout.hpp"

namespace ppokit::studio {
namespace {

/** @brief Identifier of the menu of the formats. */
constexpr char MenuId[] = "export-format";

} // namespace

ViewAction ExportViewAction(ViewAction::Place place)
{
    return {"Export", "Saves a trained agent for another program: C99 or ONNX.", true, false, place, StudioIcon::Export};
}

ViewAction ImportViewAction()
{
    return {"Import ONNX", "Checks an ONNX model against this project and saves it as a policy of its own.", true, false, ViewAction::Place::Menu};
}

std::optional<editor::ExportAction> FormatMenu(bool open, ImVec2 button, FormatSpots* spots)
{
    if (open) ImGui::OpenPopup(MenuId);
    // Its right edge is about the one of the button: the menu stays over the page.
    ImGui::SetNextWindowPos(ImVec2(button.x + ViewActionWidth(ExportViewAction()) * 0.5F, button.y + HeaderHeight() * 0.5F),
        ImGuiCond_Appearing, ImVec2(1.F, 0.F));
    if (!ImGui::BeginPopup(MenuId)) return std::nullopt;
    std::optional<editor::ExportAction> chosen;
    if (ImGui::MenuItem("C99")) chosen = editor::ExportAction::ExportC99;
    if (spots) spots->c99 = ItemCenter();
    ItemTooltip("C code of the agent, with its test and a report of its memory and computations.");
    if (ImGui::MenuItem("ONNX")) chosen = editor::ExportAction::ExportOnnx;
    if (spots) spots->onnx = ItemCenter();
    ItemTooltip("A model that other inference programs read.");
    ImGui::EndPopup();
    return chosen;
}

} // namespace ppokit::studio
