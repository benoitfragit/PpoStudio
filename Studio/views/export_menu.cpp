// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The actions that export and import an agent (documented in the header).
 */
#include "export_menu.hpp"

#include "studio_icons.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

namespace ppokit::studio {
namespace {

using editor::ExportSource;

/** @brief Identifiers of the menu of the formats and of the one of the agents. */
constexpr char FormatsId[] = "export-format";
constexpr char AgentsId[] = "export-agent";

/** @brief Begins a menu under a control. Its right edge is about the one of the control: the menu stays over the page. */
bool BeginMenuUnder(char const* id, bool open, ImVec2 center, float width)
{
    if (open) ImGui::OpenPopup(id);
    ImGui::SetNextWindowPos(ImVec2(center.x + width * 0.5F, center.y + HeaderHeight() * 0.5F), ImGuiCond_Appearing, ImVec2(1.F, 0.F));
    return ImGui::BeginPopup(id);
}

std::optional<editor::ExportAction> DrawFormats(ExportSpots& spots)
{
    std::optional<editor::ExportAction> chosen;
    if (ImGui::MenuItem("C99")) chosen = editor::ExportAction::ExportC99;
    spots.c99 = ItemCenter();
    ItemTooltip("C code of the agent, with its test and a report of its memory and computations.");
    if (ImGui::MenuItem("ONNX")) chosen = editor::ExportAction::ExportOnnx;
    spots.onnx = ItemCenter();
    ItemTooltip("A model that other inference programs read.");
    return chosen;
}

std::optional<ExportSource> DrawAgents(ExportOffer const& offer, ExportSpots& spots)
{
    std::optional<ExportSource> chosen;
    if (ImGui::MenuItem("BEST", nullptr, offer.source == ExportSource::Best, offer.best)) chosen = ExportSource::Best;
    spots.best = ItemCenter();
    ItemTooltip(offer.best ? "The agent with the best evaluation." : "No BEST agent yet.");
    if (ImGui::MenuItem("LATEST", nullptr, offer.source == ExportSource::Latest, offer.latest)) chosen = ExportSource::Latest;
    spots.latest = ItemCenter();
    ItemTooltip(offer.latest ? "The agent of the last training save." : editor::TrainFirstHelp);
    return chosen;
}

} // namespace

ViewAction ExportViewAction(ExportOffer const& offer)
{
    bool const best = offer.source == ExportSource::Best;
    return {best ? "Export BEST" : "Export LATEST", "Saves this trained agent for another program: C99 or ONNX.", true, false,
        ViewAction::Place::Header, StudioIcon::Export, "Choose the agent to export."};
}

ViewAction ImportViewAction()
{
    return {"Import ONNX", "Checks an ONNX model against this project and saves it as a policy of its own.", true, false, ViewAction::Place::Menu};
}

ExportAnswer DrawExportMenus(ExportOffer const& offer, std::size_t index, bool clicked, ExportSpots* spots)
{
    ExportSpots drawn;
    ExportAnswer answer;
    // On a narrow page the action is behind the "..." of the header, without its arrow: the dialog has the same choice.
    bool const inMenu = ViewActionChoiceCenter(index).x == 0.F;
    float const width = inMenu ? ImGui::GetFrameHeight() : ViewActionWidth(ExportViewAction(offer));
    if (BeginMenuUnder(FormatsId, clicked, ViewActionCenter(index), width))
    {
        answer.format = DrawFormats(drawn);
        ImGui::EndPopup();
    }
    if (BeginMenuUnder(AgentsId, ViewActionChoice() == index, ViewActionChoiceCenter(index), SplitArrowWidth()))
    {
        answer.agent = DrawAgents(offer, drawn);
        ImGui::EndPopup();
    }
    if (spots) *spots = drawn;
    return answer;
}

} // namespace ppokit::studio
