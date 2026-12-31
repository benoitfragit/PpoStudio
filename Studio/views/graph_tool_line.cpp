// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Drawing of the line of tools of the network editor (documented in the header).
 */
#include "graph_tool_line.hpp"

#include "studio_icons.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>

namespace ppokit::studio {
namespace {

using editor::Network;

/** @brief The networks in the order of the line. */
constexpr std::array<Network, 3> ShownNetworks{Network::Actor, Network::Critic, Network::Observers};
/** @brief Space between two groups of tools, in font sizes. */
constexpr float GroupGapInEms = 0.8F;
/** @brief Width of the zoom, in font sizes: the same for "30 %" and "250 %". */
constexpr float ZoomWidthInEms = 3.6F;
constexpr char AddBlockLabel[] = "Add block";
constexpr char TeamCriticLabel[] = "Team critic";

std::vector<Segment> NetworkChoices()
{
    return {
        {"Actor", "Policy network: reads the observation, ends in the action heads."},
        {"Critic", "Value network: may also read what only the training knows, ends in one value."},
        {"Observers", "The visualiser that shows the game. It never changes the networks."},
    };
}

void DrawNetworks(Network shown, GraphToolClick& click)
{
    std::size_t chosen = 0;
    while (chosen + 1 < ShownNetworks.size() && ShownNetworks[chosen] != shown) ++chosen;
    if (std::optional<std::size_t> const other = Segments("network", NetworkChoices(), chosen)) click.network = ShownNetworks[*other];
}

/**
 * @brief A button that opens a page of the panel: lit while this page is shown, its icon alone when the line is short.
 * @return True when clicked.
 */
bool PageButton(char const* label, StudioIcon icon, std::string const& help, bool shown, bool enabled, bool words)
{
    // The name is in the tooltip when it is not on the button.
    if (!words) return IconButton(label, icon, (std::string(label) + ". " + help).c_str(), enabled);
    ImGui::PushStyleColor(ImGuiCol_Text, shown ? PrimaryAccent : ImGui::GetStyleColorVec4(ImGuiCol_Text));
    bool const clicked = IconLabelButton(label, icon, nullptr, enabled);
    ImGui::PopStyleColor();
    // In the color of every tooltip.
    ItemTooltip(help.c_str());
    return clicked;
}

/** @brief The zoom, at the right end of the line. */
void DrawZoom(float zoom, GraphToolClick& click)
{
    // What is looked at stays in view: the wheel zooms about the pointer, a button about the middle.
    if (IconButton("zoom-out", StudioIcon::ZoomOut, "Zoom out (mouse wheel down over the canvas)."))
    {
        click.tool = GraphTool::ZoomOut;
    }
    ImGui::SameLine(0.F, 0.F);
    char percentage[24];
    std::snprintf(percentage, sizeof percentage, "%.0f %%###zoom", 100.F * zoom);
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4());
    if (ImGui::Button(percentage, ImVec2(ImGui::GetFontSize() * ZoomWidthInEms, 0.F))) click.tool = GraphTool::ZoomReset;
    ImGui::PopStyleColor();
    ItemTooltip("Back to 100 %.");
    ImGui::SameLine(0.F, 0.F);
    if (IconButton("zoom-in", StudioIcon::ZoomIn,
            "Zoom in (mouse wheel up over the canvas). Shift and a drag, or the middle button, move the canvas."))
    {
        click.tool = GraphTool::ZoomIn;
    }
    ImGui::SameLine(0.F, 0.F);
    if (IconButton("fit", StudioIcon::Fit, "Show the whole network.")) click.tool = GraphTool::Fit;
}

/** @brief Width of DrawZoom, in pixels. */
float ZoomWidth()
{
    return ImGui::GetFrameHeight() * 3.F + ImGui::GetFontSize() * ZoomWidthInEms;
}

} // namespace

GraphToolClick DrawGraphTools(GraphTools const& tools, GraphToolPlaces& places)
{
    GraphToolClick click;
    places = GraphToolPlaces();
    float const gap = ImGui::GetFontSize() * GroupGapInEms;
    float const width = ImGui::GetContentRegionAvail().x;
    float const rightEnd = ImGui::GetCursorPosX() + width;
    // As if every tool were there: the line is the same for the three networks.
    float const wished = SegmentsWidth(NetworkChoices()) + IconLabelButtonWidth(AddBlockLabel) + IconLabelButtonWidth(TeamCriticLabel)
        + ImGui::GetFrameHeight() * 3.F + ZoomWidth() + gap * 4.F;
    bool const words = width >= wished;
    bool const editable = tools.locked.empty();
    auto const help = [&tools, editable](char const* usual) { return editable ? usual : tools.locked.c_str(); };
    DrawNetworks(tools.network, click);
    ImGui::SameLine(0.F, gap);
    if (PageButton(AddBlockLabel, StudioIcon::New, help("Shows the blocks to add. Drag one onto the graph, or onto a wire to insert it there."),
            tools.blocksShown, editable, words))
    {
        click.tool = GraphTool::AddBlock;
    }
    places.addBlock = ItemCenter();
    ImGui::SameLine(0.F, gap);
    if (IconButton("remove", StudioIcon::Remove,
            help(tools.selection ? "Remove what is selected, with its wires (Del)." : "Remove (Del): select a block or a wire first."),
            editable && tools.selection))
    {
        click.tool = GraphTool::Remove;
    }
    places.remove = ItemCenter();
    ImGui::SameLine(0.F, 0.F);
    if (IconButton("undo", StudioIcon::Undo, help(tools.canUndo ? "Undo (Ctrl+Z)." : "Undo (Ctrl+Z): nothing to undo."),
            editable && tools.canUndo))
    {
        click.tool = GraphTool::Undo;
    }
    ImGui::SameLine(0.F, 0.F);
    if (IconButton("redo", StudioIcon::Redo, help(tools.canRedo ? "Redo (Ctrl+Y)." : "Redo (Ctrl+Y): nothing to redo."),
            editable && tools.canRedo))
    {
        click.tool = GraphTool::Redo;
    }
    // After the tools of every network: none of them moves when the critic of a team is shown.
    if (tools.teamOffered)
    {
        ImGui::SameLine(0.F, gap);
        if (PageButton(TeamCriticLabel, StudioIcon::Team, "What this critic sees of the whole team.", tools.teamShown, true, words))
        {
            click.tool = GraphTool::TeamCritic;
        }
        places.teamCritic = ItemCenter();
    }
    ImGui::SameLine();
    ImGui::SetCursorPosX(std::max(ImGui::GetCursorPosX(), rightEnd - ZoomWidth()));
    DrawZoom(tools.zoom, click);
    return click;
}

} // namespace ppokit::studio
