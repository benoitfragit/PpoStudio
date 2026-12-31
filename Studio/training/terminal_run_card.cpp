// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Drawing of the card of a terminal run (documented in the header).
 */
#include "terminal_run_card.hpp"

#include "studio_theme.hpp"
#include "view_layout.hpp"

#include <imgui.h>

namespace ppokit::studio {

TerminalRunClick DrawTerminalRun(bool connected)
{
    TerminalRunClick clicked = TerminalRunClick::None;
    char const* const main = connected ? "Stop the run" : "Copy --control argument";
    BeginCard("terminal-run", "Terminal run", connected ? "connected" : "waiting for its command",
        "Append the private argument to the command that starts the training: the Studio then follows and steers it.");
    ImVec2 const content = ImGui::GetCursorScreenPos();
    float const width = ButtonWidth(main) + ImGui::GetStyle().ItemSpacing.x + ButtonWidth("Disconnect");
    CardTitleEnd(ImVec2(width, ImGui::GetFrameHeight()));
    if (ImGui::Button(main)) clicked = connected ? TerminalRunClick::Stop : TerminalRunClick::Copy;
    ItemTooltip(connected ? "Ends it after a complete update, with its checkpoint." : "Append this private argument when starting the training from a terminal.");
    ImGui::SameLine();
    if (ImGui::Button("Disconnect")) clicked = TerminalRunClick::Disconnect;
    ItemTooltip("The run goes on by itself; the Studio no longer steers it.");
    ImGui::SetCursorScreenPos(content);
    ImGui::Dummy(ImVec2(0.F, 0.F));
    EndCard();
    return clicked;
}

} // namespace ppokit::studio
