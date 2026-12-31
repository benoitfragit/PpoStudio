// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file task_header.cpp
 * @brief The environment check never changes the state of the Train button.
 */
#include "task_header.hpp"

#include "studio_theme.hpp"
#include "view_layout.hpp"

namespace ppokit::studio {
namespace {

void DrawReport(editor::EnvironmentReport const& report)
{
    constexpr ImVec4 Problem{1.F, 0.49F, 0.46F, 1.F};
    ImGui::PushTextWrapPos(0.F);
    for (editor::EnvironmentFinding const& finding : report.findings)
    {
        ImGui::TextColored(finding.problem ? Problem : HealthColor(editor::Health::Watch), "%s  %s",
            finding.problem ? "Problem" : "Watch", finding.signal.c_str());
        ContinueLine(ImGui::CalcTextSize(finding.advice.c_str()).x);
        ImGui::TextUnformatted(finding.advice.c_str());
    }
    if (report.insufficient) ImGui::TextColored(MutedText, "Not enough play to tell");
    else if (report.findings.empty()) ImGui::TextColored(HealthColor(editor::Health::Good), "No problem found");
    ImGui::PopTextWrapPos();
    if ((report.episodes != 0 || report.steps != 0) && ImGui::TreeNodeEx("Details", ImGuiTreeNodeFlags_NoAutoOpenOnLog))
    {
        ImGui::Text("%zu episode%s, %zu step%s", report.episodes, report.episodes == 1 ? "" : "s",
            report.steps, report.steps == 1 ? "" : "s");
        ImGui::TreePop();
    }
}

} // namespace

TaskAction DrawTaskHeader(bool runner, bool checking, std::optional<editor::EnvironmentReport> const& report,
    char const* refusal)
{
    constexpr char Purpose[] = "What the agent sees, controls and is rewarded for, as the environment defines it.";
    bool const compact = ImGui::GetContentRegionAvail().x < 18.F * ImGui::GetFontSize();
    ViewAction const Open{compact ? "Open JSON" : "Open task.json",
        "Open the file in your text editor. Rebuild the environment library after a change."};
    ViewAction const check = checking ? ViewAction{"Stop", "Stop checking the environment."}
        : ViewAction{compact ? "Check game" : "Check environment",
              refusal ? refusal : "Play a few games with random actions using the saved settings. Nothing is saved.", !refusal};
    // Keep Open task.json on the right when the check button shrinks to Stop.
    auto const clicked = runner ? ViewHeader("Task", Purpose, {check, Open}) : ViewHeader("Task", Purpose, {Open});
    if (runner && checking) MutedWrapped("Checking environment...");
    else if (runner && report) DrawReport(*report);
    if (!clicked) return TaskAction::None;
    if (!runner || *clicked == 1) return TaskAction::OpenFile;
    return checking ? TaskAction::Stop : TaskAction::Check;
}

} // namespace ppokit::studio
