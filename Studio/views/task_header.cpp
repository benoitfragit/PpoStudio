// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Drawing of the header of the pages of the task and of the check of the environment.
 */
#include "task_header.hpp"

#include "form_panel.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/number_text.hpp"

#include <imgui.h>

#include <algorithm>

namespace ppokit::studio {
namespace {

constexpr char CheckTitle[] = "Check environment";
/** @brief Room of the result of a check, in text lines: the buttons stay where they are when it arrives. */
constexpr float ReportRoomInLines = 4.F;

/** @brief What random play found: a line per finding, or that there is none. */
void DrawReport(editor::EnvironmentReport const& report)
{
    for (editor::EnvironmentFinding const& finding : report.findings)
        StatusLine(editor::Health::Watch, ((finding.problem ? "Problem: " : "Watch: ") + finding.signal).c_str(), finding.advice.c_str());
    if (report.insufficient) MutedWrapped("Not enough play to tell");
    else if (report.findings.empty()) StatusLine(editor::Health::Good, "No problem found");
    if ((report.episodes != 0 || report.steps != 0) && Fold("Details"))
        FaintLine((editor::CountText(report.episodes, "episode") + ", " + editor::CountText(report.steps, "step")).c_str());
}

} // namespace

TaskAction DrawTaskHeader(char const* title, char const* purpose, TaskHeaderModel const& model)
{
    using Place = ViewAction::Place;
    EnvironmentCheckModel const& check = model.check;
    auto const clicked = ViewHeader(title, purpose,
        {{CheckTitle, check.refusal ? check.refusal : "Plays a few games with random actions and the saved settings. Nothing is saved.",
             check.refusal == nullptr && !check.running, false, check.offered ? Place::Header : Place::Hidden},
            {"Open task.json", "Opens the file in your text editor. Rebuild the environment library after a change.", true, false, Place::Menu},
            {"Add a curriculum",
                model.curriculumRefusal ? model.curriculumRefusal : "Starts on easy scenarios first: creates and enables a plan with one stage.",
                model.curriculumRefusal == nullptr, false, model.addsCurriculum ? Place::Menu : Place::Hidden}});
    constexpr TaskAction Actions[] = {TaskAction::Check, TaskAction::OpenFile, TaskAction::AddCurriculum};
    return clicked ? Actions[*clicked] : TaskAction::None;
}

TaskAction DrawEnvironmentCheck(EnvironmentCheckModel const& check, bool asked)
{
    if (asked && !ImGui::IsPopupOpen(CheckTitle)) OpenDialog(CheckTitle);
    if (!BeginDialog(CheckTitle)) return TaskAction::None;
    float const top = ImGui::GetCursorPosY();
    if (check.running) MutedWrapped("Playing a few games with random actions...");
    else if (check.report) DrawReport(*check.report);
    float const room = ImGui::GetTextLineHeightWithSpacing() * ReportRoomInLines - (ImGui::GetCursorPosY() - top);
    ImGui::Dummy(ImVec2(0.F, std::max(0.F, room)));
    FormAnswer const answer = FormButtons({"Check again", StudioIcon::Train, "Plays again.", !check.running}, {}, check.running ? "Stop" : "Close");
    // Without a result it was stopped, or its task changed: there is nothing left to read.
    if (answer == FormAnswer::Cancel || (!asked && !check.running && !check.report)) CloseDialog();
    EndDialog();
    if (answer == FormAnswer::Accept) return TaskAction::Check;
    return answer == FormAnswer::Cancel && check.running ? TaskAction::Stop : TaskAction::None;
}

} // namespace ppokit::studio
