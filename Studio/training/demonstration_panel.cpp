// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Implementation of the card "Demonstrations" (demonstration_panel.hpp).
 */
#include "demonstration_panel.hpp"

#include "step_field.hpp"
#include "studio_icons.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/number_text.hpp"

#include <imgui.h>

#include <algorithm>
#include <utility>

namespace ppokit::studio {
namespace {

constexpr double MostEpisodes = 100000.;
constexpr float EpisodesWidthInEms = 11.F;
/** @brief Choices nobody shows that are named; the others are counted. */
constexpr std::size_t NamedChoices = 3;

constexpr char const* RecordHelp =
    "The teacher of the environment plays that many episodes, each from another start. What it sees and does is written in "
    "the folder demonstrations, in place of its previous recording. The files you put there yourself are kept.\n\n"
    "More episodes show more situations: a copy that is not good enough usually needs more of them.";
constexpr char const* ImproveHelp =
    "Prepares the next training; you then press Train. The learning algorithm becomes SAC or PPO, whichever the network of the "
    "project is made for, and starts from the best copy.\n\n"
    "Nothing is lost: the copy and its settings are kept in the folder demonstrations, its run in the archive.";
constexpr char const* FilesHelp =
    "Every .csv file of the folder demonstrations is learned from: recordings of the teacher, and your own, such as the "
    "log of a machine. One line per decision, with the columns the agent observes and the commands of the teacher.";

} // namespace

void DemonstrationPanel::Draw(DemonstrationContext const& context)
{
    BeginCard("demonstrations", "Demonstrations", "what the agent copies", FilesHelp);
    if (context.shown != nullptr && context.shown->Ready()) DrawRecorded(*context.shown);
    // Why nothing can start, and the same button, are on the first line of the page.
    else if (context.shown == nullptr || context.shown->problem.empty()) MutedWrapped("None yet.");
    if (context.recording) MutedWrapped("The teacher plays and is recorded...");
    else DrawRecord(context);
    EndCard();
    if (context.copied && !context.recording) DrawNext(context);
}

void DemonstrationPanel::DrawRecorded(editor::DemonstrationSummary const& shown)
{
    BeginFigures("demonstrations", 3);
    DrawFigure({"Episodes", std::to_string(shown.episodes), editor::CountText(shown.decisions, "decision")});
    DrawFigure({"To learn from", std::to_string(shown.episodes - shown.kept), {}});
    DrawFigure({"Kept aside", std::to_string(shown.kept), shown.kept == 0 ? "nothing checks the copy" : "to check the copy"});
    EndFigures();
    for (demonstrations::File const& file : shown.files)
        MutedWrapped((file.path.filename().u8string() + ": " + editor::CountText(file.episodes, "episode") + ", " + editor::CountText(file.lines, "decision")).c_str());
    if (shown.neverShown.empty()) return;
    std::string text = "Never shown, so the agent cannot learn it: ";
    for (std::size_t index = 0; index < std::min(NamedChoices, shown.neverShown.size()); ++index)
        text += (index == 0 ? "" : "; ") + shown.neverShown[index];
    if (shown.neverShown.size() > NamedChoices)
        text += "; and " + std::to_string(shown.neverShown.size() - NamedChoices) + " more";
    StatusLine(editor::Health::Watch, (text + ".").c_str());
}

void DemonstrationPanel::DrawRecord(DemonstrationContext const& context)
{
    double episodes = episodes_;
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * EpisodesWidthInEms);
    if (StepField("##demonstration_episodes", episodes, {1., MostEpisodes, NumberStep::Factor, true})) episodes_ = static_cast<int>(episodes);
    ItemTooltip("Number of episodes to record.");
    SettingUnit("episodes");
    ImGui::SameLine();
    bool const ready = context.blocked.empty();
    if (IconLabelButton("Record the teacher", StudioIcon::Watch, ready ? RecordHelp : context.blocked.c_str(), ready)) asked_ = true;
}

void DemonstrationPanel::DrawNext(DemonstrationContext const& context)
{
    constexpr char Improve[] = "Improve the copy";
    BeginCard("further", "Go further", "do better than the teacher",
        "A copy does at best about as well as its teacher. From there the agent can learn by itself, with the rewards, and pass it.");
    bool const ready = context.blocked.empty();
    if (IconLabelButton(Improve, StudioIcon::Curve, ready ? ImproveHelp : context.blocked.c_str(), ready)) improve_ = true;
    EndCard();
}

std::optional<std::size_t> DemonstrationPanel::TakeRequest()
{
    return std::exchange(asked_, false) ? std::optional(Episodes()) : std::nullopt;
}

} // namespace ppokit::studio
