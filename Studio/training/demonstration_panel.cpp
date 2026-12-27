// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/demonstration_panel.cpp
 * @brief Implementation of the section "Demonstrations" (studio/demonstration_panel.hpp).
 */
#include "demonstration_panel.hpp"

#include "help_tooltip.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include <algorithm>
#include <utility>

namespace ppokit::studio {
namespace {

constexpr int MostEpisodes = 100000;
constexpr float EpisodesWidthInEms = 6.F;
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

std::string Count(std::size_t count, char const* one)
{
    return std::to_string(count) + " " + one + (count == 1 ? "" : "s");
}

} // namespace

std::string DescribeDemonstrations(editor::DemonstrationSummary const& shown)
{
    std::string text = Count(shown.episodes, "episode") + ", " + Count(shown.decisions, "decision") + ". ";
    return text + (shown.kept == 0 ? "All are learned from: none is kept aside to check the copy."
        : std::to_string(shown.episodes - shown.kept) + " to learn from, " + std::to_string(shown.kept)
            + " kept aside to check the copy.");
}

void DemonstrationPanel::Draw(DemonstrationContext const& context)
{
    ImGui::Spacing();
    SectionHeader("Demonstrations", "what the agent copies");
    if (context.shown != nullptr && context.shown->Ready())
    {
        editor::DemonstrationSummary const& shown = *context.shown;
        StatusLine(editor::Health::Good, DescribeDemonstrations(shown).c_str());
        HelpMark(FilesHelp);
        for (demonstrations::File const& file : shown.files)
        {
            MutedWrapped((file.path.filename().u8string() + ": " + Count(file.episodes, "episode") + ", " + Count(file.lines, "decision")).c_str());
        }
        if (!shown.neverShown.empty())
        {
            std::string text = "Never shown, so the agent cannot learn it: ";
            for (std::size_t index = 0; index < std::min(NamedChoices, shown.neverShown.size()); ++index)
                text += (index == 0 ? "" : "; ") + shown.neverShown[index];
            if (shown.neverShown.size() > NamedChoices)
                text += "; and " + std::to_string(shown.neverShown.size() - NamedChoices) + " more";
            StatusLine(editor::Health::Watch, (text + ".").c_str());
        }
    }
    else if (context.shown == nullptr || context.shown->problem.empty())
    {
        // Why nothing can start, and the same button, are on the first line of the page.
        MutedWrapped("None yet.");
        HelpMark(FilesHelp);
    }
    if (context.recording)
    {
        MutedWrapped("The teacher plays and is recorded...");
        return;
    }
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * EpisodesWidthInEms);
    if (ImGui::InputInt("##demonstration_episodes", &episodes_, 0)) episodes_ = std::clamp(episodes_, 1, MostEpisodes);
    ItemTooltip("Number of episodes to record.");
    ImGui::SameLine();
    ImGui::TextUnformatted("episodes");
    ImGui::SameLine();
    ImGui::BeginDisabled(!context.blocked.empty());
    if (ImGui::Button("Record the teacher")) asked_ = true;
    ImGui::EndDisabled();
    button_ = {(ImGui::GetItemRectMin().x + ImGui::GetItemRectMax().x) / 2.F,
        (ImGui::GetItemRectMin().y + ImGui::GetItemRectMax().y) / 2.F};
    ItemTooltip(context.blocked.empty() ? RecordHelp : context.blocked.c_str());
    if (!context.copied) return;
    ImGui::Spacing();
    SectionHeader("Go further", "do better than the teacher");
    MutedWrapped("A copy does at best about as well as its teacher. From there the agent can learn by itself, with the rewards, and pass it.");
    ImGui::BeginDisabled(!context.blocked.empty());
    if (ImGui::Button("Improve the copy")) improve_ = true;
    ImGui::EndDisabled();
    ItemTooltip(context.blocked.empty() ? ImproveHelp : context.blocked.c_str());
}

std::optional<std::size_t> DemonstrationPanel::TakeRequest()
{
    return std::exchange(asked_, false) ? std::optional(Episodes()) : std::nullopt;
}

} // namespace ppokit::studio
