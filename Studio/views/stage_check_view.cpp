// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The latest agent played again on the stages it has passed, and what each check gave.
 */
#include "scenario_view.hpp"

#include "studio_theme.hpp"

#include <imgui.h>

#include <algorithm>
#include <string>

namespace ppokit::studio {
namespace {

constexpr char CheckLabel[] = "Check earlier stages";
constexpr char StopLabel[] = "Stop##stage-check";
constexpr char CardHelp[] = "Plays the latest agent again on the stages it has passed.\n"
                            "A percentage counts the episodes that met every yes/no condition; a dash means no result. "
                            "Only checks of the same stages, suite and seeds are compared.";
/** @brief Widths of the names of the stages and of one check, in font sizes. */
constexpr float StageColumnInEms = 11.F;
constexpr float CheckColumnInEms = 5.5F;
/** @brief Stages in sight in the table, and checks in one table: ImGui bounds the number of its columns. */
constexpr std::size_t RowsInSight = 6;
constexpr std::size_t ChecksPerTable = 64;
/** @brief Tint of a result that dropped: amber, mostly transparent. */
constexpr float DropTint = 0.18F;

/** @brief The result of one stage in one check. */
void DrawScore(std::vector<editor::StageScore> const& check, std::size_t stage)
{
    if (stage >= check.size() || !check[stage].assessed)
    {
        ImGui::TextDisabled("-");
        return;
    }
    editor::StageScore const& score = check[stage];
    if (!score.dropFrom)
    {
        ImGui::Text("%d %%", score.Percent());
        return;
    }
    ImVec4 const amber = HealthColor(editor::Health::Watch);
    ImGui::TableSetBgColor(ImGuiTableBgTarget_CellBg, ImGui::GetColorU32(ImVec4(amber.x, amber.y, amber.z, DropTint)));
    ImGui::TextColored(amber, "%d %%", score.Percent());
}

/** @brief The checks from `start` to before `end`, a column each, the newest first. */
void DrawChecks(editor::StageCheck const& check, std::size_t start, std::size_t end)
{
    std::size_t const stages = check.Total();
    auto const flags = ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollX | ImGuiTableFlags_ScrollY | ImGuiTableFlags_SizingFixedFit;
    float const height = ImGui::GetTextLineHeightWithSpacing() * static_cast<float>(std::min(stages, RowsInSight) + 2);
    if (!ImGui::BeginTable("stage-results", static_cast<int>(end - start + 1), flags, ImVec2(0, height))) return;
    float const em = ImGui::GetFontSize();
    ImGui::TableSetupScrollFreeze(1, 1);
    ImGui::TableSetupColumn("Stage", ImGuiTableColumnFlags_WidthFixed, em * StageColumnInEms);
    for (std::size_t i = end; i > start; --i)
        ImGui::TableSetupColumn(("Check " + std::to_string(i)).c_str(), ImGuiTableColumnFlags_WidthFixed, em * CheckColumnInEms);
    ImGui::TableHeadersRow();
    for (std::size_t stage = 0; stage < stages; ++stage)
    {
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::Text("%zu. %s", stage + 1, check.Stages()[stage].c_str());
        for (std::size_t i = end; i > start; --i)
            if (ImGui::TableNextColumn()) DrawScore(check.History()[i - 1], stage);
    }
    ImGui::EndTable();
}

} // namespace

void ScenarioView::DrawStageCheck()
{
    using Kind = editor::CurriculumResume::Kind;
    bool const available = savedProgress_.kind == Kind::Completed
        || (savedProgress_.kind == Kind::Continues && savedProgress_.index > 0);
    if (!available)
    {
        StopStageCheck();
        readStageChecks_ = true;
        return;
    }
    if (readStageChecks_ && !stageCheck_.Running())
    {
        stageCheck_.Reload();
        readStageChecks_ = false;
    }
    auto const& history = stageCheck_.History();
    std::string const played = history.empty() ? std::string()
        : stageCheck_.Suite() + ", " + std::to_string(stageCheck_.Episodes()) + " episodes per stage";
    BeginCard("stage-check", "Earlier stages", played.c_str(), CardHelp);
    DrawStageCheckAction();
    if (!stageCheck_.Error().empty()) StatusLine(editor::Health::Watch, stageCheck_.Error().c_str());
    if (!history.empty())
    {
        auto const& latest = history.back();
        for (std::size_t stage = 0; stage < std::min(latest.size(), stageCheck_.Total()); ++stage)
            if (latest[stage].dropFrom)
                ImGui::TextColored(HealthColor(editor::Health::Watch), "Stage %zu dropped from %d %% to %d %%", stage + 1,
                    *latest[stage].dropFrom, latest[stage].Percent());
        // The newest result is always visible.
        for (std::size_t end = history.size(); end > 0;)
        {
            std::size_t const start = end > ChecksPerTable ? end - ChecksPerTable : 0;
            ImGui::PushID(static_cast<int>(start));
            DrawChecks(stageCheck_, start, end);
            ImGui::PopID();
            end = start;
        }
    }
    EndCard();
}

void ScenarioView::DrawStageCheckAction()
{
    // At the end of the title: a check that starts or ends moves nothing under it.
    bool const running = stageCheck_.Running();
    std::string const progress = running
        ? "Checking stage " + std::to_string(stageCheck_.Completed() + 1) + " of " + std::to_string(stageCheck_.Total()) : std::string();
    ImVec2 const content = ImGui::GetCursorScreenPos();
    float const words = running ? ImGui::CalcTextSize(progress.c_str()).x + ImGui::GetStyle().ItemSpacing.x : 0.F;
    CardTitleEnd(ImVec2(words + ButtonWidth(running ? StopLabel : CheckLabel), ImGui::GetFrameHeight()));
    if (running)
    {
        ImGui::AlignTextToFramePadding();
        FaintLine(progress.c_str());
        ImGui::SameLine();
        if (ImGui::Button(StopLabel)) StopStageCheck();
    }
    else
    {
        ImGui::BeginDisabled(!editingAllowed_ || Dirty());
        if (ImGui::Button(CheckLabel)) stageCheck_.Start(stageRunner_);
        ImGui::EndDisabled();
        ItemTooltip(!editingAllowed_ ? "Stop the running program first." : Dirty() ? "Save or revert your changes first."
            : "Plays the latest agent on the stages it has passed. The results are kept here.");
    }
    ImGui::SetCursorScreenPos(content);
    ImGui::Dummy(ImVec2(0.F, 0.F));
}

} // namespace ppokit::studio
