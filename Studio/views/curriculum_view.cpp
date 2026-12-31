// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The page Curriculum: its header, one line that says where the training stands, the stages and the one chosen.
 */
#include "curriculum_access.hpp"
#include "scenario_view.hpp"
#include "stage_list.hpp"

#include "open_file.hpp"
#include "page_keys.hpp"
#include "studio_theme.hpp"

#include <imgui.h>

#include <algorithm>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::studio {
namespace {

using Json = nlohmann::ordered_json;
using ResumeKind = editor::CurriculumResume::Kind;

/** @brief The switch, and the button of the page of a curriculum that is not used: the messages name it so. */
constexpr char UseLabel[] = "Use a curriculum";
constexpr char UseHelp[] = "Train follows the stages, from easy to hard.\n"
                           "Without it, Train uses the environment as it is; the stages and the progress are kept.";
constexpr char UseLocked[] = "Stop the running program to change this.";
/** @brief Padding above and under the tick of the switch, in font sizes: its box is as high as the words beside it. */
constexpr float SwitchPaddingInEms = 0.08F;
/** @brief Narrowest status beside the switch, in font sizes: under it, the switch has its own line. */
constexpr float NarrowestStatusInEms = 14.F;
/** @brief Width of the stages beside the one chosen, and the narrowest card of a stage, in font sizes. */
constexpr float ListWidthInEms = 15.F;
constexpr float StageWidthInEms = 34.F;
/** @brief Stages in sight in a list beside the stage, and in one above it. */
constexpr std::size_t LinesBeside = 12;
constexpr std::size_t LinesAbove = 4;

/** @brief Width of the switch and of its words. */
float SwitchWidth()
{
    ImGuiStyle const& style = ImGui::GetStyle();
    return ImGui::GetFontSize() * (1.F + 2.F * SwitchPaddingInEms) + style.ItemInnerSpacing.x + ImGui::CalcTextSize(UseLabel).x;
}

/** @brief The switch of the curriculum. @return True when it was clicked. */
bool DrawSwitch(bool enabled)
{
    bool on = true;
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding,
        ImVec2(ImGui::GetStyle().FramePadding.x, ImGui::GetFontSize() * SwitchPaddingInEms));
    ImGui::BeginDisabled(!enabled);
    bool const clicked = ImGui::Checkbox(UseLabel, &on);
    ImGui::EndDisabled();
    ImGui::PopStyleVar();
    ItemTooltip(enabled ? UseHelp : UseLocked);
    return clicked;
}

/** @brief A part of the page of that width, for one card: the cards of two parts stand side by side. 0 takes what is left. */
void BeginPart(char const* id, float width)
{
    ImGui::BeginChild(id, ImVec2(width, 0.F), ImGuiChildFlags_AutoResizeY, ImGuiWindowFlags_NoBackground);
}

void EndPart()
{
    ImGui::EndChild();
}

/** @brief The names of the stages of a plan, in order. */
std::vector<std::string> NamesOf(runtime::OrchestrationPlan const& plan)
{
    std::vector<std::string> names;
    for (runtime::OrchestrationStage const& stage : plan.stages) names.push_back(stage.name);
    return names;
}

/** @brief Whether a published status speaks of another plan: a copied one can. */
bool SpeaksOfAnotherPlan(editor::CurriculumProgress const& progress, Json const& status, runtime::OrchestrationPlan const& plan)
{
    return (status.contains("plan") && status.at("plan") != plan.id) || progress.count > plan.stages.size()
        || progress.index >= progress.count || (progress.completed && progress.index + 1 != progress.count)
        || progress.stage != plan.stages[progress.index].name;
}

} // namespace

std::optional<bool> ScenarioView::DrawCurriculum()
{
    if (project_.externalCurriculum.empty()) return std::nullopt;
    DrawCurriculumHeader();
    if (!project_.curriculumEnabled)
    {
        BeginCard("curriculum-off");
        bool const use = EmptyState(StudioIcon::Curve, "No curriculum: Train uses the environment as it is.", nullptr,
            {UseLabel, editingAllowed_ ? UseHelp : UseLocked, EmptyAction::Look::Button, editingAllowed_});
        EndCard();
        return use ? std::optional<bool>(true) : std::nullopt;
    }
    CurriculumStanding const standing = Standing();
    bool const off = DrawCurriculumStatus(standing);
    // A file that does not read is said once, by the first line of the page (CurriculumProblem): why, where, and what to do.
    if (externalCurriculumError_.empty() && externalPlan_)
    {
        DrawStages(standing);
        DrawCurriculumRest();
        if (!stageRunner_.empty()) DrawStageCheck();
    }
    else if (externalCurriculumError_.empty())
    {
        // The file reads but ppokit-run would refuse it (said above): its values are shown as written.
        BeginCard("as-written", "The file as written", "read only");
        DrawSettingsForm(externalCurriculum_, Json::json_pointer{}, nullptr, {}, false);
        EndCard();
    }
    return off ? std::optional<bool>(false) : std::nullopt;
}

void ScenarioView::DrawCurriculumHeader()
{
    using Place = ViewAction::Place;
    enum : std::size_t { Reverted, Saved, Opened };
    bool const savable = externalDirty_ && editingAllowed_;
    Place const keep = externalDirty_ ? Place::Header : Place::Hidden;
    std::filesystem::path const file = project_.root / project_.externalCurriculum;
    std::string const place = file.lexically_normal().string();
    char const* const note = externalDirty_ ? "Unsaved changes"
        : !editingAllowed_ ? ReadOnlyWhileRunning
        : SavedInHeader() ? status_.c_str() : nullptr;
    std::optional<std::size_t> const action = ViewHeader("Curriculum",
        "Optional. Train on easy scenarios first and move on once the agent succeeds.",
        {{"Revert", "Drop the unsaved changes and read the file again.", savable, false, keep},
            {"Save", "Check the values, then write the curriculum file (Ctrl+S). They apply at the next Train.", savable, true, keep},
            {"Open the file", place.c_str(), true, false, Place::Menu}},
        note);
    if (action == std::optional<std::size_t>(Reverted)) RevertExternal();
    else if (action == std::optional<std::size_t>(Saved) || (SavePressed() && savable)) SaveExternal();
    else if (action == std::optional<std::size_t>(Opened)) OpenWithDefaultProgram(file);
}

bool ScenarioView::SavedInHeader() const noexcept
{
    return !statusIsError_ && !status_.empty() && status_ == saveAnswer_ && nextTrain_.kind != ResumeKind::Changed;
}

CurriculumStanding ScenarioView::Standing() const
{
    if (RestartsAtNextTrain())
    {
        // The status is the one of the curriculum as it was: what is true now is what Train does.
        return {editor::Health::Unknown, editor::CurriculumRestartText(nextTrain_), "The curriculum changed.", 0, std::nullopt};
    }
    if (!externalProgressError_.empty())
        return {editor::Health::Watch, "The progress of the curriculum cannot be read.", externalProgressError_, 0, std::nullopt};
    if (externalProgress_.is_null()) return StandingWithoutStatus();
    std::optional<editor::CurriculumProgress> const progress = editor::ReadCurriculumProgress(externalProgress_);
    if (!progress)
    {
        return {editor::Health::Unknown, "The progress file is not a curriculum status this Studio knows.",
            project_.externalCurriculumProgress, 0, std::nullopt};
    }
    if (filePlan_ && SpeaksOfAnotherPlan(*progress, externalProgress_, *filePlan_))
        return {editor::Health::Watch, "The reported progress does not match this curriculum.", {}, 0, std::nullopt};
    CurriculumStanding standing{editor::Health::Good, progress->position, progress->window, progress->index, progress->index};
    if (progress->completed)
    {
        standing.passed = progress->count;
        standing.current.reset();
    }
    // An evaluation or a budget of updates has no window of episodes: its last decision says where it stands.
    else if (!progress->countsEpisodes) standing.detail = progress->reason;
    return standing;
}

CurriculumStanding ScenarioView::StandingWithoutStatus() const
{
    // A training that never ran the curriculum has not started it, whatever it learned; one copied without its status
    // still says where it stands.
    std::size_t const stages = filePlan_ ? filePlan_->stages.size() : 0;
    if (savedProgress_.kind == ResumeKind::Completed)
    {
        return {editor::Health::Good,
            stages == 1 ? "Completed: its stage is passed" : "Completed: all " + std::to_string(stages) + " stages passed", {}, stages,
            std::nullopt};
    }
    if (savedProgress_.kind == ResumeKind::Continues && savedProgress_.index < stages)
    {
        return {editor::Health::Good, editor::StagePosition(savedProgress_.index, stages, savedProgress_.stage), {},
            savedProgress_.index, savedProgress_.index};
    }
    return {editor::Health::Unknown, "Not started yet.", {}, 0, std::nullopt};
}

bool ScenarioView::DrawCurriculumStatus(CurriculumStanding const& standing) const
{
    // One line, whatever there is to say: what must be corrected first, then what the last Save answered, then the training.
    bool const answered = !status_.empty() && !SavedInHeader() && !AnswersForSettings();
    editor::Health health = standing.health;
    std::string sentence = standing.sentence;
    std::string detail = standing.detail;
    if (answered || !draftProblem_.empty())
    {
        health = answered && !statusIsError_ ? editor::Health::Good : editor::Health::Watch;
        sentence = answered ? status_ : draftProblem_;
        detail.clear();
    }
    BeginCard("status");
    ImVec2 const start = ImGui::GetCursorScreenPos();
    float const width = ImGui::GetContentRegionAvail().x;
    float const besideSwitch = width - SwitchWidth() - ImGui::GetStyle().ItemSpacing.x;
    bool const beside = besideSwitch >= ImGui::GetFontSize() * NarrowestStatusInEms;
    StatusInLine(health, sentence, detail, beside ? besideSwitch : width);
    if (beside) ImGui::SetCursorScreenPos(ImVec2(start.x + width - SwitchWidth(), start.y - ImGui::GetFontSize() * SwitchPaddingInEms));
    bool const off = DrawSwitch(editingAllowed_);
    EndCard();
    return off;
}

void ScenarioView::DrawStages(CurriculumStanding const& standing)
{
    std::size_t const count = CurriculumStageCount();
    if (count == 0) return;
    std::size_t const preferred = RestartsAtNextTrain() ? nextTrain_.index : standing.current.value_or(0);
    std::size_t const chosen = std::min(selectedStage_.value_or(preferred), count - 1);
    // What the training does no longer changes the stage being edited.
    if (externalDirty_) selectedStage_ = chosen;
    float const em = ImGui::GetFontSize();
    float const gap = ImGui::GetStyle().ItemSpacing.y;
    bool const beside = ImGui::GetContentRegionAvail().x >= (ListWidthInEms + StageWidthInEms) * em + gap;
    BeginPart("stages-part", beside ? ListWidthInEms * em : 0.F);
    DrawStageListCard(standing, chosen, beside ? LinesBeside : LinesAbove);
    EndPart();
    if (beside) ImGui::SameLine(0.F, gap);
    BeginPart("stage-part", 0.F);
    // A click in the list, or "+ Add", can have changed the stage chosen and their number.
    DrawStageCard(std::min(selectedStage_.value_or(chosen), CurriculumStageCount() - 1));
    EndPart();
}

void ScenarioView::DrawStageListCard(CurriculumStanding const& standing, std::size_t chosen, std::size_t linesInSight)
{
    constexpr char Add[] = "+ Add";
    BeginCard("stages", "Stages");
    if (StagesCanChange())
    {
        ImVec2 const content = ImGui::GetCursorScreenPos();
        CardTitleEnd(ImGui::CalcTextSize(Add));
        ImGui::BeginDisabled(!editingAllowed_);
        bool const add = ImGui::TextLink(Add);
        ImGui::EndDisabled();
        ItemTooltip(editingAllowed_ ? "Add a stage after the one shown." : ReadOnlyWhileRunning);
        ImGui::SetCursorScreenPos(content);
        if (add) ChangeStage(editor::StageEdit::Add, chosen);
    }
    // The marks are those of the stages of the file: they hold as long as the draft has the same ones.
    bool const known = (standing.passed > 0 || standing.current) && filePlan_ && NamesOf(*filePlan_) == CurriculumStageNames();
    std::vector<StageRow> rows;
    for (std::string const& name : CurriculumStageNames())
    {
        std::size_t const place = rows.size();
        StageRow::Mark const mark = !known ? StageRow::Mark::None
            : standing.current == std::optional<std::size_t>(place) ? StageRow::Mark::Current
            : place < standing.passed ? StageRow::Mark::Done : StageRow::Mark::ToCome;
        rows.push_back({name, mark});
    }
    std::size_t const shown = std::min(selectedStage_.value_or(chosen), rows.size() - 1);
    if (auto const clicked = DrawStageList(rows, shown, linesInSight)) selectedStage_ = clicked;
    EndCard();
}

void ScenarioView::DrawCurriculumRest()
{
    // What a file of another format says for every stage: its values other than the list of stages. The ones of the
    // common format are with the rehearsals of a stage.
    if (StagesCanChange()) return;
    bool const common = editor::IsCommonCurriculum(externalCurriculum_);
    Json rest = Json::object();
    for (auto const& member : externalCurriculum_.items())
    {
        bool const stages = member.value().is_array() && member.value().size() == CurriculumStageCount()
            && !member.value().empty() && member.value().front().is_object();
        bool const identity = common && (member.key() == "schema" || member.key() == "id");
        if (!stages && !identity) rest[member.key()] = member.value();
    }
    if (rest.empty()) return;
    BeginCard("every-stage", "For every stage");
    CurriculumAccess access(*this);
    DrawSettingsForm(rest, Json::json_pointer{}, &access, {}, false);
    EndCard();
}

} // namespace ppokit::studio
