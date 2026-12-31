// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The card of a stage: its name and its actions, what passes it, what it sets in the environment, and what is
 *        rarely changed, folded.
 */
#include "curriculum_access.hpp"
#include "scenario_view.hpp"

#include "studio_theme.hpp"

#include <imgui.h>

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <string>
#include <utility>

namespace ppokit::studio {
namespace {

using Json = nlohmann::ordered_json;

/** @brief Width of a number inside the sentence of a promotion rule, in font sizes. */
constexpr float RuleNumberWidthInEms = 4.5F;
/** @brief Room the two ends of a range take with their words, in font sizes. */
constexpr float RangeInEms = 16.F;
/** @brief A share of episodes as the page shows it. */
constexpr double PercentOfShare = 100.;

/** @brief "1 of 4 blocks": how much of the training of a stage goes to the ones before it; empty when none does. */
std::string RehearsalSummary(runtime::OrchestrationPlan const& plan, std::size_t stage)
{
    auto const& weights = plan.stages[stage].rehearsalWeights;
    if (stage < weights.size())
    {
        auto const total = std::accumulate(weights.begin(), weights.end(), std::uint64_t{0});
        return std::to_string(total - weights[stage]) + " of " + std::to_string(total) + " blocks";
    }
    return stage > 0 && plan.rehearsalEveryBlocks > 0 ? "every " + std::to_string(plan.rehearsalEveryBlocks) + " blocks" : std::string();
}

/** @brief Whether a value is drawn on a line of its own, beside its name. */
bool IsOneLine(Json const& value)
{
    return editor::KindOf(value) == editor::SettingsKind::Field;
}

} // namespace

bool ScenarioView::StagesCanChange() const noexcept
{
    return task_ && externalPlan_ && editor::IsCommonCurriculum(externalCurriculum_);
}

nlohmann::ordered_json::json_pointer ScenarioView::EntryOfStage(std::size_t stage) const
{
    bool const common = editor::IsCommonCurriculum(externalCurriculum_);
    for (auto const& member : externalCurriculum_.items())
    {
        if (common && member.key() != "stages") continue;
        if (member.value().is_array() && member.value().size() == CurriculumStageCount() && member.value()[stage].is_object())
            return Json::json_pointer{} / member.key() / stage;
    }
    return Json::json_pointer{};
}

void ScenarioView::DrawStageCard(std::size_t stage)
{
    BeginCard("stage");
    DrawStageTitle(stage);
    // A structural action can replace both the document and its plan.
    stage = std::min(selectedStage_.value_or(stage), CurriculumStageCount() - 1);
    // A path, not a reference: a rule edited below can replace the whole draft.
    Json::json_pointer const entry = EntryOfStage(stage);
    ImGui::PushID(static_cast<int>(stage));
    DrawPromotionRule(stage, entry);
    if (!entry.empty()) DrawStageEntry(externalCurriculum_.at(entry), entry);
    ImGui::PopID();
    if (StagesCanChange())
    {
        // Not under the identifier of the stage: what is open stays open from one stage to the next.
        if (Fold("Promotion and evaluation")) DrawStageRuleOptions(stage);
        if (!task_->scenario.empty() && Fold("Choose parameters")) DrawStageParameters(stage);
        if (Fold("Rehearsals", RehearsalSummary(*externalPlan_, stage).c_str())) DrawRehearsals(stage);
    }
    EndCard();
}

void ScenarioView::DrawStageTitle(std::size_t stage)
{
    std::string const place = "Stage " + std::to_string(stage + 1);
    float const spacing = ImGui::GetStyle().ItemSpacing.x;
    float const actions = StagesCanChange() ? StageActionsWidth() + spacing : 0.F;
    PushTitleFont();
    TrimmedText(externalPlan_->stages[stage].name.c_str(),
        ImGui::GetContentRegionAvail().x - actions - spacing - ImGui::CalcTextSize(place.c_str()).x, ImGui::GetStyleColorVec4(ImGuiCol_Text));
    PopTitleFont();
    ImGui::SameLine();
    FaintLine(place.c_str());
    ImGui::Spacing();
    if (!StagesCanChange()) return;
    ImVec2 const content = ImGui::GetCursorScreenPos();
    CardTitleEnd(ImVec2(StageActionsWidth(), ImGui::GetFrameHeight()));
    DrawStageActions(stage);
    ImGui::SetCursorScreenPos(content);
    ImGui::Dummy(ImVec2(0.F, 0.F));
}

void ScenarioView::DrawPromotionRule(std::size_t stage, Json::json_pointer const& pointer)
{
    // The last stage moves on to nothing: passing it completes the curriculum.
    bool const last = stage + 1 == externalPlan_->stages.size();
    editor::PromotionSentence const sentence = editor::PromotionWords(externalPlan_->stages[stage], last);
    runtime::PromotionCriterion const& read = externalPlan_->stages[stage].promotion;
    bool const common = editor::IsCommonCurriculum(externalCurriculum_);
    Json::json_pointer const promotion = pointer / "promotion";
    // For a whole suite the runner scores a failure as zero, which can still meet the threshold of a hand-written plan.
    if (common && read.source == runtime::PromotionSource::Evaluation && read.metric.empty() && read.threshold == 0.)
    {
        std::string const suite = read.suite.empty() ? "Any training suite" : "Suite '" + read.suite + "'";
        StatusLine(editor::Health::Watch, "A threshold of 0 accepts even a failed evaluation.", suite.c_str());
        if (editingAllowed_) HelpMark("To require a pass, open Promotion and evaluation and select Suite passes again.");
    }
    else if (!sentence.fields.empty() && std::all_of(sentence.fields.begin(), sentence.fields.end(),
                 [&](std::string const& field) { return CanEditExternal((promotion / field).to_string()); }))
        DrawRuleFields(sentence, read, promotion);
    else
    {
        // As high as the line of fields it stands for: nothing moves when a program starts.
        FillInSentence rule;
        rule.Text(editor::PromotionRule(externalPlan_->stages[stage], last).c_str());
        // The common editor already displays the draft. Only historical plans keep the rule from disk until the next save.
        if (externalDirty_ && !common) rule.Text("(as saved)");
        return;
    }
    if (!sentence.notes.empty()) MutedWrapped(sentence.notes.c_str());
}

void ScenarioView::DrawRuleFields(editor::PromotionSentence const& sentence, runtime::PromotionCriterion const& read,
    Json::json_pointer const& promotion)
{
    Json const& values = externalCurriculum_.at(promotion);
    FillInSentence rule;
    for (std::size_t word = 0; word < sentence.words.size(); ++word)
    {
        rule.Text(sentence.words[word].c_str());
        if (word >= sentence.fields.size()) continue;
        std::string const& field = sentence.fields[word];
        // A number the file leaves out is the one ppokit-run reads in its place.
        bool const threshold = field == "threshold";
        double shown = threshold ? values.value(field, read.threshold) * (sentence.percent ? PercentOfShare : 1.)
            : static_cast<double>(values.value(field, field == "window" ? std::uint64_t{read.window} : std::uint64_t{read.updates}));
        // What is typed becomes what the file keeps (editor::CurriculumRuleValue): a share of episodes typed in percent, from
        // 1 to 100; at least 1 episode or update. Never a 0.
        std::string const path = (promotion / field).to_string();
        if (rule.Number(("##" + field).c_str(), shown, threshold ? "%.10g" : "%.0f", RuleNumberWidthInEms))
            SetExternalScalar(path, editor::CurriculumRuleValue(externalCurriculum_, path, shown));
    }
    if (read.source == runtime::PromotionSource::Evaluation && editor::IsRateMetric(read.metric))
    {
        double const target = values.value("threshold", read.threshold);
        if (target >= 0. && target <= 1.) ImGui::TextColored(PrimaryAccent, "Target  %.10g %%", target * PercentOfShare);
    }
    if (read.source == runtime::PromotionSource::Episode && !read.metric.empty() && read.metric != "success")
        MutedWrapped(("Success metric  " + read.metric).c_str());
}

void ScenarioView::DrawStageEntry(Json const& entry, Json::json_pointer const& pointer)
{
    CurriculumAccess access(*this);
    auto const payload = entry.find("payload");
    bool const absent = payload == entry.end();
    if (absent ? !editor::IsCommonCurriculum(externalCurriculum_) : !payload->is_object())
    {
        // A list of gates: the entry is the stage, with the fields the Studio may change.
        DrawSettingsForm(entry, pointer, &access, {}, false);
        return;
    }
    // The common format: the payload is what the stage sets in the environment. Its name is the title above and its
    // promotion the sentence above; the rest is in the parts folded below, or follows when they are not drawn.
    if (absent || payload->empty()) MutedWrapped("The environment runs as configured.");
    else
    {
        ImGui::PushID("payload");
        DrawStagePayload(*payload, pointer / "payload");
        ImGui::PopID();
    }
    if (StagesCanChange()) return;
    Json others = Json::object();
    for (auto const& member : entry.items())
        if (member.key() != "name" && member.key() != "payload" && member.key() != "promotion") others[member.key()] = member.value();
    if (others.empty()) return;
    ImGui::PushID("others");
    DrawSettingsForm(others, pointer, &access, {}, false);
    ImGui::PopID();
}

void ScenarioView::DrawStagePayload(Json const& payload, Json::json_pointer const& pointer)
{
    CurriculumAccess access(*this);
    bool const lines = std::any_of(payload.begin(), payload.end(), IsOneLine);
    if (lines && BeginSettings("sets", RangeInEms))
    {
        for (auto const& member : payload.items())
            if (IsOneLine(member.value())) DrawStageValue(member.key(), member.value(), pointer / member.key(), access);
        EndSettings();
    }
    for (auto const& member : payload.items())
    {
        if (IsOneLine(member.value())) continue;
        // An environment with groups of its own can fill several screens: each opens on demand.
        std::string const caption = editor::FieldCaption(member.key());
        if (Fold(caption.c_str(), std::to_string(member.value().size()).c_str()))
            DrawSettingsForm(member.value(), pointer / member.key(), &access, {}, false);
    }
}

void ScenarioView::DrawStageValue(std::string const& name, Json const& value, Json::json_pointer const& pointer, SettingsFormAccess& access)
{
    editor::StageValueShape const shape = task_ ? editor::ShapeOfStageValue(*task_, name, value) : editor::StageValueShape{};
    BeginSettingRow(editor::FieldCaption(name).c_str());
    // What the task allows, in plain words: never the place of the value in the file.
    ItemTooltip(shape.allowed.c_str());
    SettingExplanation(nullptr);
    ImGui::PushID(name.c_str());
    if (!shape.range) DrawEditableSetting(externalCurriculum_, pointer.to_string(), access);
    else
    {
        // Two numbers of a parameter the task declares with a range: where the environment draws from.
        char const* const words[] = {"from", "to"};
        for (std::size_t end = 0; end < 2; ++end)
        {
            if (end > 0) ImGui::SameLine();
            ImGui::AlignTextToFramePadding();
            ImGui::TextColored(MutedText, "%s", words[end]);
            ImGui::SameLine();
            DrawEditableSetting(externalCurriculum_, (pointer / end).to_string(), access, true);
        }
    }
    ImGui::PopID();
}

} // namespace ppokit::studio
