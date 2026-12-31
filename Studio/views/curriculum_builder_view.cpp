// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "scenario_view.hpp"

#include "ppokit/runtime/curriculum_draft.hpp"
#include "page_keys.hpp"
#include "studio_theme.hpp"

#include <algorithm>
#include <cstdio>
#include <imgui.h>

namespace ppokit::studio {
namespace {
using Json = editor::SettingsJson;
using editor::StageEdit;

bool Choose(char const* label, std::string& value, std::vector<std::string> const& choices, char const* empty = "Suite passes")
{
    bool changed = false;
    ImGui::SetNextItemWidth(std::min(ImGui::GetContentRegionAvail().x * .55F, ImGui::GetFontSize() * 18.F));
    if (ImGui::BeginCombo(label, value.empty() ? empty : value.c_str()))
    {
        for (auto const& choice : choices)
        {
            if (ImGui::Selectable(choice.empty() ? empty : choice.c_str(), choice == value))
            {
                value = choice;
                changed = true;
            }
        }
        ImGui::EndCombo();
    }
    return changed;
}

bool Count(char const* label, Json& object, std::string const& key, std::uint64_t initial)
{
    auto value = object.value(key, initial);
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * 7.F);
    if (!ImGui::InputScalar(label, ImGuiDataType_U64, &value)) return false;
    object[key] = value;
    return true;
}

bool Button(char const* label, bool enabled = true)
{
    auto const& style = ImGui::GetStyle();
    auto const width = ImGui::CalcTextSize(label).x + style.FramePadding.x * 2.F;
    if (ImGui::GetItemRectMax().x + style.ItemSpacing.x + width <= ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x)
        ImGui::SameLine();
    ImGui::BeginDisabled(!enabled);
    bool const pressed = ImGui::Button(label);
    ImGui::EndDisabled();
    return pressed;
}
} // namespace

void ScenarioView::CheckStageRules()
{
    draftProblem_.clear();
    stageSuites_.reset();
    if (!task_ || !externalPlan_ || !editor::IsCommonCurriculum(externalCurriculum_)) return;
    try
    {
        stageSuites_.emplace(project_.Evaluations(), task_->metrics);
        draftProblem_ = editor::CurriculumPlanProblem(*externalPlan_, *task_, &savedExternalCurriculum_);
        if (draftProblem_.empty()) draftProblem_ = editor::StageEvaluationProblem(*externalPlan_, &*stageSuites_);
    }
    catch (std::exception const& error)
    {
        draftProblem_ = error.what();
    }
}

bool ScenarioView::SetCurriculumDraft(Json draft, std::size_t selected)
{
    if (!CurriculumEditable() || !task_ || !editor::IsCommonCurriculum(externalCurriculum_)) return false;
    try
    {
        auto plan = runtime::ParseCurriculumDraft(draft);
        if (selected >= plan.stages.size()) throw std::invalid_argument("Select an existing stage.");
        draftProblem_ = editor::CurriculumPlanProblem(plan, *task_, &savedExternalCurriculum_);
        if (draftProblem_.empty())
            draftProblem_ = editor::StageEvaluationProblem(plan, stageSuites_ ? &*stageSuites_ : nullptr);
        externalPlan_ = std::move(plan);
        externalCurriculum_.swap(draft);
        externalDirty_ = externalCurriculum_ != savedExternalCurriculum_;
        selectedStage_ = selected;
        status_.clear();
        return true;
    }
    catch (std::exception const& error)
    {
        status_ = error.what();
        statusIsError_ = true;
        return false;
    }
}

bool ScenarioView::ChangeStage(StageEdit edit, std::size_t index, std::string const& name)
{
    if (!CurriculumEditable() || !task_ || !editor::IsCommonCurriculum(externalCurriculum_)) return false;
    try
    {
        Json draft = externalCurriculum_;
        auto const selected = editor::ChangeStage(draft, index, edit, *task_, name);
        return SetCurriculumDraft(std::move(draft), selected);
    }
    catch (std::exception const& error)
    {
        status_ = error.what();
        statusIsError_ = true;
        return false;
    }
}

void ScenarioView::DrawStageTools(std::size_t index)
{
    auto const count = CurriculumStageCount();
    if (ImGui::Button("Add stage")) { ChangeStage(StageEdit::Add, index); return; }
    ItemTooltip("Insert a stage after this one, using the task defaults.");
    if (Button("Duplicate")) { ChangeStage(StageEdit::Duplicate, index); return; }
    ItemTooltip("Copy this stage, including its scenario, rule and rehearsal weights.");
    if (Button("More actions")) ImGui::OpenPopup("Stage actions");
    bool rename = false, remove = false;
    if (ImGui::BeginPopup("Stage actions"))
    {
        rename = ImGui::MenuItem("Rename");
        if (ImGui::MenuItem("Earlier", nullptr, false, index > 0)) ChangeStage(StageEdit::Earlier, index);
        if (ImGui::MenuItem("Later", nullptr, false, index + 1 < count)) ChangeStage(StageEdit::Later, index);
        ImGui::Separator();
        remove = ImGui::MenuItem("Remove", nullptr, false, count > 1);
        ImGui::EndPopup();
    }
    // Both dialogs belong to the inspector. The menu closes as soon as an item is chosen.
    if (rename)
    {
        auto const& name = externalPlan_->stages[index].name;
        std::snprintf(stageName_.data(), stageName_.size(), "%s", name.size() < stageName_.size() ? name.c_str() : "");
        ImGui::OpenPopup("Stage name");
    }
    if (ImGui::BeginPopup("Stage name"))
    {
        if (ImGui::IsWindowAppearing()) ImGui::SetKeyboardFocusHere();
        bool const enter = ImGui::InputText("Name", stageName_.data(), stageName_.size(), ImGuiInputTextFlags_EnterReturnsTrue);
        if ((ImGui::Button("Apply name") || enter || AnswerPressed()) && ChangeStage(StageEdit::Rename, index, stageName_.data()))
            ImGui::CloseCurrentPopup();
        if (Button("Cancel") || CancelPressed()) ImGui::CloseCurrentPopup();
        if (statusIsError_ && !status_.empty()) ImGui::TextWrapped("%s", status_.c_str());
        ImGui::EndPopup();
    }
    if (remove) ImGui::OpenPopup("Stage removal");
    if (ImGui::BeginPopup("Stage removal"))
    {
        ImGui::PushTextWrapPos(ImGui::GetFontSize() * 22.F);
        ImGui::Text("Remove '%s' and its rehearsal weights?", externalPlan_->stages[index].name.c_str());
        ImGui::PopTextWrapPos();
        if (ImGui::Button("Remove stage") || AnswerPressed())
        {
            ChangeStage(StageEdit::Remove, index);
            ImGui::CloseCurrentPopup();
            ImGui::EndPopup();
            return;
        }
        if (Button("Cancel")) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
    ImGui::Spacing();
}

void ScenarioView::DrawStageRuleOptions(std::size_t index)
{
    auto const& stage = externalCurriculum_.at("stages")[index];
    Json rule = stage.at("promotion");
    std::vector<std::string> flags, suites;
    for (auto const& metric : task_->metrics)
        if (metric.kind == schema::MetricKind::Flag) flags.push_back(metric.name);
    if (stageSuites_)
        for (auto const& suite : stageSuites_->Suites())
            if (suite.duringTraining) suites.push_back(suite.name);
    std::vector<std::string> sources{"updates"};
    if (!flags.empty()) sources.push_back("episode");
    if (!suites.empty()) sources.push_back("evaluation");
    std::string source = rule.at("source");
    if (Choose("Advance on", source, sources) && rule.at("source") != source)
    {
        for (auto key : {"suite", "metric", "window", "updates", "threshold"}) rule.erase(key);
        rule["source"] = source;
        if (source == "episode")
        {
            rule["metric"] = flags.front();
            rule["window"] = 50;
            rule["threshold"] = 0.8;
        }
        else if (source == "evaluation") rule["suite"] = suites.front();
        else rule["updates"] = 20;
    }
    if (suites.empty()) HelpMark("Under Evaluation > Suite settings, enable During training and save a suite.");
    if (source == "episode")
    {
        std::string metric = rule.value("metric", "");
        if (Choose("Success flag", metric, flags)) rule["metric"] = metric;
    }
    if (source == "evaluation" && stageSuites_)
    {
        std::string suite = rule.value("suite", "");
        if (Choose("Suite", suite, suites, "Any training suite")) rule["suite"] = suite;
        auto metrics = stageSuites_->MetricNames();
        metrics.insert(metrics.begin(), "");
        std::string metric = rule.value("metric", "");
        if (Choose("Metric", metric, metrics))
        {
            if (metric.empty()) { rule.erase("metric"); rule.erase("threshold"); }
            else rule["metric"] = metric;
        }
        if (metric.empty())
            HelpMark("Set conditions under Evaluation > Suite settings > Pass if. A suite with no conditions passes on its first run.");
        else if (editor::IsRateMetric(metric))
            HelpMark("Enter the minimum rate above, from 0 to 1. For 80 %, enter 0.8.");
        else
            HelpMark("Enter the minimum value above. For an upper limit, choose Suite passes and set it under Evaluation > Suite settings > Pass if.");
    }
    bool advance = stage.value("auto_advance", true);
    bool const changedAdvance = ImGui::Checkbox("Advance automatically", &advance);
    if (index + 1 < CurriculumStageCount()) HelpMark("The following stages will not run until this is enabled.");
    double seconds = stage.value("max_seconds", 0.);
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * 7.F);
    bool const changedTime = NumberField("Time limit in seconds", seconds, "%.8g");
    HelpMark("Stop training after this many seconds on this stage. Zero disables the limit.");
    if (changedTime || changedAdvance || rule != stage.at("promotion"))
    {
        Json draft = externalCurriculum_;
        auto& changed = draft.at("stages")[index];
        changed["promotion"] = std::move(rule);
        if (changedAdvance) changed["auto_advance"] = advance;
        if (changedTime) changed["max_seconds"] = seconds;
        SetCurriculumDraft(std::move(draft), index);
    }
}

void ScenarioView::DrawStageParameters(std::size_t index)
{
    auto const& stage = externalCurriculum_.at("stages")[index];
    Json payload = stage.value("payload", Json::object());
    for (auto const& parameter : task_->scenario)
    {
        auto const& key = parameter.name;
        ImGui::PushID(key.c_str());
        bool enabled = payload.contains(key);
        if (ImGui::Checkbox(editor::FieldCaption(key).c_str(), &enabled))
        {
            if (enabled) payload[key] = editor::InitialStageValue(parameter);
            else payload.erase(key);
        }
        if (enabled && parameter.type == schema::ParameterType::Enum && payload[key].is_string())
        {
            auto value = payload.at(key).get<std::string>();
            if (Choose("Value", value, parameter.values)) payload[key] = value;
        }
        if (enabled && (parameter.type == schema::ParameterType::Float || parameter.type == schema::ParameterType::Int))
        {
            auto& value = payload.at(key);
            bool range = editor::ShapeOfStageValue(*task_, key, value).range;
            if ((range || value.is_number()) && ImGui::Checkbox("Send a range", &range))
            {
                auto const old = value;
                value = range ? Json::array({old, old}) : old.at(0);
            }
        }
        ImGui::PopID();
    }
    if (payload != stage.value("payload", Json::object()))
    {
        Json draft = externalCurriculum_;
        draft.at("stages")[index]["payload"] = std::move(payload);
        SetCurriculumDraft(std::move(draft), index);
    }
}

void ScenarioView::DrawRehearsals(std::size_t index)
{
    Json settings = Json::object();
    for (auto key : {"block_updates", "rehearsal_clock", "rehearsal_every_blocks"})
        if (externalCurriculum_.contains(key)) settings[key] = externalCurriculum_.at(key);
    auto const saved = settings;
    Count("Updates per block", settings, "block_updates", 20);
    HelpMark("A block is a group of training updates. These settings apply to all stages.");
    std::string clock = settings.value("rehearsal_clock", "stage");
    if (Choose("Count from", clock, {"stage", "run"})) settings["rehearsal_clock"] = clock;
    Count("Every N blocks", settings, "rehearsal_every_blocks", 0);
    HelpMark("Zero disables regular rehearsals. Otherwise rotate among earlier stages every N blocks.");
    if (settings.value("block_updates", 20ULL) == 0 || settings.value("rehearsal_every_blocks", 0ULL) == 1)
    {
        MutedWrapped("Use at least one update per block and a period of zero or at least two.");
        return;
    }
    auto const& stage = externalCurriculum_.at("stages")[index];
    Json weights = stage.value("rehearsal_weights", Json(nullptr));
    bool weighted = !weights.is_null();
    if (ImGui::Checkbox("Custom weights for this stage", &weighted))
    {
        if (weighted) weights = {{externalPlan_->stages[index].name, 1}};
        else weights = nullptr;
    }
    HelpMark("Weights replace the regular period. Use zero to skip an earlier stage and at least one for this stage.");
    if (weighted)
    {
        for (std::size_t i = 0; i <= index; ++i)
        {
            auto const& name = externalPlan_->stages[i].name;
            ImGui::PushID(static_cast<int>(i));
            Count(name.c_str(), weights, name, 0);
            ImGui::PopID();
        }
    }
    if (settings != saved || weights != stage.value("rehearsal_weights", Json(nullptr)))
    {
        Json draft = externalCurriculum_;
        draft.update(settings);
        if (weighted) draft.at("stages")[index]["rehearsal_weights"] = std::move(weights);
        else draft.at("stages")[index].erase("rehearsal_weights");
        SetCurriculumDraft(std::move(draft), index);
    }
}
} // namespace ppokit::studio
