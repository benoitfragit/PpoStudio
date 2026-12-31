// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The edits of a stage: its name and its place, then what passes it, what it sets and its rehearsals.
 */
#include "scenario_view.hpp"

#include "form_panel.hpp"
#include "studio_theme.hpp"

#include <imgui.h>

#include <algorithm>
#include <cstdio>
#include <iterator>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace ppokit::studio {
namespace {

using Json = editor::SettingsJson;
using editor::StageEdit;

constexpr char RenameTitle[] = "Rename the stage";
constexpr char RemoveTitle[] = "###remove-stage";
/** @brief Room between two actions of a stage, as a share of the space between two words. */
constexpr float ActionGapScale = 0.5F;
/** @brief Width of a list of names, in font sizes: the whole column of the values. */
constexpr float ListWidthInEms = 12.F;
/** @brief What a stage that waits for a whole suite is said to wait for. */
constexpr char SuitePasses[] = "Suite passes";
/** @brief Rule of a stage just given another way to be judged. */
constexpr int FirstWindow = 50;
constexpr double FirstShare = 0.8;
constexpr int FirstUpdates = 20;

/** @brief One choice of a list: what the file holds, and what the page calls it. */
struct Choice final
{
    std::string value;
    std::string label;
};

/** @brief The choices of a list of names of the project: each is called by its name. */
std::vector<Choice> Named(std::vector<std::string> const& names)
{
    std::vector<Choice> choices;
    for (std::string const& name : names) choices.push_back({name, name});
    return choices;
}

/**
 * @brief The list of a row of settings.
 * @param again Whether choosing the value it has counts too: something else goes with it.
 * @return True when `value` was chosen.
 */
bool Choose(char const* id, std::string& value, std::vector<Choice> const& choices, bool again = false)
{
    auto const held = std::find_if(choices.begin(), choices.end(), [&](Choice const& choice) { return choice.value == value; });
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * ListWidthInEms);
    if (!ImGui::BeginCombo(id, held == choices.end() ? value.c_str() : held->label.c_str())) return false;
    bool changed = false;
    for (Choice const& choice : choices)
    {
        if (!ImGui::Selectable(choice.label.c_str(), choice.value == value) || (choice.value == value && !again)) continue;
        value = choice.value;
        changed = true;
    }
    ImGui::EndCombo();
    return changed;
}

/** @brief The number of a row of settings, kept in the file under `key`. */
void Count(char const* id, Json& object, std::string const& key, std::uint64_t initial)
{
    auto value = object.value(key, initial);
    if (ImGui::InputScalar(id, ImGuiDataType_U64, &value)) object[key] = value;
}

/** @brief The ways a stage sets a parameter that are not a value of it: not at all, one number, two ends, or as the file has it. */
constexpr char NotSet[] = "";
constexpr char OneNumber[] = "/number";
constexpr char OneRange[] = "/range";
constexpr char AsWritten[] = "/other";

/** @brief How a stage sets a parameter: one of the ways above, or the value itself for a parameter with a list of them. */
std::string HowSet(schema::TaskSchema const& task, schema::ScenarioParameter const& parameter, Json const& payload)
{
    auto const value = payload.find(parameter.name);
    if (value == payload.end()) return NotSet;
    if (parameter.type == schema::ParameterType::Enum && value->is_string()) return value->get<std::string>();
    bool const number = parameter.type == schema::ParameterType::Float || parameter.type == schema::ParameterType::Int;
    if (number && value->is_number()) return OneNumber;
    return number && editor::ShapeOfStageValue(task, parameter.name, *value).range ? OneRange : AsWritten;
}

/** @brief The ways a stage can set a parameter, with the one it uses now. */
std::vector<Choice> WaysToSet(schema::ScenarioParameter const& parameter, std::string const& now)
{
    std::vector<Choice> ways{{NotSet, "As configured"}};
    if (parameter.type == schema::ParameterType::Bool || now == AsWritten) ways.push_back({AsWritten, "Set here"});
    if (parameter.type == schema::ParameterType::Enum)
        for (Choice& value : Named(parameter.values)) ways.push_back(std::move(value));
    if (parameter.type == schema::ParameterType::Float || parameter.type == schema::ParameterType::Int)
    {
        ways.push_back({OneNumber, "One number"});
        ways.push_back({OneRange, "A range"});
    }
    return ways;
}

/**
 * @brief Sets a parameter another way than `now`: the number it held becomes both ends of a range, the first end the number.
 *        Without a number to keep, it starts from the value of the task.
 */
void SetParameter(Json& payload, schema::ScenarioParameter const& parameter, std::string const& now, std::string const& how)
{
    if (how == NotSet)
    {
        payload.erase(parameter.name);
        return;
    }
    if (parameter.type == schema::ParameterType::Enum)
    {
        payload[parameter.name] = how;
        return;
    }
    bool const kept = now == OneNumber || now == OneRange;
    Json value = kept ? payload.at(parameter.name) : editor::InitialStageValue(parameter);
    if (how == OneRange && value.is_number()) value = Json::array({value, value});
    else if (how == OneNumber && value.is_array()) value = Json(value.front());
    payload[parameter.name] = std::move(value);
}

/** @brief Why a metric is judged as it is, or where its suite says so. */
char const* MetricHelp(std::string const& metric)
{
    if (metric.empty())
        return "Set conditions under Evaluation > Suite settings > Pass if. A suite with no conditions passes on its first run.";
    if (editor::IsRateMetric(metric)) return "Enter the minimum rate above, from 0 to 1. For 80 %, enter 0.8.";
    return "Enter the minimum value above. For an upper limit, choose Suite passes and set it under Evaluation > Suite settings > Pass if.";
}

/** @brief The rule of a stage that becomes judged on `source`: the numbers of the former one mean nothing there. */
void StartRule(Json& rule, std::string const& source, std::vector<std::string> const& flags, std::vector<std::string> const& suites)
{
    for (auto key : {"suite", "metric", "window", "updates", "threshold"}) rule.erase(key);
    rule["source"] = source;
    if (source == "episode")
    {
        rule["metric"] = flags.front();
        rule["window"] = FirstWindow;
        rule["threshold"] = FirstShare;
    }
    else if (source == "evaluation") rule["suite"] = suites.front();
    else rule["updates"] = FirstUpdates;
}

} // namespace

float ScenarioView::StageActionsWidth()
{
    constexpr int Actions = 5;
    return ImGui::GetFrameHeight() * Actions + ImGui::GetStyle().ItemSpacing.x * ActionGapScale * (Actions - 1);
}

void ScenarioView::DrawStageActions(std::size_t index)
{
    struct Action final
    {
        char const* id;
        StudioIcon icon;
        char const* help;
        bool possible;
    };
    std::size_t const count = CurriculumStageCount();
    bool const first = index == 0;
    bool const last = index + 1 == count;
    Action const actions[] = {
        {"##stage-rename", StudioIcon::Edit, "Rename", true},
        {"##stage-duplicate", StudioIcon::Copy, "Duplicate", true},
        {"##stage-earlier", StudioIcon::Up, first ? "It is the first stage." : "Move up", !first},
        {"##stage-later", StudioIcon::Unfolded, last ? "It is the last stage." : "Move down", !last},
        {"##stage-remove", StudioIcon::Remove, count > 1 ? "Remove" : "A curriculum has at least one stage.", count > 1},
    };
    std::optional<StudioIcon> pressed;
    for (Action const& action : actions)
    {
        if (&action != std::begin(actions)) ImGui::SameLine(0.F, ImGui::GetStyle().ItemSpacing.x * ActionGapScale);
        char const* const help = editingAllowed_ ? action.help : ReadOnlyWhileRunning;
        if (IconButton(action.id, action.icon, help, editingAllowed_ && action.possible)) pressed = action.icon;
    }
    if (pressed == StudioIcon::Edit)
    {
        std::string const& name = externalPlan_->stages[index].name;
        std::snprintf(stageName_.data(), stageName_.size(), "%s", name.size() < stageName_.size() ? name.c_str() : "");
        status_.clear();
        OpenDialog(RenameTitle);
    }
    else if (pressed == StudioIcon::Remove) OpenDialog(RemoveTitle);
    else if (pressed == StudioIcon::Copy) ChangeStage(StageEdit::Duplicate, index);
    else if (pressed == StudioIcon::Up) ChangeStage(StageEdit::Earlier, index);
    else if (pressed == StudioIcon::Unfolded) ChangeStage(StageEdit::Later, index);
    DrawRenameDialog(index);
    DrawRemoveDialog(index);
}

void ScenarioView::DrawRenameDialog(std::size_t index)
{
    if (!BeginDialog(RenameTitle)) return;
    if (ImGui::IsWindowAppearing()) ImGui::SetKeyboardFocusHere();
    ImGui::SetNextItemWidth(-1.F);
    bool const entered = ImGui::InputText("##stage-name", stageName_.data(), stageName_.size(),
        ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_AutoSelectAll);
    // The line of a refusal is there from the start: the buttons stay under the hand.
    if (statusIsError_ && !status_.empty()) StatusInLine(editor::Health::Watch, status_, {}, ImGui::GetContentRegionAvail().x);
    else ImGui::Dummy(ImVec2(0.F, ImGui::GetTextLineHeight()));
    bool const named = stageName_[0] != '\0';
    FormAnswer const answer = FormButtons({"Rename", StudioIcon::Edit, named ? nullptr : "Type its name first.", named});
    if (answer == FormAnswer::Cancel)
    {
        status_.clear();
        CloseDialog();
    }
    else if ((answer == FormAnswer::Accept || (entered && named)) && ChangeStage(StageEdit::Rename, index, stageName_.data())) CloseDialog();
    EndDialog();
}

void ScenarioView::DrawRemoveDialog(std::size_t index)
{
    // The dialog is one frame late to a stage that was the last: it is about one that exists.
    index = std::min(index, CurriculumStageCount() - 1);
    std::string const title = "Remove '" + externalPlan_->stages[index].name + "'?" + RemoveTitle;
    if (!BeginDialog(title.c_str())) return;
    MutedWrapped("Its rule, its values and its rehearsal weights go with it.");
    FormAnswer const answer = FormButtons({"Remove", StudioIcon::Remove});
    if (answer == FormAnswer::Accept) ChangeStage(StageEdit::Remove, index);
    if (answer != FormAnswer::None) CloseDialog();
    EndDialog();
}

void ScenarioView::DrawStageRuleOptions(std::size_t index)
{
    // A copy: a list opened below can replace the whole draft.
    Json const stage = externalCurriculum_.at("stages")[index];
    Json rule = stage.at("promotion");
    std::vector<std::string> flags;
    std::vector<std::string> suites;
    for (auto const& metric : task_->metrics)
        if (metric.kind == schema::MetricKind::Flag) flags.push_back(metric.name);
    if (stageSuites_)
        for (auto const& suite : stageSuites_->Suites())
            if (suite.duringTraining) suites.push_back(suite.name);
    if (!BeginSettings("rule-options")) return;
    ImGui::BeginDisabled(!editingAllowed_);
    DrawRuleSource(rule, flags, suites);
    bool advance = stage.value("auto_advance", true);
    SettingLabel("Advance automatically", "Off: the training stays at this stage, and the following ones do not run.");
    bool const changedAdvance = ImGui::Checkbox("##advance", &advance);
    double seconds = stage.value("max_seconds", 0.);
    SettingLabel("Time limit", "Stops the training after this time at the stage. 0: no limit.");
    bool const changedTime = NumberField("##seconds", seconds, "%.8g");
    SettingUnit("s");
    ImGui::EndDisabled();
    EndSettings();
    if (!changedTime && !changedAdvance && rule == stage.at("promotion")) return;
    Json draft = externalCurriculum_;
    auto& changed = draft.at("stages")[index];
    changed["promotion"] = std::move(rule);
    if (changedAdvance) changed["auto_advance"] = advance;
    if (changedTime) changed["max_seconds"] = seconds;
    SetCurriculumDraft(std::move(draft), index);
}

void ScenarioView::DrawRuleSource(Json& rule, std::vector<std::string> const& flags, std::vector<std::string> const& suites)
{
    std::vector<Choice> sources{{"updates", "Updates"}};
    if (!flags.empty()) sources.push_back({"episode", "Episodes"});
    if (!suites.empty()) sources.push_back({"evaluation", "Evaluation"});
    std::string source = rule.at("source");
    SettingLabel("Judged on", suites.empty() ? "For an evaluation, switch on During training for a suite under Evaluation > Suite settings."
                                             : "What passes the stage: its episodes, an evaluation, or a number of updates.");
    if (Choose("##source", source, sources)) StartRule(rule, source, flags, suites);
    if (source == "episode")
    {
        std::string metric = rule.value("metric", "");
        SettingLabel("Success flag", "The metric that says that an episode succeeded.");
        if (Choose("##flag", metric, Named(flags))) rule["metric"] = metric;
    }
    if (source != "evaluation" || !stageSuites_) return;
    std::string suite = rule.value("suite", "");
    std::vector<Choice> tested{{"", "Any training suite"}};
    for (Choice& choice : Named(suites)) tested.push_back(std::move(choice));
    SettingLabel("Suite", nullptr);
    if (Choose("##suite", suite, tested)) rule["suite"] = suite;
    std::vector<Choice> metrics{{"", SuitePasses}};
    for (Choice& choice : Named(stageSuites_->MetricNames())) metrics.push_back(std::move(choice));
    std::string metric = rule.value("metric", "");
    SettingLabel("Metric", MetricHelp(metric));
    // A threshold written for a whole suite can let a failed evaluation pass: "Suite passes" chosen again drops it.
    if (!Choose("##metric", metric, metrics, metric.empty() && rule.contains("threshold"))) return;
    rule["metric"] = metric;
    if (!metric.empty()) return;
    rule.erase("metric");
    rule.erase("threshold");
}

void ScenarioView::DrawStageParameters(std::size_t index)
{
    Json const before = externalCurriculum_.at("stages")[index].value("payload", Json::object());
    Json payload = before;
    if (!BeginSettings("parameters")) return;
    ImGui::BeginDisabled(!editingAllowed_);
    for (auto const& parameter : task_->scenario)
    {
        std::string const now = HowSet(*task_, parameter, payload);
        std::string how = now;
        SettingLabel(editor::FieldCaption(parameter.name).c_str(), nullptr);
        ImGui::PushID(parameter.name.c_str());
        if (Choose("##how", how, WaysToSet(parameter, now))) SetParameter(payload, parameter, now, how);
        ItemTooltip("What the stage sets: its numbers are edited above. The environment decides whether it takes a range.");
        ImGui::PopID();
    }
    ImGui::EndDisabled();
    EndSettings();
    if (payload == before) return;
    Json draft = externalCurriculum_;
    draft.at("stages")[index]["payload"] = std::move(payload);
    SetCurriculumDraft(std::move(draft), index);
}

void ScenarioView::DrawRehearsals(std::size_t index)
{
    Json settings = Json::object();
    for (auto key : {"block_updates", "rehearsal_clock", "rehearsal_every_blocks"})
        if (externalCurriculum_.contains(key)) settings[key] = externalCurriculum_.at(key);
    auto const saved = settings;
    if (!BeginSettings("rehearsals")) return;
    ImGui::BeginDisabled(!editingAllowed_);
    SettingLabel("Updates per block", "A block is a group of training updates. The same for all the stages.");
    Count("##updates", settings, "block_updates", 20);
    bool const updates = settings.value("block_updates", 20ULL) > 0;
    SettingState(SettingMark::None, updates ? nullptr : "at least 1");
    std::string clock = settings.value("rehearsal_clock", "stage");
    SettingLabel("Count the blocks from", "From the start of each stage, or of the whole training. The same for all the stages.");
    if (Choose("##clock", clock, {{"stage", "Stage start"}, {"run", "Training start"}})) settings["rehearsal_clock"] = clock;
    SettingLabel("Rehearse every", "Plays one of the earlier stages again, in turn. 0: never. The same for all the stages.");
    Count("##every", settings, "rehearsal_every_blocks", 0);
    SettingUnit("blocks");
    bool const period = settings.value("rehearsal_every_blocks", 0ULL) != 1;
    SettingState(SettingMark::None, period ? nullptr : "0, or at least 2");
    Json const before = externalCurriculum_.at("stages")[index].value("rehearsal_weights", Json(nullptr));
    Json weights = before;
    DrawRehearsalWeights(index, weights);
    ImGui::EndDisabled();
    EndSettings();
    if (!updates || !period || (settings == saved && weights == before)) return;
    Json draft = externalCurriculum_;
    draft.update(settings);
    if (weights.is_null()) draft.at("stages")[index].erase("rehearsal_weights");
    else draft.at("stages")[index]["rehearsal_weights"] = std::move(weights);
    SetCurriculumDraft(std::move(draft), index);
}

void ScenarioView::DrawRehearsalWeights(std::size_t index, Json& weights) const
{
    bool weighted = !weights.is_null();
    SettingLabel("Weights of this stage", "How the blocks are shared with the earlier stages, in place of the period above.\n"
                                          "0 skips an earlier stage; this one has at least 1.");
    if (ImGui::Checkbox("##weighted", &weighted))
    {
        if (weighted) weights = {{externalPlan_->stages[index].name, 1}};
        else weights = nullptr;
    }
    if (weights.is_null()) return;
    for (std::size_t stage = 0; stage <= index; ++stage)
    {
        std::string const& name = externalPlan_->stages[stage].name;
        ImGui::PushID(static_cast<int>(stage));
        SettingLabel(name.c_str(), nullptr);
        Count("##weight", weights, name, 0);
        ImGui::PopID();
    }
}

} // namespace ppokit::studio
