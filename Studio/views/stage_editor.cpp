// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/stage_editor.cpp
 * @brief Implementation of the controls that build a curriculum (studio/stage_editor.hpp).
 */
#include "stage_editor.hpp"

#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/eval/evaluation.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace ppokit::studio {
namespace {

using editor::SettingsJson;

constexpr float NameWidthInEms = 14.F;
constexpr float ChoiceWidthInEms = 13.F;
constexpr float NumberWidthInEms = 4.5F;
constexpr std::size_t FirstEveryBlocks = 4;
constexpr std::uint32_t FirstOwnBlocks = 3;

schema::ScenarioParameter const* ParameterOf(schema::TaskSchema const& task, std::string const& name)
{
    auto const found = std::find_if(task.scenario.begin(), task.scenario.end(),
        [&name](schema::ScenarioParameter const& parameter) { return parameter.name == name; });
    return found == task.scenario.end() ? nullptr : &*found;
}

bool IsNumeric(schema::ScenarioParameter const& parameter)
{
    return parameter.type == schema::ParameterType::Float || parameter.type == schema::ParameterType::Int;
}

SettingsJson const& StageOf(StageContext const& context)
{
    return context.document.at("stages").at(context.stage);
}

/** @brief The text of a key, or nothing. */
std::string TextIn(SettingsJson const& object, char const* key)
{
    auto const found = object.find(key);
    return found != object.end() && found->is_string() ? found->get<std::string>() : std::string();
}

/** @brief A list of names; the one chosen when it is another than `current`. */
std::optional<std::string> Choose(char const* id, std::vector<std::string> const& names, std::string const& current, char const* none = nullptr)
{
    std::optional<std::string> chosen;
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * ChoiceWidthInEms);
    if (!ImGui::BeginCombo(id, current.empty() && none != nullptr ? none : current.c_str())) return chosen;
    if (none != nullptr && ImGui::Selectable(none, current.empty()) && !current.empty()) chosen = std::string();
    for (std::string const& name : names)
        if (ImGui::Selectable(name.c_str(), name == current) && name != current) chosen = name;
    ImGui::EndCombo();
    return chosen;
}

/** @brief A whole number inside a sentence. */
template <typename Count> bool CountField(char const* id, Count& value)
{
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * NumberWidthInEms);
    return ImGui::InputScalar(id, sizeof(Count) == 4 ? ImGuiDataType_U32 : ImGuiDataType_U64, &value);
}

void Words(char const* text)
{
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(text);
    ImGui::SameLine();
}

} // namespace

void StageEditor::Ask(StageContext const& context, std::size_t shown, std::function<SettingsJson()> const& change)
{
    try
    {
        asked_ = StageEdit{change(), shown, {}};
    }
    catch (std::exception const& error)
    {
        asked_ = StageEdit{context.document, context.stage, error.what()};
    }
}

std::optional<StageEdit> StageEditor::TakeEdit()
{
    return std::exchange(asked_, std::nullopt);
}

void StageEditor::Note(char const* control)
{
    ImVec2 const from = ImGui::GetItemRectMin();
    ImVec2 const to = ImGui::GetItemRectMax();
    centers_[control] = ImVec2(0.5F * (from.x + to.x), 0.5F * (from.y + to.y));
}

ImVec2 StageEditor::Center(std::string const& control) const
{
    auto const found = centers_.find(control);
    return found == centers_.end() ? ImVec2() : found->second;
}

void StageEditor::DrawAdd(StageContext const& context)
{
    centers_.clear();
    ContinueLine(ImGui::CalcTextSize("+ Stage").x + ImGui::GetStyle().FramePadding.x * 2.F);
    if (ImGui::Button("+ Stage"))
        Ask(context, context.stage + 1, [&] { return editor::AddStage(context.document, context.stage, context.task); });
    Note("add");
    ItemTooltip("Adds a stage after the one shown.");
}

void StageEditor::DrawIdentity(StageContext const& context)
{
    std::size_t const count = context.document.at("stages").size();
    std::size_t const stage = context.stage;
    std::string const name = TextIn(StageOf(context), "name");
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * NameWidthInEms);
    if (named_ != name)
    {
        named_ = name;
        name_[name.copy(name_.data(), name_.size() - 1)] = '\0';
    }
    ImGui::InputText("##name", name_.data(), name_.size());
    Note("name");
    if (ImGui::IsItemDeactivatedAfterEdit())
    {
        Ask(context, stage, [&] { return editor::RenameStage(context.document, stage, name_.data()); });
        named_.clear(); // A name that is refused is replaced by the one of the file.
    }
    ItemTooltip("Name of the stage.");
    ImGui::SameLine();
    ImGui::BeginDisabled(stage == 0);
    if (ImGui::Button("Earlier")) Ask(context, stage - 1, [&] { return editor::MoveStage(context.document, stage, stage - 1); });
    ImGui::EndDisabled();
    Note("earlier");
    ImGui::SameLine();
    ImGui::BeginDisabled(stage + 1 >= count);
    if (ImGui::Button("Later")) Ask(context, stage + 1, [&] { return editor::MoveStage(context.document, stage, stage + 1); });
    ImGui::EndDisabled();
    Note("later");
    ImGui::SameLine();
    if (ImGui::Button("Copy")) Ask(context, stage + 1, [&] { return editor::CopyStage(context.document, stage); });
    Note("copy");
    ImGui::SameLine();
    ImGui::BeginDisabled(count == 1);
    if (ImGui::Button("Remove")) Ask(context, stage + 1 == count ? stage - 1 : stage, [&] { return editor::RemoveStage(context.document, stage); });
    ImGui::EndDisabled();
    Note("remove");
}

void StageEditor::DrawRule(StageContext const& context)
{
    SettingsJson const& entry = StageOf(context);
    auto const found = entry.find("promotion");
    if (found == entry.end() || !found->is_object()) return;
    std::string const source = TextIn(*found, "source");
    std::string const metric = TextIn(*found, "metric");
    std::string const suite = TextIn(*found, "suite");
    std::vector<std::string> const flags = editor::StageMetrics(context.task);
    ImGui::PushID("passed-on");
    Words("Passed on");
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * ChoiceWidthInEms);
    if (ImGui::BeginCombo("##source", source == "episode" ? "its episodes" : source == "evaluation" ? "an evaluation" : "a number of updates"))
    {
        ImGui::BeginDisabled(flags.empty());
        if (ImGui::Selectable("its episodes", source == "episode") && source != "episode")
            Ask(context, context.stage, [&] { return editor::PassOnEpisodes(context.document, context.stage, flags.front()); });
        ImGui::EndDisabled();
        if (flags.empty()) ItemTooltip("task.json \"metrics\" has no flag to count.", ImGuiHoveredFlags_AllowWhenDisabled);
        ImGui::BeginDisabled(context.suites.empty());
        if (ImGui::Selectable("an evaluation", source == "evaluation") && source != "evaluation")
            Ask(context, context.stage, [&] { return editor::PassOnEvaluation(context.document, context.stage, context.suites.front(), {}); });
        ImGui::EndDisabled();
        if (context.suites.empty()) ItemTooltip("No evaluation suite runs during the training.", ImGuiHoveredFlags_AllowWhenDisabled);
        if (ImGui::Selectable("a number of updates", source == "updates") && source != "updates")
            Ask(context, context.stage, [&] { return editor::PassOnUpdates(context.document, context.stage); });
        ImGui::EndCombo();
    }
    Note("source");
    if (source == "episode")
    {
        ImGui::SameLine();
        Words("where");
        if (auto const chosen = Choose("##metric", flags, metric))
            Ask(context, context.stage, [&] { return editor::PassOnEpisodes(context.document, context.stage, *chosen); });
        Note("metric");
    }
    else if (source == "evaluation")
    {
        ImGui::SameLine();
        if (auto const chosen = Choose("##suite", context.suites, suite, "any suite"))
            Ask(context, context.stage, [&] { return editor::PassOnEvaluation(context.document, context.stage, *chosen, metric); });
        Note("suite");
        ImGui::SameLine();
        if (auto const chosen = Choose("##metric", eval::MetricNames(context.task.metrics), metric, "that passes"))
            Ask(context, context.stage, [&] { return editor::PassOnEvaluation(context.document, context.stage, suite, *chosen); });
        Note("metric");
    }
    ImGui::PopID();
    auto const advance = entry.find("auto_advance");
    bool advances = advance == entry.end() || !advance->is_boolean() || advance->get<bool>();
    if (ImGui::Checkbox("Advances by itself", &advances))
        Ask(context, context.stage, [&] { return editor::SetAutoAdvance(context.document, context.stage, advances); });
    Note("advance");
}

bool StageEditor::DrawChoice(StageContext const& context, std::string const& key)
{
    schema::ScenarioParameter const* const parameter = ParameterOf(context.task, key);
    SettingsJson const& value = StageOf(context).at("payload").at(key);
    if (parameter == nullptr || parameter->type != schema::ParameterType::Enum || !value.is_string()) return false;
    if (auto const chosen = Choose("##choice", parameter->values, value.get<std::string>()))
        Ask(context, context.stage, [&] { return editor::SetStageValue(context.document, context.stage, key, *chosen); });
    Note(("value " + key).c_str());
    return true;
}

void StageEditor::DrawValueActions(StageContext const& context, std::string const& key)
{
    schema::ScenarioParameter const* const parameter = ParameterOf(context.task, key);
    SettingsJson const& value = StageOf(context).at("payload").at(key);
    bool const pair = value.is_array() && value.size() == 2 && value[0].is_number() && value[1].is_number();
    if (parameter != nullptr && IsNumeric(*parameter) && (pair || value.is_number()))
    {
        ImGui::SameLine();
        ImGui::AlignTextToFramePadding();
        if (ImGui::TextLink(pair ? "one value" : "a range"))
            Ask(context, context.stage, [&] {
                return editor::SetStageValue(context.document, context.stage, key, pair ? value[0] : SettingsJson::array({value, value}));
            });
        Note(("range " + key).c_str());
    }
    ImGui::SameLine();
    if (ImGui::SmallButton("x")) Ask(context, context.stage, [&] { return editor::SetStageValue(context.document, context.stage, key, nullptr); });
    Note(("remove " + key).c_str());
    ItemTooltip("The stage no longer sets it: the environment keeps its own value.");
}

void StageEditor::DrawAddValue(StageContext const& context)
{
    SettingsJson const& entry = StageOf(context);
    auto const payload = entry.find("payload");
    std::vector<schema::ScenarioParameter const*> free;
    for (schema::ScenarioParameter const& parameter : context.task.scenario)
        if (payload == entry.end() || !payload->contains(parameter.name)) free.push_back(&parameter);
    if (free.empty()) return;
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * ChoiceWidthInEms);
    if (ImGui::BeginCombo("##add-value", "+ Value"))
    {
        for (schema::ScenarioParameter const* const parameter : free)
            if (ImGui::Selectable(editor::FieldCaption(parameter->name).c_str()))
                Ask(context, context.stage, [&] {
                    return editor::SetStageValue(context.document, context.stage, parameter->name, editor::FirstStageValue(*parameter));
                });
        ImGui::EndCombo();
    }
    Note("add value");
}

void StageEditor::DrawShares(StageContext const& context)
{
    if (context.stage == 0) return;
    std::vector<std::uint32_t> blocks = editor::SharesOf(context.document, context.stage);
    bool own = !blocks.empty();
    ImGui::PushID("shares");
    if (ImGui::Checkbox("Replays former stages in its own way", &own))
    {
        blocks.assign(own ? context.stage + 1 : 0, 1);
        if (own) blocks.back() = FirstOwnBlocks;
        Ask(context, context.stage, [&] { return editor::SetShares(context.document, context.stage, blocks); });
    }
    Note("shares");
    if (own && !blocks.empty())
    {
        bool changed = false;
        SettingsJson const& stages = context.document.at("stages");
        float const field = ImGui::GetFontSize() * NumberWidthInEms;
        for (std::size_t index = 0; index < blocks.size(); ++index)
        {
            std::string const name = TextIn(stages.at(index), "name");
            ImGui::PushID(static_cast<int>(index));
            if (index > 0) ContinueLine(ImGui::CalcTextSize(name.c_str()).x + ImGui::GetStyle().ItemSpacing.x + field);
            Words(name.c_str());
            changed = CountField("##blocks", blocks[index]) || changed;
            Note(("share " + name).c_str());
            ImGui::PopID();
        }
        ImGui::SameLine();
        ImGui::TextColored(FaintText, "blocks");
        blocks.back() = std::max<std::uint32_t>(blocks.back(), 1);
        if (changed) Ask(context, context.stage, [&] { return editor::SetShares(context.document, context.stage, blocks); });
    }
    ImGui::PopID();
}

void StageEditor::DrawRehearsal(StageContext const& context)
{
    editor::Rehearsal rehearsal = editor::RehearsalOf(context.document);
    bool replays = rehearsal.everyBlocks != 0;
    bool changed = false;
    ImGui::PushID("rehearsal");
    if (ImGui::Checkbox("Replay former stages", &replays))
    {
        rehearsal.everyBlocks = replays ? FirstEveryBlocks : 0;
        changed = true;
    }
    Note("replay");
    SettingsJson const& stages = context.document.at("stages");
    bool const shares = std::any_of(stages.begin(), stages.end(), [](SettingsJson const& stage) { return stage.contains("rehearsal_weights"); });
    if (replays && !changed)
    {
        ImGui::SameLine();
        Words("one block out of");
        if (CountField("##every", rehearsal.everyBlocks))
        {
            rehearsal.everyBlocks = std::max<std::size_t>(rehearsal.everyBlocks, 2);
            changed = true;
        }
        Note("every");
    }
    if ((replays || shares) && !changed)
    {
        Words("A block is");
        if (CountField("##block", rehearsal.blockUpdates))
        {
            rehearsal.blockUpdates = std::max<std::uint64_t>(rehearsal.blockUpdates, 1);
            changed = true;
        }
        ImGui::SameLine();
        Words("updates, counted from the start of");
        std::string const clock = rehearsal.fromRun ? "the run" : "the stage";
        if (auto const chosen = Choose("##clock", {"the stage", "the run"}, clock))
        {
            rehearsal.fromRun = *chosen == "the run";
            changed = true;
        }
    }
    ImGui::PopID();
    if (changed) Ask(context, context.stage, [&] { return editor::SetRehearsal(context.document, rehearsal); });
}

} // namespace ppokit::studio
