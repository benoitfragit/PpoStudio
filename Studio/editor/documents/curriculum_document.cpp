// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/editor/curriculum_document.cpp
 * @brief Editing the curriculum file ppokit-run executes (documented in the header).
 */
#include "ppokit/editor/curriculum_document.hpp"

#include "ppokit/editor/run_training_state.hpp"
#include "ppokit/runtime/publication.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <string_view>

namespace ppokit::editor {
namespace {

/** @brief A share of episodes as the page shows it, and the smallest and largest its field accepts, in percent. */
constexpr double PercentOfShare = 100.0;
constexpr double SmallestPercent = 1.0;
constexpr double LargestPercent = 100.0;
/** @brief Significant digits of a share typed in percent: 99.9 % is 0.999. */
constexpr int ShareDigits = 12;

/** @brief What a pointer names inside a stage of a common curriculum. */
enum class StageValue
{
    Payload,
    Threshold,
    Window,
    Updates,
};

/** @brief A value of a stage: the stage, and what the value is. */
struct Located final
{
    std::size_t stage = 0;
    StageValue value = StageValue::Payload;
};

/** @brief Reads "/stages/<number>/payload/..." and "/stages/<number>/promotion/<field>". */
std::optional<Located> Locate(std::string const& pointer)
{
    constexpr std::string_view prefix = "/stages/";
    if (pointer.compare(0, prefix.size(), prefix) != 0)
    {
        return std::nullopt;
    }
    std::size_t const end = pointer.find('/', prefix.size());
    bool const numbered = end != std::string::npos && end != prefix.size()
        && std::all_of(pointer.begin() + static_cast<std::ptrdiff_t>(prefix.size()),
            pointer.begin() + static_cast<std::ptrdiff_t>(end), [](char digit) { return digit >= '0' && digit <= '9'; });
    if (!numbered || end - prefix.size() > 6)
    {
        return std::nullopt;
    }
    Located located;
    located.stage = static_cast<std::size_t>(std::stoul(pointer.substr(prefix.size(), end - prefix.size())));
    std::string const rest = pointer.substr(end);
    constexpr std::string_view payload = "/payload/";
    if (rest.compare(0, payload.size(), payload) == 0 && rest.size() > payload.size())
    {
        located.value = StageValue::Payload;
        return located;
    }
    if (rest == "/promotion/threshold")
    {
        located.value = StageValue::Threshold;
    }
    else if (rest == "/promotion/window")
    {
        located.value = StageValue::Window;
    }
    else if (rest == "/promotion/updates")
    {
        located.value = StageValue::Updates;
    }
    else
    {
        return std::nullopt;
    }
    return located;
}

/** @brief The "promotion" of a stage of the document, or nullptr. */
SettingsJson const* PromotionOf(SettingsJson const& document, std::size_t stage)
{
    auto const stages = document.find("stages");
    if (stages == document.end() || !stages->is_array() || stage >= stages->size() || !(*stages)[stage].is_object())
    {
        return nullptr;
    }
    auto const promotion = (*stages)[stage].find("promotion");
    return promotion != (*stages)[stage].end() && promotion->is_object() ? &*promotion : nullptr;
}

/** @brief What promotes the stage: "episode", "evaluation" or "updates". */
std::string SourceOf(SettingsJson const& promotion)
{
    auto const source = promotion.find("source");
    return source != promotion.end() && source->is_string() ? source->get<std::string>() : std::string();
}

/** @brief True for a whole number of at least 1. */
bool IsCount(SettingsJson const& value)
{
    return value.is_number_unsigned() ? value.get<std::uint64_t>() >= 1
                                      : value.is_number_integer() && value.get<std::int64_t>() >= 1;
}

/** @brief A number as a sentence gives it: 2 rather than 2.0. */
std::string Number(double value)
{
    return CompactValue(SettingsJson(value));
}

/** @brief Why one number is not a value of a numeric parameter; empty when it is. */
std::string NumberProblem(schema::ScenarioParameter const& parameter, SettingsJson const& value)
{
    if (!value.is_number() || !std::isfinite(value.get<double>()))
    {
        return "the task takes a number";
    }
    double const number = value.get<double>();
    if (parameter.type == schema::ParameterType::Int && std::floor(number) != number)
    {
        return "the task takes a whole number";
    }
    if (number < parameter.minimum || number > parameter.maximum)
    {
        return "the task allows " + Number(parameter.minimum) + " to " + Number(parameter.maximum);
    }
    return {};
}

/** @brief True for two numbers: what a stage gives for a parameter it draws from a range. */
bool IsPair(SettingsJson const& value)
{
    return value.is_array() && value.size() == 2 && value[0].is_number() && value[1].is_number();
}

/** @brief The parameter of the task a stage sets under `name`, or nullptr when the task declares none. */
schema::ScenarioParameter const* ParameterOf(schema::TaskSchema const& task, std::string const& name)
{
    auto const found = std::find_if(task.scenario.begin(), task.scenario.end(),
        [&name](schema::ScenarioParameter const& candidate) { return candidate.name == name; });
    return found == task.scenario.end() ? nullptr : &*found;
}

bool IsNumeric(schema::ScenarioParameter const& parameter)
{
    return parameter.type == schema::ParameterType::Float || parameter.type == schema::ParameterType::Int;
}

/** @brief Why a value a stage sets is not one the task allows for `parameter`; empty when it is. */
std::string ValueProblem(schema::ScenarioParameter const& parameter, SettingsJson const& value)
{
    switch (parameter.type)
    {
    case schema::ParameterType::Bool:
        return value.is_boolean() ? std::string() : "the task takes yes or no";
    case schema::ParameterType::Enum:
        return value.is_string() && parameter.EnumIndex(value.get_ref<std::string const&>())
            ? std::string() : "choose a name declared by the task";
    case schema::ParameterType::Float:
    case schema::ParameterType::Int:
        break;
    }
    if (!value.is_array())
    {
        return NumberProblem(parameter, value);
    }
    for (SettingsJson const& item : value)
    {
        if (std::string const problem = NumberProblem(parameter, item); !problem.empty())
        {
            return problem;
        }
    }
    // The page shows a pair as a range, "from 2 to 3": what it changed must read as one.
    if (IsPair(value) && value[0].get<double>() > value[1].get<double>())
    {
        return "the first number cannot be above the second";
    }
    return {};
}

/** @brief A value a stage sets, as a sentence gives it: "from 2 to 3" for a range, "to 4" otherwise. */
std::string SetWords(schema::ScenarioParameter const& parameter, SettingsJson const& value)
{
    if (IsNumeric(parameter) && IsPair(value))
    {
        return "from " + CompactValue(value[0]) + " to " + CompactValue(value[1]);
    }
    return "to " + CompactValue(value);
}

/** @brief What the document a candidate was edited from holds for `key` in the payload of `stage`; nullptr when it has none. */
SettingsJson const* SavedStageValue(SettingsJson const* saved, std::size_t stage, std::string const& key)
{
    if (saved == nullptr || !saved->is_object())
    {
        return nullptr;
    }
    auto const stages = saved->find("stages");
    if (stages == saved->end() || !stages->is_array() || stage >= stages->size() || !(*stages)[stage].is_object())
    {
        return nullptr;
    }
    auto const payload = (*stages)[stage].find("payload");
    if (payload == (*stages)[stage].end() || !payload->is_object())
    {
        return nullptr;
    }
    auto const value = payload->find(key);
    return value == payload->end() ? nullptr : &*value;
}

/** @brief "stage 2 (trio)". */
std::string StageWords(std::size_t index, std::string const& name)
{
    return "stage " + std::to_string(index + 1) + (name.empty() ? std::string() : " (" + name + ")");
}

/** @brief Why the episodes of a stage cannot be counted with its metric; empty when they can. */
std::string MetricProblem(runtime::OrchestrationStage const& stage, schema::TaskSchema const& task)
{
    // As ppokit-run reads it: "success.rate" counts the flag "success".
    std::string metric = stage.promotion.metric;
    constexpr std::string_view rate = ".rate";
    if (metric.size() > rate.size() && metric.compare(metric.size() - rate.size(), rate.size(), rate) == 0)
    {
        metric.resize(metric.size() - rate.size());
    }
    auto const found = std::find_if(task.metrics.begin(), task.metrics.end(),
        [&metric](schema::EpisodeMetric const& candidate) { return candidate.name == metric; });
    if (found == task.metrics.end())
    {
        return "Stage '" + stage.name + "' counts the episodes where '" + metric
            + "' holds, which the task does not measure (task.json \"metrics\").";
    }
    if (found->kind != schema::MetricKind::Flag)
    {
        return "Stage '" + stage.name + "' counts the episodes where '" + metric
            + "' holds, but the task measures it as a number: a yes or no is needed.";
    }
    return {};
}

/** @brief The reason ppokit-run gives, without the name of its module. */
std::string Reason(std::string text)
{
    constexpr std::string_view module = "PPOKit curriculum: ";
    if (text.compare(0, module.size(), module) == 0)
    {
        text.erase(0, module.size());
    }
    return text;
}

} // namespace

bool IsCommonCurriculum(SettingsJson const& document) noexcept
{
    auto const schema = document.is_object() ? document.find("schema") : document.end();
    return document.is_object() && schema != document.end() && schema->is_string()
        && schema->get_ref<std::string const&>() == "ppokit.curriculum/1";
}

bool CurriculumValueEditable(SettingsJson const& document, std::string const& pointer) noexcept
{
    try
    {
        std::optional<Located> const located = IsCommonCurriculum(document) ? Locate(pointer) : std::nullopt;
        if (!located)
        {
            return false;
        }
        SettingsJson::json_pointer const path(pointer);
        if (located->value == StageValue::Payload)
        {
            return document.contains(path) && (document.at(path).is_number() || document.at(path).is_boolean());
        }
        SettingsJson const* const promotion = PromotionOf(document, located->stage);
        if (promotion == nullptr || (document.contains(path) && !document.at(path).is_number()))
        {
            return false;
        }
        std::string const source = SourceOf(*promotion);
        switch (located->value)
        {
        case StageValue::Threshold:
            // An evaluation without a metric passes or fails: it compares nothing with a threshold.
            return source == "episode" || (source == "evaluation" && promotion->contains("metric")
                && promotion->at("metric").is_string() && !promotion->at("metric").get_ref<std::string const&>().empty());
        case StageValue::Window:
            return source == "episode";
        case StageValue::Updates:
            return source == "updates";
        case StageValue::Payload:
            break;
        }
        return false;
    }
    catch (std::exception const&)
    {
        return false;
    }
}

bool TakesDecimals(schema::TaskSchema const& task, std::string const& pointer)
{
    std::optional<Located> const located = Locate(pointer);
    if (!located || located->value != StageValue::Payload)
    {
        return false;
    }
    SettingsJson::json_pointer const payload = SettingsJson::json_pointer("/stages") / located->stage / "payload";
    return std::any_of(task.scenario.begin(), task.scenario.end(), [&](schema::ScenarioParameter const& parameter) {
        std::string const value = (payload / parameter.name).to_string();
        return parameter.type == schema::ParameterType::Float
            && (pointer == value || pointer.compare(0, value.size() + 1, value + "/") == 0);
    });
}

std::string CurriculumEditProblem(SettingsJson const& document, std::string const& pointer, SettingsJson const& value,
    schema::TaskSchema const* task)
{
    std::optional<Located> const located = Locate(pointer);
    if (!located || !CurriculumValueEditable(document, pointer))
    {
        return "This value is changed in the file.";
    }
    if (value.is_number_float() && !std::isfinite(value.get<double>()))
    {
        return "A number is expected.";
    }
    switch (located->value)
    {
    case StageValue::Payload:
    {
        SettingsJson const& old = document.at(SettingsJson::json_pointer(pointer));
        if (old.is_boolean())
        {
            return value.is_boolean() ? std::string() : "On or off is expected.";
        }
        if (!value.is_number())
        {
            return "A number is expected.";
        }
        bool const decimals = old.is_number_float() || (task != nullptr && TakesDecimals(*task, pointer));
        return decimals || value.is_number_integer() ? std::string() : "A whole number is expected.";
    }
    case StageValue::Threshold:
        if (!value.is_number())
        {
            return "A number is expected.";
        }
        if (SourceOf(*PromotionOf(document, located->stage)) == "episode")
        {
            // Never 0: a stage that asks for no success is passed at its first window.
            return value.get<double>() >= SmallestPercent / PercentOfShare && value.get<double>() <= LargestPercent / PercentOfShare
                ? std::string() : "The share of episodes that must succeed is between 1 and 100 %.";
        }
        return value.get<double>() >= 0.0 ? std::string() : "The value to reach cannot be negative.";
    case StageValue::Window:
        return IsCount(value) ? std::string() : "At least 1 episode is counted.";
    case StageValue::Updates:
        return IsCount(value) ? std::string() : "At least 1 update is needed.";
    }
    return {};
}

SettingsJson CurriculumRuleValue(SettingsJson const& document, std::string const& pointer, double typed)
{
    std::optional<Located> const located = Locate(pointer);
    if (!located || located->value == StageValue::Payload || !std::isfinite(typed))
    {
        return typed;
    }
    if (located->value != StageValue::Threshold)
    {
        // A window of episodes, a budget of updates: whole, and at least 1.
        return static_cast<std::uint64_t>(std::max(std::floor(typed), 1.0));
    }
    SettingsJson const* const promotion = PromotionOf(document, located->stage);
    if (promotion == nullptr || SourceOf(*promotion) != "episode")
    {
        // The value an evaluation must reach: as typed, never negative.
        return std::max(typed, 0.0);
    }
    // Typed in percent, saved as a share: the division is rounded so that 99.9 reads 0.999.
    char text[40];
    std::snprintf(text, sizeof(text), "%.*g", ShareDigits, std::clamp(typed, SmallestPercent, LargestPercent) / PercentOfShare);
    return std::strtod(text, nullptr);
}

StageValueShape ShapeOfStageValue(schema::TaskSchema const& task, std::string const& name, SettingsJson const& value)
{
    schema::ScenarioParameter const* const parameter = ParameterOf(task, name);
    if (parameter == nullptr || !IsNumeric(*parameter))
    {
        return {};
    }
    return {IsPair(value), "The task allows " + Number(parameter->minimum) + " to " + Number(parameter->maximum) + "."};
}

std::string CurriculumFileProblem(std::filesystem::path const& file, schema::TaskSchema const& task, SettingsJson const* saved)
{
    runtime::OrchestrationPlan plan;
    try
    {
        plan = runtime::LoadOrchestrationPlan(file);
        // The engine checks the plan when ppokit-run builds it.
        runtime::CurriculumEngine const engine(plan);
    }
    catch (std::exception const& error)
    {
        return "ppokit-run would refuse this curriculum: " + Reason(error.what()) + ".";
    }
    return CurriculumPlanProblem(plan, task, saved);
}

std::string CurriculumPlanProblem(runtime::OrchestrationPlan const& plan, schema::TaskSchema const& task,
    SettingsJson const* saved)
{
    for (std::size_t index = 0; index < plan.stages.size(); ++index)
    {
        runtime::OrchestrationStage const& stage = plan.stages[index];
        if (stage.promotion.source == runtime::PromotionSource::Episode)
        {
            if (std::string const problem = MetricProblem(stage, task); !problem.empty())
            {
                return problem;
            }
        }
        SettingsJson const payload = SettingsJson::parse(stage.payload, nullptr, false);
        if (!payload.is_object())
        {
            continue;
        }
        for (auto const& member : payload.items())
        {
            schema::ScenarioParameter const* const parameter = ParameterOf(task, member.key());
            if (parameter == nullptr)
            {
                // Not declared by the task: only the environment knows what it makes of it.
                continue;
            }
            SettingsJson const* const former = SavedStageValue(saved, index, member.key());
            if (former != nullptr && *former == member.value())
            {
                // As the file had it: PPOKit never reads it, the environment says what it makes of it.
                continue;
            }
            if (std::string const problem = ValueProblem(*parameter, member.value()); !problem.empty())
            {
                return "Stage '" + stage.name + "' sets " + FieldCaption(member.key()) + " "
                    + SetWords(*parameter, member.value()) + ": " + problem + ".";
            }
        }
    }
    return {};
}

CurriculumResume ResumeOfCurriculumState(runtime::OrchestrationPlan const& plan, std::string const& curriculumState)
{
    runtime::CurriculumEngine engine(plan);
    CurriculumResume resume;
    resume.count = engine.Stages();
    try
    {
        engine.RestoreJson(curriculumState);
        resume.kind = engine.Completed() ? CurriculumResume::Kind::Completed : CurriculumResume::Kind::Continues;
        resume.stage = engine.StageName();
        resume.index = engine.Stage();
        return resume;
    }
    catch (std::invalid_argument const&)
    {
        // What ppokit-run refuses on resume: the progress of another plan.
    }
    resume.kind = CurriculumResume::Kind::Changed;
    SettingsJson const progress = SettingsJson::parse(curriculumState, nullptr, false);
    std::string const reached = progress.is_object() && progress.contains("stage") && progress.at("stage").is_string()
        ? progress.at("stage").get<std::string>() : std::string();
    bool const passed = progress.is_object() && progress.contains("completed") && progress.at("completed").is_boolean()
        && progress.at("completed").get<bool>();
    if (std::optional<std::size_t> const index = engine.StageIndex(reached))
    {
        // The stage reached, by its name; passed and no longer the last, the one a change appended after it.
        resume.appended = passed && *index + 1 < engine.Stages();
        resume.index = resume.appended ? *index + 1 : *index;
    }
    resume.stage = plan.stages[resume.index].name;
    return resume;
}

CurriculumResume ResumeOfCurriculum(runtime::OrchestrationPlan const& plan, std::string const& publishedState)
{
    try
    {
        RunTrainingState const state = DecodeRunTrainingState(publishedState);
        if (!state.curriculum)
        {
            return {};
        }
        // Kept while the curriculum was switched off, or saved while it ran: the same progress.
        CurriculumResume resume = ResumeOfCurriculumState(plan, *state.curriculum);
        resume.pausedSince = state.curriculumPausedSince;
        return resume;
    }
    catch (std::exception const&)
    {
        // A state this reader does not know: ppokit-run says what it makes of it.
        return {};
    }
}

CurriculumResume ResumeOfCurriculum(schema::Project const& project)
{
    if (!project.RunsCommonCurriculum())
    {
        return {};
    }
    try
    {
        std::optional<runtime::PublishedGeneration> const generation = runtime::ReadPublicationManifest(project);
        if (!generation)
        {
            return {};
        }
        return ResumeOfCurriculum(runtime::LoadOrchestrationPlan(project.root / project.externalCurriculum), generation->state);
    }
    catch (std::exception const&)
    {
        // A generation being published, or a curriculum file that does not read.
        return {};
    }
}

bool TrainChoosesCurriculum(std::vector<std::string> const& arguments)
{
    for (char const* const option : {"--fresh", "--no-curriculum", "--curriculum", "--restart-curriculum", "--curriculum-last-stage",
             "--curriculum-threshold", "--curriculum-hostile-zones", "--curriculum-no-hostile-zones", "--curriculum-objective-layout"})
    {
        if (std::find(arguments.begin(), arguments.end(), option) != arguments.end())
        {
            return true;
        }
    }
    return false;
}

std::string CurriculumRestartText(CurriculumResume const& next)
{
    return (next.appended ? "Train goes on at " : "Train restarts at ") + StageWords(next.index, next.stage) + ".";
}

std::string CurriculumRestartedText(CurriculumResume const& started)
{
    std::string const stage = StageWords(started.index, started.stage);
    return started.appended ? "The curriculum has a new stage: training goes on at " + stage + " with the trained agent."
                            : "The curriculum changed: " + stage + " starts again with the trained agent.";
}

std::string CurriculumSwitchedOnText(CurriculumResume const& next)
{
    switch (next.kind)
    {
    case CurriculumResume::Kind::Completed:
        return "Curriculum switched on: its stages are all passed. Change a stage to train further.";
    case CurriculumResume::Kind::Changed:
        return "Curriculum switched on. " + CurriculumRestartText(next);
    case CurriculumResume::Kind::Continues:
        return "Curriculum switched on: Train continues at " + StageWords(next.index, next.stage) + ".";
    case CurriculumResume::Kind::None:
        break;
    }
    return "Curriculum switched on: Train follows its stages.";
}

std::string CurriculumSavedText(CurriculumResume const& next, std::vector<std::size_t> const& changedStages)
{
    if (next.kind != CurriculumResume::Kind::Changed)
    {
        return "Curriculum saved.";
    }
    std::string text = "Saved. " + CurriculumRestartText(next);
    // A stage before the one that restarts is passed: only a training from scratch plays it again.
    auto const passed = std::find_if(changedStages.begin(), changedStages.end(),
        [&next](std::size_t stage) { return stage < next.index; });
    if (passed != changedStages.end())
    {
        text += " To train stage " + std::to_string(*passed + 1) + " again: Launch settings > Start > From scratch.";
    }
    return text;
}

std::string CurriculumStageLine(std::optional<CurriculumProgress> const& published, std::string const& trainedStage,
    std::uint64_t trainedUpdate, std::vector<std::string> const& stages)
{
    auto const found = trainedStage.empty() ? stages.end() : std::find(stages.begin(), stages.end(), trainedStage);
    bool const named = found != stages.end();
    std::size_t const trained = static_cast<std::size_t>(found - stages.begin());
    if (!published)
    {
        return named ? StagePosition(trained, stages.size(), trainedStage) : std::string();
    }
    // Updates trained since the status: a stage beyond its own was reached meanwhile, and a
    // completed curriculum that trains again was started again. An earlier stage is a rehearsal.
    bool const newer = named && trainedUpdate > published->update;
    if (newer && (published->completed || trained > published->index))
    {
        return StagePosition(trained, stages.size(), trainedStage);
    }
    return published->summary;
}

} // namespace ppokit::editor
