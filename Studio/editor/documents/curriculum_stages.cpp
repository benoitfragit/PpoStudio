// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/editor/curriculum_stages.cpp
 * @brief Implementation of ppokit/editor/curriculum_stages.hpp.
 */
#include "ppokit/editor/curriculum_stages.hpp"

#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/editor/file_texts.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace ppokit::editor {
namespace {

constexpr char Weights[] = "rehearsal_weights";
constexpr double FirstThreshold = 0.8;
constexpr std::size_t FirstWindow = 100;
constexpr std::size_t FirstUpdates = 100;

/** @brief The number of a key, or `fallback` when the file leaves it out. */
template <typename Value> Value CountIn(SettingsJson const& object, char const* key, Value fallback)
{
    auto const found = object.find(key);
    return found != object.end() && found->is_number() ? found->get<Value>() : fallback;
}

SettingsJson& StagesOf(SettingsJson& document)
{
    return document.at("stages");
}

SettingsJson& StageOf(SettingsJson& document, std::size_t stage)
{
    if (stage >= StagesOf(document).size()) throw std::invalid_argument("There is no stage " + std::to_string(stage + 1) + ".");
    return StagesOf(document)[stage];
}

std::string NameOf(SettingsJson const& stage)
{
    return stage.at("name").get<std::string>();
}

bool IsTaken(SettingsJson& document, std::string const& name)
{
    SettingsJson const& stages = StagesOf(document);
    return std::any_of(stages.begin(), stages.end(), [&name](SettingsJson const& stage) { return NameOf(stage) == name; });
}

/** @brief "easy_2", "easy_3"... the first one free. */
std::string FreeName(SettingsJson& document, std::string base)
{
    std::size_t const mark = base.find_last_not_of("0123456789");
    if (mark != std::string::npos && mark + 1 < base.size() && mark > 0 && base[mark] == '_') base.resize(mark);
    std::size_t number = 1;
    while (IsTaken(document, base + "_" + std::to_string(number)) || (number == 1 && IsTaken(document, base))) ++number;
    return base + "_" + std::to_string(number);
}

/** @brief Drops the shares of stages that are gone or that now come later. */
void KeepFormerShares(SettingsJson& document)
{
    std::vector<std::string> former;
    for (SettingsJson& stage : StagesOf(document))
    {
        former.push_back(NameOf(stage));
        auto const weights = stage.find(Weights);
        if (weights == stage.end() || !weights->is_object()) continue;
        SettingsJson kept = SettingsJson::object();
        for (auto const& share : weights->items())
            if (std::find(former.begin(), former.end(), share.key()) != former.end()) kept[share.key()] = share.value();
        if (kept.size() == weights->size()) continue;
        // Left alone, the stage goes back to the rule of every stage.
        if (kept.size() <= 1) stage.erase(Weights);
        else *weights = std::move(kept);
    }
}

/** @brief A share keeps its place when its stage changes its name. */
void RenameShare(SettingsJson& stage, std::string const& from, std::string const& to)
{
    auto const weights = stage.find(Weights);
    if (weights == stage.end() || !weights->is_object()) return;
    SettingsJson renamed = SettingsJson::object();
    for (auto const& share : weights->items()) renamed[share.key() == from ? to : share.key()] = share.value();
    *weights = std::move(renamed);
}

SettingsJson NewStage(std::string name, schema::TaskSchema const& task, SettingsJson promotion)
{
    SettingsJson payload = SettingsJson::object();
    for (schema::ScenarioParameter const& parameter : task.scenario) payload[parameter.name] = FirstStageValue(parameter);
    return {{"name", std::move(name)}, {"payload", std::move(payload)}, {"promotion", std::move(promotion)}};
}

SettingsJson EpisodeRule(std::string const& metric)
{
    return {{"source", "episode"}, {"metric", metric}, {"window", FirstWindow}, {"threshold", FirstThreshold}};
}

SettingsJson UpdateRule()
{
    return {{"source", "updates"}, {"updates", FirstUpdates}};
}

} // namespace

SettingsJson NewCurriculum(schema::TaskSchema const& task)
{
    std::vector<std::string> const metrics = StageMetrics(task);
    SettingsJson stages = SettingsJson::array();
    stages.push_back(NewStage("stage_1", task, metrics.empty() ? UpdateRule() : EpisodeRule(metrics.front())));
    return {{"schema", "ppokit.curriculum/1"}, {"id", task.name.empty() ? "curriculum" : task.name}, {"stages", std::move(stages)}};
}

void DeclareCurriculum(schema::Project& project, schema::TaskSchema const& task)
{
    constexpr char File[] = "curriculum.json";
    std::filesystem::path const file = project.root / File;
    if (!std::filesystem::exists(file))
        artifacts::WriteFileAtomically(file, [&task](std::ostream& out) { out << NewCurriculum(task).dump(2) << '\n'; },
            artifacts::AtomicWriteOptions{}, "curriculum");
    // The file is named last: until then the project trains as before.
    NameInProject(project.Manifest(), "externalCurriculumProgress", "checkpoints/curriculum-status.json");
    NameInProject(project.Manifest(), "externalCurriculum", File);
    project = schema::LoadProject(project.manifestName.empty() ? project.root : project.Manifest());
}

SettingsJson AddStage(SettingsJson document, std::size_t after, schema::TaskSchema const& task)
{
    SettingsJson const& former = StageOf(document, after);
    SettingsJson stage = NewStage(FreeName(document, "stage"), task, former.at("promotion"));
    SettingsJson& stages = StagesOf(document);
    stages.insert(stages.begin() + static_cast<std::ptrdiff_t>(after) + 1, std::move(stage));
    return document;
}

SettingsJson CopyStage(SettingsJson document, std::size_t stage)
{
    SettingsJson copy = StageOf(document, stage);
    std::string const from = NameOf(copy);
    std::string const name = FreeName(document, from);
    copy["name"] = name;
    RenameShare(copy, from, name);
    SettingsJson& stages = StagesOf(document);
    stages.insert(stages.begin() + static_cast<std::ptrdiff_t>(stage) + 1, std::move(copy));
    return document;
}

SettingsJson MoveStage(SettingsJson document, std::size_t from, std::size_t to)
{
    SettingsJson moved = StageOf(document, from);
    (void)StageOf(document, to);
    SettingsJson& stages = StagesOf(document);
    stages.erase(stages.begin() + static_cast<std::ptrdiff_t>(from));
    stages.insert(stages.begin() + static_cast<std::ptrdiff_t>(to), std::move(moved));
    KeepFormerShares(document);
    return document;
}

SettingsJson RemoveStage(SettingsJson document, std::size_t stage)
{
    (void)StageOf(document, stage);
    SettingsJson& stages = StagesOf(document);
    if (stages.size() == 1) throw std::invalid_argument("A curriculum has at least one stage.");
    stages.erase(stages.begin() + static_cast<std::ptrdiff_t>(stage));
    KeepFormerShares(document);
    return document;
}

SettingsJson RenameStage(SettingsJson document, std::size_t stage, std::string const& name)
{
    std::string const former = NameOf(StageOf(document, stage));
    if (name == former) return document;
    if (name.find_first_not_of(' ') == std::string::npos) throw std::invalid_argument("A stage needs a name.");
    if (IsTaken(document, name)) throw std::invalid_argument("Another stage is named '" + name + "'.");
    StageOf(document, stage)["name"] = name;
    for (SettingsJson& other : StagesOf(document)) RenameShare(other, former, name);
    return document;
}

SettingsJson FirstStageValue(schema::ScenarioParameter const& parameter)
{
    switch (parameter.type)
    {
    case schema::ParameterType::Bool:
        return parameter.defaultValue.value_or(0.0) != 0.0;
    case schema::ParameterType::Enum:
        return parameter.values.empty() ? std::string()
                                        : parameter.values[std::min(static_cast<std::size_t>(parameter.defaultValue.value_or(0.0)), parameter.values.size() - 1)];
    case schema::ParameterType::Int:
        return {std::llround(parameter.defaultValue.value_or(parameter.minimum)), std::llround(parameter.defaultValue.value_or(parameter.maximum))};
    case schema::ParameterType::Float:
        break;
    }
    return {parameter.defaultValue.value_or(parameter.minimum), parameter.defaultValue.value_or(parameter.maximum)};
}

SettingsJson SetStageValue(SettingsJson document, std::size_t stage, std::string const& name, SettingsJson const& value)
{
    SettingsJson& entry = StageOf(document, stage);
    if (!entry.contains("payload")) entry["payload"] = SettingsJson::object();
    if (value.is_null()) entry["payload"].erase(name);
    else entry["payload"][name] = value;
    return document;
}

std::vector<std::string> StageMetrics(schema::TaskSchema const& task)
{
    std::vector<std::string> names;
    for (schema::EpisodeMetric const& metric : task.metrics)
        if (metric.kind == schema::MetricKind::Flag) names.push_back(metric.name);
    return names;
}

SettingsJson PassOnEpisodes(SettingsJson document, std::size_t stage, std::string const& metric)
{
    SettingsJson& promotion = StageOf(document, stage)["promotion"];
    if (promotion.value("source", std::string()) == "episode") promotion["metric"] = metric;
    else promotion = EpisodeRule(metric);
    return document;
}

SettingsJson PassOnEvaluation(SettingsJson document, std::size_t stage, std::string const& suite, std::string const& metric)
{
    SettingsJson& promotion = StageOf(document, stage)["promotion"];
    std::string const former = promotion.value("source", std::string()) == "evaluation" ? promotion.value("metric", std::string()) : std::string();
    SettingsJson rule{{"source", "evaluation"}, {"suite", suite}};
    if (!metric.empty())
    {
        rule["metric"] = metric;
        rule["threshold"] = metric == former && promotion.contains("threshold") ? promotion.at("threshold") : SettingsJson(FirstThreshold);
    }
    promotion = std::move(rule);
    return document;
}

SettingsJson PassOnUpdates(SettingsJson document, std::size_t stage)
{
    SettingsJson& promotion = StageOf(document, stage)["promotion"];
    if (promotion.value("source", std::string()) != "updates") promotion = UpdateRule();
    return document;
}

SettingsJson SetAutoAdvance(SettingsJson document, std::size_t stage, bool advances)
{
    SettingsJson& entry = StageOf(document, stage);
    if (advances) entry.erase("auto_advance");
    else entry["auto_advance"] = false;
    return document;
}

Rehearsal RehearsalOf(SettingsJson const& document)
{
    Rehearsal rehearsal;
    rehearsal.everyBlocks = CountIn(document, "rehearsal_every_blocks", rehearsal.everyBlocks);
    rehearsal.blockUpdates = CountIn(document, "block_updates", rehearsal.blockUpdates);
    auto const clock = document.find("rehearsal_clock");
    rehearsal.fromRun = clock != document.end() && *clock == "run";
    return rehearsal;
}

SettingsJson SetRehearsal(SettingsJson document, Rehearsal const& rehearsal)
{
    if (rehearsal.blockUpdates == 0) throw std::invalid_argument("A block has at least 1 update.");
    // Each block out of one would never train the stage itself.
    if (rehearsal.everyBlocks == 1) throw std::invalid_argument("At least one block out of 2 stays with the stage.");
    auto const set = [&document](char const* key, SettingsJson const& value, bool usual) {
        // A usual value is written only where the file already says it.
        if (!usual || document.contains(key)) document[key] = value;
    };
    set("rehearsal_every_blocks", rehearsal.everyBlocks, rehearsal.everyBlocks == 0);
    set("block_updates", rehearsal.blockUpdates, rehearsal.blockUpdates == Rehearsal{}.blockUpdates);
    set("rehearsal_clock", rehearsal.fromRun ? "run" : "stage", !rehearsal.fromRun);
    return document;
}

std::vector<std::uint32_t> SharesOf(SettingsJson const& document, std::size_t stage)
{
    SettingsJson const& stages = document.at("stages");
    std::vector<std::uint32_t> blocks;
    if (stage >= stages.size() || !stages[stage].contains(Weights)) return blocks;
    for (std::size_t index = 0; index <= stage; ++index)
        blocks.push_back(CountIn(stages[stage].at(Weights), NameOf(stages[index]).c_str(), std::uint32_t{0}));
    return blocks;
}

SettingsJson SetShares(SettingsJson document, std::size_t stage, std::vector<std::uint32_t> const& blocks)
{
    SettingsJson& entry = StageOf(document, stage);
    entry.erase(Weights);
    if (blocks.empty()) return document;
    if (blocks.size() != stage + 1 || blocks.back() == 0) throw std::invalid_argument("A stage keeps at least 1 block for itself.");
    SettingsJson weights = SettingsJson::object();
    for (std::size_t index = 0; index < blocks.size(); ++index)
        if (blocks[index] != 0) weights[NameOf(StagesOf(document)[index])] = blocks[index];
    entry[Weights] = std::move(weights);
    return document;
}

} // namespace ppokit::editor
