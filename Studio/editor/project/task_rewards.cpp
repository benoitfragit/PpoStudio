// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file task_rewards.cpp
 * @brief The reward weights of task.json and the ones the next training takes.
 */
#include "ppokit/editor/task_rewards.hpp"

#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/runtime/publication.hpp"
#include "ppokit/schema/compute_schema.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>
#include <stdexcept>

namespace ppokit::editor {
namespace {

namespace fs = std::filesystem;
/** @brief Keeps the keys of task.json in the order of the file. */
using OrderedJson = nlohmann::ordered_json;

/** @brief The rewards changed in the Studio that no training took yet. */
fs::path WaitingFile(schema::Project const& project)
{
    return project.Checkpoints() / "reward_weights.json";
}

/** @brief The argument of the next training. */
fs::path NextFile(schema::Project const& project)
{
    return project.Checkpoints() / "reward_weights.next.json";
}

std::string ReadText(fs::path const& file)
{
    std::ifstream input(file, std::ios::binary);
    if (!input)
    {
        throw std::runtime_error("cannot read " + file.u8string());
    }
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

void WriteText(fs::path const& file, std::string const& text)
{
    fs::create_directories(file.parent_path());
    artifacts::WriteFileAtomically(
        file, [&text](std::ostream& out) { out << text; }, artifacts::AtomicWriteOptions::Binary(), "reward weights");
}

/** @brief The names that wait; a file that does not read is as good as absent. */
OrderedJson ReadWaiting(schema::Project const& project)
{
    std::error_code error;
    if (!fs::is_regular_file(WaitingFile(project), error)) return OrderedJson::array();
    OrderedJson waiting = OrderedJson::parse(ReadText(WaitingFile(project)), nullptr, false);
    return waiting.is_array() ? waiting : OrderedJson::array();
}

/** @brief The weights of the checkpoint, in the order of task.json; empty when it does not say. */
std::vector<double> TrainedWeights(schema::Project const& project, schema::TaskSchema const& task)
{
    try
    {
        std::optional<runtime::PublishedGeneration> const generation = runtime::ReadPublicationManifest(project);
        if (generation && generation->rewardWeights.size() == task.rewards.size()) return generation->rewardWeights;
    }
    catch (std::exception const&)
    {
        // Being written, or of another project layout: the training itself will say.
    }
    return {};
}

/** @brief The entry of a reward among `rewards`, with its weight changed. */
void SetWeight(OrderedJson& rewards, std::string const& source, std::string const& channel, double weight)
{
    if (!rewards.is_object() || !rewards.contains(channel) || !rewards.at(channel).is_object())
        throw std::runtime_error(source + ": no reward '" + channel + "'");
    if (!std::isfinite(weight)) throw std::runtime_error(source + ": the weight of '" + channel + "' must be a finite number");
    rewards.at(channel)["weight"] = weight;
}

/** @brief The rewards compute.json gives; not an object when it has none. */
OrderedJson ComputedRewards(OrderedJson const& document)
{
    OrderedJson const zone = document.is_object() ? document.value("rewards", OrderedJson()) : OrderedJson();
    return zone.is_object() ? zone.value("channels", OrderedJson()) : OrderedJson();
}

/** @brief Whether both texts hold the same JSON: numbers compare as numbers, 1 is 1.0. */
bool SameJson(std::string const& left, std::string const& right)
{
    return OrderedJson::parse(left, nullptr, false) == OrderedJson::parse(right, nullptr, false);
}

} // namespace

std::string WithRewardWeight(std::string const& taskText, std::string const& source, std::string const& channel, double weight)
{
    OrderedJson document = OrderedJson::parse(taskText, nullptr, false);
    OrderedJson none;
    SetWeight(document.is_object() && document.contains("rewards") ? document.at("rewards") : none, source, channel, weight);
    std::string text = document.dump(2) + "\n";
    // The parser of ppokit-run decides: a task it refuses is never returned.
    (void)schema::ParseTaskSchema(text, source);
    return text;
}

std::string WithComputedRewardWeight(std::string const& computeText, std::string const& source, std::string const& channel, double weight,
    schema::TaskSchema const& task)
{
    OrderedJson document = OrderedJson::parse(computeText, nullptr, false);
    OrderedJson channels = ComputedRewards(document);
    SetWeight(channels, source, channel, weight);
    document.at("rewards")["channels"] = std::move(channels);
    std::string text = document.dump(2) + "\n";
    (void)schema::ParseCompute(text, source, task);
    return text;
}

bool WeightInCompute(schema::Project const& project, std::string const& channel)
{
    std::error_code error;
    if (project.compute.empty() || !fs::is_regular_file(project.root / project.compute, error)) return false;
    OrderedJson const rewards = ComputedRewards(OrderedJson::parse(ReadText(project.root / project.compute), nullptr, false));
    return rewards.is_object() && rewards.contains(channel) && rewards.at(channel).is_object()
        && rewards.at(channel).value("replaces", OrderedJson(false)) != OrderedJson(true);
}

void SaveRewardWeight(schema::Project const& project, std::string const& channel, double weight)
{
    bool const computed = WeightInCompute(project, channel);
    fs::path const file = computed ? project.root / project.compute : project.Task();
    std::string const current = ReadText(file);
    std::string const source = file.filename().u8string();
    std::string const changed = computed ? WithComputedRewardWeight(current, source, channel, weight, schema::LoadTaskSchema(project.Task()))
                                         : WithRewardWeight(current, source, channel, weight);
    std::error_code error;
    if (fs::exists(project.LatestCheckpoint(), error))
    {
        // First: a change that no training would take is worse than none.
        OrderedJson waiting = ReadWaiting(project);
        if (std::find(waiting.begin(), waiting.end(), OrderedJson(channel)) == waiting.end()) waiting.push_back(channel);
        WriteText(WaitingFile(project), waiting.dump() + "\n");
    }
    if (!SameJson(changed, current)) WriteText(file, changed);
}

std::vector<RewardWeightChange> RewardWeightChanges(schema::Project const& project, schema::TaskSchema const& task, bool fresh)
{
    std::vector<RewardWeightChange> changes;
    std::error_code error;
    if (!fs::exists(project.LatestCheckpoint(), error)) return changes;
    OrderedJson const waiting = ReadWaiting(project);
    std::vector<double> const trained = TrainedWeights(project, task);
    for (std::size_t index = 0; index < task.rewards.size(); ++index)
    {
        schema::RewardChannel const& channel = task.rewards[index];
        bool const waits = std::find(waiting.begin(), waiting.end(), OrderedJson(channel.name)) != waiting.end();
        // An environment that stores floats reports 0.1 as 0.10000000149.
        bool const same = !trained.empty() && static_cast<float>(trained[index]) == static_cast<float>(channel.weight);
        if (same || (trained.empty() && !waits)) continue;
        changes.push_back({channel.name, channel.label.empty() ? channel.name : channel.label,
            trained.empty() ? std::nullopt : std::optional<double>(trained[index]), channel.weight, fresh || waits});
    }
    return changes;
}

std::optional<fs::path> WriteRewardWeightsForTraining(schema::Project const& project, schema::TaskSchema const& task, bool fresh)
{
    OrderedJson weights = OrderedJson::object();
    if (fresh)
    {
        // A reward without "weight" keeps the one of the library.
        OrderedJson const document = OrderedJson::parse(ReadText(project.Task()), nullptr, false);
        for (schema::RewardChannel const& channel : task.rewards)
        {
            OrderedJson const* const declared = document.is_object() && document.contains("rewards")
                    && document.at("rewards").contains(channel.name) ? &document.at("rewards").at(channel.name) : nullptr;
            if (declared != nullptr && declared->contains("weight")) weights[channel.name] = channel.weight;
        }
    }
    else
    {
        for (RewardWeightChange const& change : RewardWeightChanges(project, task, false))
        {
            if (change.taken) weights[change.channel] = change.wanted;
        }
    }
    if (weights.empty()) return std::nullopt;
    WriteText(NextFile(project), weights.dump(2) + "\n");
    return NextFile(project);
}

void RewardWeightsTaken(schema::Project const& project) noexcept
{
    std::error_code ignored;
    fs::remove(WaitingFile(project), ignored);
    fs::remove(NextFile(project), ignored);
}

} // namespace ppokit::editor
