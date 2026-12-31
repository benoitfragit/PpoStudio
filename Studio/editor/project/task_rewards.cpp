// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file task_rewards.cpp
 * @brief The reward weights of task.json and the ones the next training takes.
 */
#include "ppokit/editor/task_rewards.hpp"

#include "task_update.hpp"

#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/editor/task_edit.hpp"
#include "ppokit/runtime/publication.hpp"
#include "ppokit/schema/task_codegen.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>
#include <stdexcept>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ppokit::editor {
namespace {

namespace fs = std::filesystem;
/** @brief Keeps the keys of task.json in the order of the file. */
using OrderedJson = nlohmann::ordered_json;

#if !defined(_WIN32)
// The atomic writer locks the containing directory on POSIX. Locking that directory
// twice would deadlock, and locking its parent would require listing unrelated projects.
// Use the task itself for the transaction and verify that it has not been replaced.
class TaskLock final
{
public:
    explicit TaskLock(fs::path const& path) : fd_(::open(path.c_str(), O_RDONLY | O_CLOEXEC))
    {
        if (fd_ < 0) throw std::runtime_error("Cannot open the task for editing. Check the file permissions.");
        struct stat opened{}, current{};
        if (::flock(fd_, LOCK_EX | LOCK_NB) != 0 || ::fstat(fd_, &opened) != 0 || ::stat(path.c_str(), &current) != 0
            || opened.st_dev != current.st_dev || opened.st_ino != current.st_ino)
        {
            ::close(fd_);
            throw std::runtime_error("The task changed on disk or is being saved. Reopen the entry and try again.");
        }
    }

    ~TaskLock() { ::close(fd_); }
    TaskLock(TaskLock const&) = delete;
    TaskLock& operator=(TaskLock const&) = delete;

private:
    int fd_;
};
#endif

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
    auto options = artifacts::AtomicWriteOptions::Binary();
    options.backupPolicy = artifacts::BackupPolicy::LeaveBackupAlone;
    artifacts::WriteFileAtomically(file, [&text](std::ostream& out) { out << text; }, options, "Task");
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

} // namespace

std::string WithRewardWeight(std::string const& taskText, std::string const& source, std::string const& channel, double weight)
{
    OrderedJson document = OrderedJson::parse(taskText, nullptr, false);
    if (!document.is_object() || !document.contains("rewards") || !document.at("rewards").is_object()
        || !document.at("rewards").contains(channel) || !document.at("rewards").at(channel).is_object())
    {
        throw std::runtime_error(source + ": no reward '" + channel + "'");
    }
    if (!std::isfinite(weight))
    {
        throw std::runtime_error(source + ": the weight of '" + channel + "' must be a finite number");
    }
    auto& reward = document.at("rewards").at(channel);
    // An absent weight leaves the environment in control, even when Studio displays 1.
    if (reward.contains("weight") && reward.at("weight") == weight) return taskText;
    reward["weight"] = weight;
    std::string text = document.dump(2) + "\n";
    // The parser of ppokit-run decides: a task it refuses is never returned.
    (void)schema::ParseTaskSchema(text, source);
    return text;
}

void detail::WriteTaskChange(schema::Project const& project, std::string const& before, std::string const& after,
    std::string const& pendingWeight)
{
    fs::path const file = project.Task();
    auto const task = schema::ParseTaskSchema(after, file.filename().u8string());
    bool const queueWeight = !pendingWeight.empty()
        && fs::u8path(schema::CommandExecutable(project, schema::ProjectCommand::Train)).stem() == "ppokit-run";
    if (before == after)
    {
        if (!queueWeight) return;
        // Pressing Enter can explicitly restore the file weight over a different live weight.
        auto const changes = RewardWeightChanges(project, task, false);
        if (std::none_of(changes.begin(), changes.end(), [&](RewardWeightChange const& change) {
                return change.channel == pendingWeight && !change.taken;
            })) return;
    }
    else if (TaskUsesCppLayout(project)) (void)schema::GenerateTaskLayoutHeader(task, file.filename().u8string());

    // Serialize the snapshot check and both replacements between Studio instances.
#if defined(_WIN32)
    artifacts::detail::ScopedPathLock const lock(fs::canonical(file.parent_path()), "Task");
#else
    TaskLock const lock(file);
#endif
    auto const check = [&] {
        if (ReadText(file) != before)
            throw std::runtime_error("The task changed on disk. Cancel and reopen the entry to edit the latest version.");
    };
    check();
    fs::path const waitingFile = WaitingFile(project);
    bool queued = false;
    std::optional<std::string> previous;
    if (queueWeight && fs::exists(project.LatestCheckpoint()))
    {
        if (fs::exists(waitingFile)) previous = ReadText(waitingFile);
        OrderedJson waiting = previous ? OrderedJson::parse(*previous, nullptr, false) : OrderedJson::array();
        if (!waiting.is_array()) waiting = OrderedJson::array();
        if (std::find(waiting.begin(), waiting.end(), OrderedJson(pendingWeight)) == waiting.end())
        {
            waiting.push_back(pendingWeight);
            WriteText(waitingFile, waiting.dump() + "\n");
            queued = true;
        }
    }
    try
    {
        if (queued) check();
        if (before != after) WriteText(file, after);
    }
    catch (...)
    {
        // A failed save must not cause Resume to take a weight the user never committed.
        if (queued)
        {
            if (previous) WriteText(waitingFile, *previous);
            else fs::remove(waitingFile);
        }
        throw;
    }
}

void SaveRewardWeight(schema::Project const& project, std::string const& channel, double weight,
    std::string const* expectedTask)
{
    fs::path const file = project.Task();
    std::string const current = expectedTask ? *expectedTask : ReadText(file);
    std::string const changed = WithRewardWeight(current, file.filename().u8string(), channel, weight);
    detail::WriteTaskChange(project, current, changed, channel);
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
