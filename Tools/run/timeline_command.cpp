// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Plays every snapshot of the learning history on a suite and writes the timeline the Studio shows.
 */
#include "timeline_command.hpp"

#include "actors.hpp"
#include "campaign_player.hpp"
#include "evaluation_recording.hpp"
#include "process_control.hpp"
#include "xray_probe.hpp"
#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/environment/environment_library.hpp"
#include "ppokit/eval/evaluation.hpp"
#include "ppokit/runtime/history.hpp"
#include "ppokit/runtime/observers.hpp"
#include "ppokit/runtime/run_files.hpp"
#include "ppokit/runtime/writer_lock.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "ppokit/view/replay.hpp"
#include "ppokit/view/xray.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace ppokit::tools {

namespace fs = std::filesystem;

namespace {

/** @brief What a snapshot of the history was saved with: the context an evaluation of its policy plays in. */
struct SnapshotContext final
{
    std::optional<std::string> state;
    std::vector<double> weights;
};

/** @brief Why the X-rays of a timeline have no critic value, and for how many snapshots. */
using TimelineValueNotes = std::map<std::string, std::size_t>;

/**
 * @brief Says once, after a timeline --xray, which snapshots have no critic value and why.
 * @details The history keeps the actor of each snapshot (its policy file) and not its critic:
 * a training artifact, which holds the critic with both optimizers, is 6 (pong template) to 15
 * (team template) times larger than the policy, kept as many times as --history-keep says.
 * The critic of the newest update is in the LATEST training checkpoint; the older snapshots
 * are played and shadowed, without V(s).
 */
void ReportTimelineValues(TimelineValueNotes const& notes, std::size_t snapshots)
{
    for (auto const& [note, count] : notes)
    {
        if (note == tools::XrayOtherGenerationNote)
        {
            std::cout << "X-ray: " << count << " of " << snapshots << " snapshots have no critic value V(s): the "
                      << "history keeps their actor alone." << std::endl;
        }
        else
        {
            std::cout << "X-ray without value for " << count << " of " << snapshots << " snapshots: " << note
                      << std::endl;
        }
    }
}

/** @brief Reads history/<update>/context.json, the wrapper --environment-state reads. */
SnapshotContext ReadSnapshotContext(fs::path const& file)
{
    std::ifstream input(file);
    if (!input) throw std::runtime_error("cannot open the snapshot context " + file.string());
    nlohmann::json const context = nlohmann::json::parse(input);
    SnapshotContext result;
    result.state = context.at("state").get<std::string>();
    if (context.contains("reward_weights")) result.weights = context.at("reward_weights").get<std::vector<double>>();
    return result;
}

/**
 * @brief Plays a suite with the policy of one snapshot and records its first episodes.
 * @param setup Project, task and libraries.
 * @param suite Suite played: the score covers all of it.
 * @param snapshot Snapshot of the history to play.
 * @param folder Folder the replay goes to: the staging folder of the suite's timeline.
 * @param recordedEpisodes Episodes recorded in the replay, from the first of the campaign.
 * @param withXray Whether the decision X-ray of the replay is recorded beside it (--xray).
 * @param observers Observers of the project, called at each step.
 * @param control Control channel of the Studio, or null.
 * @param valueNotes Why the X-rays have no value, with the number of snapshots for each reason.
 * @return The entry of the snapshot in timeline.json.
 */
nlohmann::ordered_json TimelineEntry(RunSetup const& setup, eval::EvaluationSuite const& suite,
    runtime::HistorySnapshot const& snapshot, fs::path const& folder, std::uint64_t recordedEpisodes, bool withXray,
    runtime::ObserverSet& observers, ipc::Worker* control, TimelineValueNotes& valueNotes)
{
    fs::path const source = runtime::HistorySnapshotFolder(setup.project.Checkpoints(), snapshot.update);
    fs::path const policy = source / runtime::HistoryPolicyFile;
    std::string const digest = artifacts::Sha256OfFile(policy);
    SnapshotContext const context = ReadSnapshotContext(source / runtime::HistoryContextFile);
    std::unique_ptr<Actor> const actor = OpenActor(setup, policy, digest);
    std::string const replayName = runtime::HistorySnapshotName(snapshot.update) + runtime::TimelineReplayExtension;
    eval::EvaluationReport report;
    {
        // Closed before the entry is returned: the file is complete when timeline.json names it.
        std::unique_ptr<view::ReplayWriter> const replay = OpenReplayAt(setup, folder / replayName);
        // The value needs the critic of the snapshot's own update: only LATEST has its training artifact.
        XrayRecording const xray =
            replay ? OpenXray(setup, withXray, policy, folder / replayName, false) : XrayRecording{};
        if (xray.probe && !xray.probe->Header().hasValue) ++valueNotes[xray.probe->ValueNote()];
        ProcessControl playing(control);
        // One thread: the recording follows the episodes.
        report = PlayCampaign({setup, suite, context.state, context.weights, {}},
            {*actor, observers, nullptr, {replay.get(), recordedEpisodes, xray.Probe()}, {}}, 1, playing).report;
        // Named where CommitTimeline puts it: the staging folder is gone when the line is read.
        FinishXray(xray, runtime::TimelineFolder(setup.project.Checkpoints(), suite.name) / replayName);
    }
    report.policySha256 = digest;
    std::cout << "update " << snapshot.update << ": mean return " << report.Metric("mean_return") << ", "
              << (report.Passed() ? "passed" : "not passed") << std::endl;
    nlohmann::ordered_json entry;
    entry["update"] = snapshot.update;
    entry["policy_sha256"] = digest;
    entry["replay"] = setup.task.world ? nlohmann::ordered_json(replayName) : nlohmann::ordered_json(nullptr);
    entry["mean_return"] = report.Metric("mean_return");
    entry["mean_length"] = report.Metric("mean_length");
    entry["passed"] = report.Passed();
    entry["report"] = nlohmann::ordered_json::parse(report.ToJson());
    return entry;
}

/**
 * @brief Builds the timeline of one suite: a replay and a score per snapshot of the history,
 *        and timeline.json that lists them.
 * @details The whole timeline is built in a staging folder, then published in place of the
 * former one at once (runtime::CommitTimeline): a build that fails, or is stopped (Studio
 * Stop, Ctrl+C), leaves the former timeline.json with the replays and X-rays it names. The
 * caller holds the project (HoldHistory), so no other build or training runs meanwhile.
 * @throws RunStopped or std::exception as the campaigns throw; the staging folder is then
 *         removed (best effort: the next build removes what is left).
 */
void BuildTimeline(RunSetup const& setup, eval::EvaluationSuite const& suite, runtime::HistoryIndex const& history,
    std::uint64_t recordedEpisodes, bool withXray, runtime::ObserverSet& observers, ipc::Worker* control)
{
    fs::path const checkpoints = setup.project.Checkpoints();
    fs::path const stage = runtime::BeginTimeline(checkpoints, suite.name);
    std::cout << "Timeline of '" << suite.name << "': " << history.snapshots.size() << " snapshots, "
              << suite.Episodes() << " episodes each." << std::endl;
    try
    {
        nlohmann::ordered_json snapshots = nlohmann::ordered_json::array();
        TimelineValueNotes valueNotes;
        for (runtime::HistorySnapshot const& snapshot : history.snapshots)
        {
            snapshots.push_back(
                TimelineEntry(setup, suite, snapshot, stage, recordedEpisodes, withXray, observers, control, valueNotes));
        }
        ReportTimelineValues(valueNotes, history.snapshots.size());
        nlohmann::ordered_json timeline;
        timeline["schema"] = runtime::TimelineSchema;
        timeline["suite"] = suite.name;
        timeline["suite_sha256"] = eval::SuiteSha256(suite);
        timeline["task_contract"] = setup.task.contract;
        timeline["recorded_episodes"] = std::min<std::uint64_t>(recordedEpisodes, suite.Episodes());
        timeline["snapshots"] = std::move(snapshots);
        std::string const text = timeline.dump(2) + "\n";
        // Written last: a staging folder with its timeline.json holds a complete timeline.
        artifacts::WriteFileAtomically(
            stage / runtime::TimelineFile, [&](std::ostream& out) { out << text; }, artifacts::AtomicWriteOptions{},
            "timeline");
        runtime::CommitTimeline(checkpoints, suite.name);
    }
    catch (...)
    {
        // timeline.json goes first: a removal stopped half-way must not leave a stage that
        // looks complete, which the next build would publish over the former timeline.
        std::error_code ignored;
        fs::remove(stage / runtime::TimelineFile, ignored);
        fs::remove_all(stage, ignored);
        throw;
    }
    std::cout << "Timeline: " << (runtime::TimelineFolder(checkpoints, suite.name) / runtime::TimelineFile).string()
              << '\n';
}

/**
 * @brief Holds the project against a training run for the time a timeline reads its history.
 * @throws std::runtime_error when a training run (or another timeline) holds it.
 */
std::unique_ptr<runtime::WriterLock> HoldHistory(schema::Project const& project)
{
    try
    {
        return std::make_unique<runtime::WriterLock>(runtime::TrainingOutputs(project));
    }
    catch (std::exception const& held)
    {
        throw std::runtime_error("a training run holds this project (" + std::string(held.what())
            + "): it thins the learning history while it trains. Build the timeline once it has stopped");
    }
}

} // namespace

int Timeline(RunSetup const& setup, Options const& options, ipc::Worker* control)
{
    if (setup.suites.empty())
    {
        throw std::runtime_error(setup.project.Evaluations().string()
            + " has no evaluation suite: create one (eval/<suite>.json) to build a timeline");
    }
    fs::path const checkpoints = setup.project.Checkpoints();
    std::unique_ptr<runtime::WriterLock> const held = HoldHistory(setup.project);
    runtime::HistoryIndex const history = runtime::ReadHistory(checkpoints);
    if (history.snapshots.empty())
    {
        throw std::runtime_error(runtime::HistoryFolder(checkpoints).string()
            + " has no snapshot: train with --history-every N to keep the learning history");
    }
    runtime::ObserverSet observers(
        setup.task, setup.graphs.observers, setup.environment->Info().agentCapacity, setup.settings.seed);
    for (eval::EvaluationSuite const& suite : setup.suites)
    {
        if (!options.suite.empty() && suite.name != options.suite)
        {
            continue;
        }
        BuildTimeline(setup, suite, history, options.episodes.value_or(DefaultTimelineEpisodes), options.xray, observers, control);
    }
    return 0;
}

} // namespace ppokit::tools
