// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Plays the evaluation suites and writes their reports, with the replays that are asked for.
 */
#include "eval_command.hpp"

#include "actors.hpp"
#include "campaign.hpp"
#include "campaign_helpers.hpp"
#include "campaign_player.hpp"
#include "campaign_report.hpp"
#include "evaluation_recording.hpp"
#include "opponents.hpp"
#include "policy_choice.hpp"
#include "process_control.hpp"
#include "stop_request.hpp"
#include "xray_probe.hpp"
#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/editor/evaluation_replay.hpp"
#include "ppokit/environment/environment_library.hpp"
#include "ppokit/eval/evaluation.hpp"
#include "ppokit/network/network_library.hpp"
#include "ppokit/runtime/observers.hpp"
#include "ppokit/runtime/writer_lock.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/policy_reference.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "ppokit/view/replay.hpp"
#include "ppokit/view/xray.hpp"

#if PPOSTUDIO_DISTRIBUTED
#include "ppokit/distributed/progress_listener.hpp"
#include "shared_campaigns.hpp"
#endif

#include <nlohmann/json.hpp>

#include <exception>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <system_error>
#include <utility>
#include <vector>

namespace ppokit::tools {

namespace fs = std::filesystem;

namespace {

/** @brief What an evaluation that has something to remove prints on standard error when the first stop signal arrives. */
constexpr char EvaluationStopNotice[] = "Stopping the evaluation (Ctrl+C again to kill)...\n";

/** @brief The replay of a suite's campaign: beside its report, with the extension .ppkr. */
fs::path ReplayPath(fs::path const& report)
{
    return fs::path(report).replace_extension(".ppkr");
}

/** @brief What the names of a StagedRecording start with. */
constexpr char StagedRecordingPrefix[] = ".stage-";

/** @brief What a program locks (runtime::WriterLock) while it records the evaluation of `suite` or writes its report. */
fs::path LockedReport(schema::Project const& project, std::string const& suite)
{
    return project.Checkpoints() / ".evaluation" / suite / "report";
}

/**
 * @brief The replay of a campaign and its X-ray while they are recorded: beside the former ones, under names of their own.
 * @details A recording that does not reach its end (a stop, a failure) removes them, and leaves the former ones whole.
 * What a killed one leaves goes with the next evaluation (RemoveAbandonedRecordings).
 */
class StagedRecording final
{
public:
    /** @param replay Where a complete recording goes. */
    explicit StagedRecording(fs::path replay)
        : published_(std::move(replay)), staged_(published_.parent_path() / StagedRecordingPrefix)
    {
        staged_ += published_.filename();
    }
    StagedRecording(StagedRecording const&) = delete;
    StagedRecording& operator=(StagedRecording const&) = delete;
    ~StagedRecording()
    {
        std::error_code ignored;
        fs::remove(staged_, ignored);
        fs::remove(view::XrayPathFor(staged_), ignored);
    }

    /** @brief The replay to write; the X-ray goes beside it (view::XrayPathFor). */
    fs::path const& Replay() const noexcept { return staged_; }

    /**
     * @brief Puts the complete recording in place of the former one. Its files must be closed: Windows renames no open file.
     * @throws std::filesystem::filesystem_error when a former file stays held, on Windows, by a program that reads it.
     */
    void Publish() const
    {
        // The former X-ray goes first: it describes other frames than the new replay.
        fs::path const xray = view::XrayPathFor(published_);
        std::error_code const held = artifacts::RetryWhileHeld(
            [&xray] {
                std::error_code failure;
                fs::remove(xray, failure);
                return failure;
            },
            &artifacts::HeldForAMoment);
        if (held) throw fs::filesystem_error("cannot replace the X-ray", xray, held);
        artifacts::RenameWhileHeld(staged_, published_);
        if (fs::exists(view::XrayPathFor(staged_))) artifacts::RenameWhileHeld(view::XrayPathFor(staged_), xray);
    }

private:
    fs::path published_;
    fs::path staged_;
};

/**
 * @brief Removes what killed programs left of their recordings (StagedRecording) in the checkpoints of the project.
 * @details A program that records holds the lock of its suite (LockedReport): the files of one that still runs stay.
 */
void RemoveAbandonedRecordings(schema::Project const& project)
{
    try
    {
        // .stage-evaluation_SUITE.ppkr, and the other names of ReportPath: the suite follows the first '_'.
        std::map<std::string, std::vector<fs::path>> left;
        for (fs::directory_entry const& entry : fs::directory_iterator(project.Checkpoints()))
        {
            std::string const name = entry.path().stem().u8string();
            std::size_t const kind = name.find('_');
            if (name.rfind(StagedRecordingPrefix, 0) == 0 && kind != std::string::npos && entry.is_regular_file())
                left[name.substr(kind + 1)].push_back(entry.path());
        }
        for (auto const& [suite, files] : left)
        {
            try
            {
                runtime::WriterLock const nobodyRecords({LockedReport(project, suite)});
                std::error_code ignored;
                for (fs::path const& file : files) fs::remove(file, ignored);
            }
            catch (runtime::WriterLockHeld const&)
            {
            }
        }
    }
    catch (std::exception const&)
    {
        // They only take space: a folder that cannot be read stops no evaluation.
    }
}

/**
 * @brief The recorder of a campaign's world frames at `file`, when eval was asked for one (--replay).
 * @throws UsageError when the task has no world section: there is nothing to record.
 */
std::unique_ptr<view::ReplayWriter> OpenReplay(RunSetup const& setup, fs::path const& file)
{
    if (!setup.task.world)
        throw UsageError("--replay records the world groups of task.json, and this task declares none (\"world\")");
    return OpenReplayAt(setup, file);
}

} // namespace

fs::path ReportPath(RunSetup const& setup, Options const& options, std::string const& suite)
{
    if (!options.reportFile.empty()) return fs::absolute(options.reportFile);
    fs::path const report = eval::EvaluationReportPath(setup.project.Checkpoints(), suite);
    if (!options.opponent.empty()) return report.parent_path() / ("match_" + suite + ".json");
    return options.teacher ? report.parent_path() / ("teacher_" + suite + ".json") : report;
}

int Evaluate(RunSetup const& setup, Options const& options, ipc::Worker* control)
{
    if (setup.suites.empty())
    {
        throw std::runtime_error(setup.project.Evaluations().string()
            + " has no evaluation suite: create one (eval/<suite>.json) to evaluate the policy");
    }
    runtime::ObserverSet observers(
        setup.task, setup.graphs.observers, setup.environment->Info().agentCapacity, setup.settings.seed);
    std::optional<CurriculumEvaluationContext> const requested = RequestedStage(setup, options);
    fs::path const opponentFile = setup.project.root / options.opponent;
    std::string const opponentDigest = options.opponent.empty() ? std::string() : artifacts::Sha256OfFile(opponentFile);
    auto const openOpponent = [&] {
        std::unique_ptr<tools::Opponent> opened;
        if (options.opponent.empty()) return opened;
        opened = std::make_unique<tools::Opponent>(*setup.environment, setup.network, setup.project.root);
        opened->Load(opponentFile, opponentDigest);
        return opened;
    };
    std::unique_ptr<tools::Opponent> const opponent = openOpponent();
    RemoveAbandonedRecordings(setup.project);
    // Caught so that a stop also removes the unfinished replay, and the copy of the project that was sent.
    std::optional<tools::StopSignals> stopSignals;
    if (options.replay || options.computers) stopSignals.emplace(EvaluationStopNotice);
    std::unique_ptr<CampaignHelpers> helpers;
#if PPOSTUDIO_DISTRIBUTED
    if (options.computers)
    {
        helpers = std::make_unique<EvaluationComputers>(setup.project.root,
            distributed::ProgressListener{[](std::string const& line) { std::cout << line << std::endl; },
                [control] { return tools::StopGate<ipc::Worker>(control).Stopping(); }});
    }
#endif
    bool passed = true;
    for (eval::EvaluationSuite const& suite : setup.suites)
    {
        if (!options.suite.empty() && suite.name != options.suite)
        {
            continue;
        }
        SelectedPolicy selected;
        std::unique_ptr<Actor> const actor = OpenSelectedPolicy(setup, options, &suite, selected);
        std::optional<CurriculumEvaluationContext> const stage = PlayedStage(setup, requested, selected);
        auto const& policyFile = selected.file;
        nlohmann::json context = nlohmann::json::object();
        // A second recording must not replace the frames before this one's hashes are published.
        std::optional<runtime::WriterLock> reportLock;
        fs::path const output = LockedReport(setup.project, suite.name);
        if (options.replay) reportLock.emplace(std::vector<fs::path>{output});
        fs::path const replayFile = ReplayPath(ReportPath(setup, options, suite.name));
        // Declared before the writers of its files: they are closed when it removes them.
        std::optional<StagedRecording> recording;
        if (options.replay) recording.emplace(replayFile);
        auto replay = recording ? OpenReplay(setup, recording->Replay()) : nullptr;
        XrayRecording xray = replay ? OpenXray(setup, options.xray, policyFile, recording->Replay()) : XrayRecording{};
        CampaignPlayers players{*actor, observers, opponent.get()};
        players.recording.replay = replay.get();
        players.recording.xray = xray.Probe();
        // The teacher is part of the environment: only the threads of a policy can open it again.
        if (!options.teacher)
            players.another = [&] { return CampaignSeat{OpenActor(setup, selected.file, selected.digest), openOpponent()}; };
        Campaign const campaign{setup, suite, selected.state, selected.weights, stage};
        std::string const alone = WhyOneThread(campaign, players);
        if (!helpers && options.threads.value_or(1) > 1 && !alone.empty())
            std::cout << "One thread plays the suite '" << suite.name << "': " << alone << "." << std::endl;
        ProcessControl playing(control);
        CampaignResult played = PlayWith(helpers.get(), campaign, {selected.file, selected.digest, opponentFile, opponentDigest},
            players, options.threads.value_or(0), playing);
        auto& report = played.report;
        context["effective_environment_state"] = played.context.environmentState;
        context["reward_weights"] = played.context.rewardWeights;
        if (opponent)
            context["opponent"] = {{"sha256", opponent->Digest()}, {"wins", played.matches.wins},
                {"draws", played.matches.draws}, {"losses", played.matches.losses}};
        if (replay)
        {
            std::cout << "Replay of " << replay->Frames() << " frames: " << replayFile.string() << '\n';
            replay.reset();
        }
        FinishXray(xray, replayFile);
        report.policySha256 = selected.digest;
        PrintCampaign(report, selected.update, false);
        fs::path const file = ReportPath(setup, options, suite.name);
        fs::create_directories(file.parent_path());
        auto result = nlohmann::json::parse(report.ToJson());
        result.update(context);
        result["evaluation_suite_sha256"] = eval::SuiteSha256(suite);
        result["policy_role"] = selected.role;
        result["policy_file"] = fs::absolute(selected.file).lexically_normal().string();
        if (selected.reference)
            result["policy_origin"] = {{"commit", selected.reference->sourceCommit}, {"path", selected.reference->sourcePath},
                {"sha256", selected.reference->sourceSha256}};
        result["update"] = selected.update ? nlohmann::json(*selected.update) : nlohmann::json(nullptr);
        result["context_source"] = selected.source;
        result["environment_state"] = selected.state ? nlohmann::json(*selected.state) : nlohmann::json(nullptr);
        result["seeds"] = suite.seeds;
        result["environment_scope"] = suite.campaignEnvironment ? "campaign" : "seed";
        result["episodes_per_seed"] = suite.episodesPerSeed;
        result["task_contract"] = setup.task.contract;
        if (auto const settings = setup.project.SettingsFile())
            result["scenario_sha256"] = artifacts::Sha256OfFile(*settings);
        if (fs::is_regular_file(setup.project.Training()))
            result["training_sha256"] = artifacts::Sha256OfFile(setup.project.Training());
        if (!reportLock && options.reportFile.empty()) reportLock.emplace(std::vector<fs::path>{output});
        std::string const text = result.dump(2) + "\n";
        artifacts::WriteFileAtomically(
            file, [&](std::ostream& out) { out << text; }, artifacts::AtomicWriteOptions{}, "evaluation report");
        if (recording)
        {
            xray = {};
            recording->Publish();
            editor::SaveEvaluationReplaySource(file, selected.digest);
        }
        passed = passed && report.Passed();
    }
    if (passed)
    {
        return 0;
    }
    return NotPassedExitCode;
}

} // namespace ppokit::tools
