// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Each step of the training loop, in the order of MakeUpdate.
 */
#include "training_run.hpp"

#include "actors.hpp"
#include "campaign.hpp"
#include "campaign_player.hpp"
#include "campaign_report.hpp"
#include "opponents.hpp"
#include "play_control.hpp"
#include "process_control.hpp"
#include "training_messages.hpp"
#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/environment/environment_library.hpp"
#include "ppokit/eval/best_store.hpp"
#include "ppokit/runtime/probe_record.hpp"
#include "ppokit/runtime/publication.hpp"
#include "ppokit/runtime/weight_request.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "ppokit/schema/train_schema.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace ppokit::tools {

namespace fs = std::filesystem;

namespace {

/** @brief The times of an update as journal metrics (seconds, environment steps per second). */
void AppendTimes(runtime::NamedValues& metrics, CollectionTimes const& times)
{
    auto const seconds = [](std::chrono::steady_clock::duration duration) {
        return std::chrono::duration<double>(duration).count();
    };
    double const total = seconds(times.collection) + seconds(times.update);
    metrics.emplace_back("decide_seconds", seconds(times.decide));
    metrics.emplace_back("environment_seconds", seconds(times.environment));
    metrics.emplace_back("record_seconds", seconds(times.record));
    metrics.emplace_back("collection_seconds", seconds(times.collection));
    metrics.emplace_back("update_seconds", seconds(times.update));
    metrics.emplace_back("environment_steps_per_second",
        total > 0.0 ? static_cast<double>(times.environmentSteps) / total : 0.0);
}

/** @brief The studio's weights, applied to every environment of the run, the ledger and the journal. */
runtime::WeightAnswer ApplyWeights(runtime::WeightRequest const& request, TrainedEnvironments& environments,
    runtime::RewardLedger& ledger, runtime::RunLogWriter& journal, std::uint64_t fromUpdate)
{
    std::vector<double> const previous = ledger.Weights();
    std::vector<double> next = previous;
    for (auto const& [channel, weight] : request.weights)
    {
        if (channel >= next.size() || !std::isfinite(weight))
        {
            return {request.id, false, "Refused: unknown channel or non-finite weight"};
        }
        next[channel] = weight;
    }
    try
    {
        environments.SetWeights(next, previous);
    }
    catch (std::exception const& error)
    {
        return {request.id, false, std::string("Refused by the environment: ") + error.what()};
    }
    ledger.SetWeights(next);
    journal.WriteWeights({fromUpdate, previous, next});
    return {request.id, true, "Applied from update " + std::to_string(fromUpdate)};
}

/** @brief Whether a suite run during training has a campaign at this update (and always after the last). */
bool CampaignDue(eval::EvaluationSuite const& suite, std::uint64_t updates, bool last) noexcept
{
    return suite.everyUpdates != 0 && (last || updates % suite.everyUpdates == 0);
}

/** @brief The suites that have a campaign at this update, in the order they are played. */
std::vector<std::string> DueCampaigns(std::vector<eval::EvaluationSuite> const& suites, std::uint64_t updates, bool last)
{
    std::vector<std::string> due;
    for (eval::EvaluationSuite const& suite : suites)
    {
        if (CampaignDue(suite, updates, last)) due.push_back(suite.name);
    }
    return due;
}

/** @brief Of the campaigns a generation still waits for, those the project still runs during training. */
std::vector<std::string> CampaignsToResume(std::vector<eval::EvaluationSuite> const& suites,
    std::vector<std::string> const& pending)
{
    std::vector<std::string> due;
    for (eval::EvaluationSuite const& suite : suites)
    {
        bool const waits = std::find(pending.begin(), pending.end(), suite.name) != pending.end();
        if (waits && suite.everyUpdates != 0) due.push_back(suite.name);
    }
    return due;
}

/** @brief Whether the journal already holds the campaign of `suite` on update `updates` (a run killed just after it). */
bool CampaignJournaled(fs::path const& journal, std::string const& suite, std::uint64_t updates)
{
    std::vector<runtime::EvaluationRecord> const evaluations = runtime::LoadRunLog(journal).evaluations;
    return std::any_of(evaluations.begin(), evaluations.end(),
        [&](runtime::EvaluationRecord const& record) { return record.update == updates && record.suite == suite; });
}

/**
 * @brief Forgets the episodes in progress of a training run, abandoned between two rollouts
 *        because the curriculum gave the training environments another stage.
 * @details A stage may rebuild the world (another team, another scenario), so the episodes
 * cannot go on: every environment is reset before its next step. The learner opens new
 * episodes at its next decision, and the journal does not add the rewards of an abandoned
 * episode to the next one. Harmless for an episode that had just ended.
 */
void AbandonEpisodes(Trainee& trainee, runtime::RewardLedger& ledger, TrainedEnvironments& environments)
{
    trainee.RestartEpisode();
    environments.AbandonEpisodes(ledger);
}

/**
 * @brief Follows the Studio's choice of the environment the observers watch, between two steps.
 * @details The observers are created again when the choice changes: their frames start over,
 * which a view reads as a new run (its trails are cleared) and not as a jump of the world it
 * was showing. Observers only watch, so the training is the same whichever environment they
 * follow. Should the new observers fail to start, the former ones go on with the new environment.
 * @param observed The environment watched; updated to the requested one.
 */
void WatchRequestedEnvironment(ipc::Worker& control, RunSetup const& setup, std::size_t environments,
    std::size_t& observed, std::unique_ptr<runtime::ObserverSet>& observers)
{
    std::size_t const requested = control.ObservedEnvironment();
    // A request read before the environments existed was not checked against their number.
    if (requested == observed || requested >= environments)
    {
        return;
    }
    observed = requested;
    try
    {
        auto restarted = std::make_unique<runtime::ObserverSet>(setup.task, setup.graphs.observers,
            setup.environment->Info().agentCapacity, setup.settings.seed);
        observers = std::move(restarted);
    }
    catch (std::exception const& error)
    {
        std::cerr << "The observers could not restart (" << error.what() << "): they go on with environment "
                  << requested << "." << std::endl;
    }
    std::cout << "The observers now watch environment " << requested << "." << std::endl;
}

/**
 * @brief Exit code of a training stopped on request (Studio Stop, Ctrl+C, SIGTERM).
 * @details 0, as a Studio stop always was; but a run asked to train --until-passed SUITE that
 * stops before SUITE passed did not reach its goal: NotPassedExitCode, as when its budget
 * ends, so that a script never reads an interrupted search for success. (The Studio does
 * not pass --until-passed.)
 */
int StoppedExitCode(Options const& options, std::uint64_t updates)
{
    if (options.untilPassed.empty()) return 0;
    std::cout << "Suite '" << options.untilPassed << "' did not pass by update " << updates << ".\n";
    return NotPassedExitCode;
}

/** @brief The time spent since `start`. */
double SecondsSince(std::chrono::steady_clock::time_point start)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

} // namespace

/** @brief What a generation publishes besides the learner, as it stands now. */
UpdateBoundary TrainingRun::Boundary() const
{
    UpdateBoundary now{EncodeTrainingState(environments.TrainingStates(), curriculum, paused, environments.competition.get()), ledger.Weights(), {}};
    if (curriculum) now.curriculumStatus = curriculum->StatusJson();
    return now;
}

/** @brief Tidies the learning history of a run that resumes, and takes the snapshot that is due before the first update. */
void TrainingRun::StartHistory(bool resumed)
{
    fs::path const checkpoints = setup.project.Checkpoints();
    // Every resume drops the snapshots beyond its checkpoint, with or without --history-every.
    if (resumed) DropAbandonedSnapshots(checkpoints, updates);
    boundary = Boundary();
    // A new run starts its history with its untrained policy. One that resumes a history takes the due snapshot
    // that a run killed right after its save did not take.
    bool const missed = resumed && runtime::SnapshotDue(history.every, updates) && fs::exists(runtime::HistoryFolder(checkpoints))
        && !runtime::HistorySnapshotComplete(runtime::HistorySnapshotFolder(checkpoints, updates));
    if (missed || (history.every != 0 && !resumed)) SnapshotHistory(trainee, checkpoints, boundary, history);
}

/** @brief Says how the training collects, where its curriculum stands and how far it goes. */
void TrainingRun::Announce(std::uint64_t environmentSeed, fs::path const& curriculumFile) const
{
    if (!setup.plan.Imitates())
    {
        std::cout << "Training environment seed " << environmentSeed << ", checkpoint every " << budget.saveEvery << ".\n";
        if (stepped) AnnounceCollection(setup, *stepped);
        else AnnounceApart(environments.Count(), merged->Threads());
        AnnounceLiveView(setup);
    }
    if (curriculum)
        std::cout << "Curriculum stage " << curriculum->Stage() + 1 << "/" << curriculum->Stages()
                  << " '" << curriculum->StageName() << "'.\n";
    if (nothingLeft)
        std::cout << "The curriculum is completed: nothing is left to train. To train further, change a stage of "
                  << curriculumFile.filename().string() << " or train with --no-curriculum.\n";
    else if (options.untilCurriculum)
        std::cout << "Training '" << setup.task.name << "' until the curriculum completes"
                  << (budget.unlimited ? std::string() : ", up to update " + std::to_string(budget.target) + " at most") << ".\n";
    else std::cout << "Training '" << setup.task.name << "' up to update " << budget.target << ".\n";
}

/** @brief Who reads the steps of a rollout, and what happens between two of them. */
RolloutReaders TrainingRun::Readers()
{
    return {setup, trainee, ledger, curriculum, observers, observed,
        [this] {
            if (control && environments.Count() > 1)
                WatchRequestedEnvironment(*control, setup, environments.Count(), observed, observers);
        },
        // Stop is latched. Publish only after all collected transitions have been optimized.
        [this] { (void)stopGate.Continue(); },
        [this](runtime::CurriculumDecision const& decision) {
            stageStarted = std::chrono::steady_clock::now();
            std::cout << "curriculum: " << decision.reason << std::endl;
        }};
}

/** @brief Plays a rollout. @return Whether an episode of it decided another stage, to apply after the update. */
bool TrainingRun::Collect(CollectionTimes& times)
{
    try
    {
        if (merged) return merged->Play(Readers(), times);
        PlayWithLearner(*stepped, Readers(), times);
        return false;
    }
    catch (std::exception const&)
    {
        // The learner is in the middle of a rollout: nothing is saved. The reason comes after, on the last line.
        std::cout << std::flush;
        std::cerr << "Update " << updates + 1 << " was not finished: "
                  << (published ? "the last checkpoint is the one of update " + std::to_string(*published)
                                : std::string("this run saved no checkpoint")) << ".\n";
        throw;
    }
}

/** @brief Plays a rollout and learns from it. @return The exit code of a training whose learner failed; nothing otherwise. */
std::optional<int> TrainingRun::CollectAndLearn(MadeUpdate& made)
{
    // A merged rollout is played at one stage, whatever its episodes decide; the other one goes on at the stage they reach.
    if (curriculum) made.stage = curriculum->ActiveStageName();
    auto const collectionStarted = std::chrono::steady_clock::now();
    made.stageDecided = Collect(made.times);
    auto const updateStarted = std::chrono::steady_clock::now();
    try
    {
        made.statistics = trainee.Update();
    }
    catch (std::exception const& failure)
    {
        return EndAfterFailedUpdate(trainee, setup.project, boundary, published, failure.what());
    }
    made.times.update = std::chrono::steady_clock::now() - updateStarted;
    made.times.collection = updateStarted - collectionStarted;
    if (merged) merged->Learned(made.statistics.updates, made.times.update);
    else if (curriculum) made.stage = curriculum->ActiveStageName();
    updates = made.statistics.updates;
    return std::nullopt;
}

/** @brief Counts the update for the curriculum, before its save: the common engine owns promotion and rehearsal. */
void TrainingRun::AdvanceCurriculum(bool stageDecided)
{
    std::size_t const active = curriculum->ActiveStage();
    runtime::CurriculumDecision const decision = curriculum->RecordUpdate(updates);
    if (!stageDecided && !decision.changed && curriculum->ActiveStage() == active) return;
    environments.ApplyStage(curriculum->ActiveStageName(), curriculum->StagePayload());
    AbandonEpisodes(trainee, ledger, environments);
    if (decision.changed) stageStarted = std::chrono::steady_clock::now();
    std::cout << "curriculum: " << decision.reason << " Active stage '"
              << curriculum->ActiveStageName() << "'." << std::endl;
}

/** @brief Closes the window of the rewards, and writes the update in the journal. */
void TrainingRun::WriteJournal(MadeUpdate& made)
{
    made.elapsed = SecondsSince(started);
    made.rewards = ledger.Summarize();
    runtime::UpdateRecord record{updates, made.elapsed, trainee.UpdateMetrics(made.statistics), made.rewards, {}, {}};
    record.stage = made.stage;
    if (options.teamEvery && updates % options.teamEvery == 0) record.team = trainee.TeamSample();
    AppendTimes(record.timing, made.times);
    if (merged) record.computers = merged->TakeNews();
    journal.WriteUpdate(record);
    for (runtime::ProbeRecord const& probes : trainee.UpdateProbes(updates)) journal.WriteProbes(probes);
}

/** @brief The line of an update. */
void TrainingRun::Print(MadeUpdate const& made) const
{
    std::cout << "update " << updates << (budget.unlimited ? std::string() : "/" + std::to_string(budget.target));
    if (setup.plan.Imitates())
    {
        std::cout << "  loss " << made.statistics.policyLoss;
        // Without episodes kept aside both are measured on those learned from: no second loss to read.
        if (!std::isnan(made.statistics.valueLoss))
            std::cout << "  on the episodes kept aside " << made.statistics.valueLoss;
        std::cout << "  agreement " << 100.0 * made.statistics.explainedVariance << " %" << std::endl;
    }
    else std::cout << "  episodes " << made.rewards.episodes << "  mean return "
              << made.rewards.episodeReturnMean << "  explained variance " << made.statistics.explainedVariance
              << std::endl;
}

/**
 * @brief Publishes the update when something asks for its checkpoint, and keeps it in the learning history when it is due.
 * @param due Campaigns to play on it: published with the generation, a stop leaves them to the next run.
 * @param stop A stop was asked.
 * @param last The training ends with this update, unless a campaign decides otherwise.
 */
void TrainingRun::PublishIfDue(std::vector<std::string> const& due, bool stop, bool last)
{
    // A run of one stage ends with the update that passed it, whether a checkpoint was due or not.
    bool const ends = stop || last || StagePassed();
    tools::Competition* const competition = environments.competition.get();
    bool const snapshotDue = competition && competition->Due(updates);
    if (snapshotDue) competition->Snapshot(updates, [this](fs::path const& path) { trainee.Save({}, path); });
    // Read at every update, saved or not: the generation a later failed update publishes.
    boundary = Boundary();
    if (snapshotDue || updates % budget.saveEvery == 0 || ends || !due.empty())
    {
        if (stop) stopGate.Saving();
        PublishBoundary(trainee, setup.project, boundary, due);
        if (competition) competition->Prune();
        published = updates;
        if (merged && !ends) merged->Saved();
    }
    else if (curriculum && (curriculum->Stage() != statusStage || curriculum->Completed() != statusCompleted))
    {
        // A stage reached between two checkpoints is named at once.
        WriteCurriculumStatus(setup.project, *boundary.curriculumStatus);
    }
    if (curriculum)
    {
        statusStage = curriculum->Stage();
        statusCompleted = curriculum->Completed();
    }
    if (runtime::SnapshotDue(history.every, updates)) SnapshotHistory(trainee, setup.project.Checkpoints(), boundary, history);
}

/**
 * @brief Makes one update, then what follows it, in this order: the journal, the checkpoint, the evaluations, the end.
 * @return The exit code of a training that ends at once. Nothing when it goes on, or is over (GoesOn).
 */
std::optional<int> TrainingRun::MakeUpdate()
{
    // No transition has been collected for the next update.
    if (!stopGate.Continue()) return Stop("");
    MadeUpdate made;
    if (std::optional<int> const failed = CollectAndLearn(made)) return failed;
    if (curriculum) AdvanceCurriculum(made.stageDecided);
    WriteJournal(made);
    (void)stopGate.Continue();
    Print(made);
    if (control)
    {
        if (auto const request = control->TakeWeights())
            control->Answer(ApplyWeights(*request, environments, ledger, journal, updates + 1));
    }
    bool const stop = stopGate.Stopping();
    bool const runOutOfTime = options.maxSeconds > 0.0 && made.elapsed >= options.maxSeconds;
    double const stageLimit = curriculum ? curriculum->MaximumSeconds() : 0.0;
    bool const stageOutOfTime = stageLimit > 0.0 && SecondsSince(stageStarted) >= stageLimit;
    bool const last = updates == budget.target || runOutOfTime || stageOutOfTime || CurriculumCompleted();
    std::vector<std::string> const due = DueCampaigns(setup.suites, updates, last);
    PublishIfDue(due, stop, last);
    // Stop may have arrived after the save decision but before a due campaign.
    if (stop || stopGate.Stopping()) return Stop(", checkpoint saved");
    std::size_t const stage = curriculum ? curriculum->Stage() : 0;
    if (!due.empty())
    {
        if (std::optional<int> const code = PlayCampaigns(due, false)) return code;
    }
    // The time of a stage no longer counts once a campaign has passed it.
    bool const stageChanged = curriculum && curriculum->Stage() != stage;
    ended = true;
    if (runOutOfTime || (stageOutOfTime && !stageChanged))
        std::cout << "Time budget of " << (runOutOfTime ? options.maxSeconds : stageLimit) << " s spent at update " << updates
                  << ", checkpoint saved." << std::endl;
    else if (CurriculumCompleted())
        std::cout << "The curriculum ended the training at update " << updates
                  << ", checkpoint saved." << std::endl;
    else ended = EndsWithStage();
    return std::nullopt;
}

/** @brief Gives the result of a campaign to the curriculum. @return Whether it promoted: another stage is learned from now on. */
bool TrainingRun::TellCurriculum(eval::EvaluationReport const& report, CampaignOutcome& outcome)
{
    std::vector<std::pair<std::string, double>> metrics;
    for (std::string const& name : eval::BuiltInMetrics()) metrics.emplace_back(name, report.Metric(name));
    for (eval::NamedValue const& aggregate : report.aggregates)
        metrics.emplace_back(aggregate.name, aggregate.value);
    std::size_t const active = curriculum->ActiveStage();
    runtime::CurriculumDecision const decision = curriculum->RecordEvaluation(report.suite, metrics, report.Passed());
    std::cout << "curriculum: " << decision.reason << std::endl;
    // The environments take the active stage before the state is published: after
    // a promotion, the new stage's schedule at this update; after the completion, the
    // final stage, which a rehearsal block may have left.
    if (decision.changed || curriculum->ActiveStage() != active)
    {
        environments.ApplyStage(curriculum->ActiveStageName(), curriculum->StagePayload());
        outcome.trainingStageChanged = true;
    }
    return decision.changed;
}

/**
 * @brief Evaluate the just-published generation with its own actor, environment state and weights,
 *        and report each result to the common curriculum engine.
 * @details The generation names the campaigns it still waits for: each one is struck off once
 * its results are recorded, in the publication of the curriculum state it changed, so that a
 * run interrupted at any point plays the others again and counts none twice.
 * @param due Suites to play (DueCampaigns, or CampaignsToResume).
 * @param resumed The campaigns of an interrupted run: it may have recorded a result already.
 * @return Whether the requested suite reached its goal, and whether a promotion changed the stage of the
 *         training environments (the caller then abandons the episodes in progress).
 */
CampaignOutcome TrainingRun::RunDueCampaigns(std::vector<std::string> due, bool resumed)
{
    auto const generation = runtime::VerifyPublication(setup.project);
    if (!generation || generation->update != updates)
        throw std::runtime_error("training campaign requires the complete publication of update " + std::to_string(updates));
    auto const file = setup.project.TrainingPolicy();
    CampaignOutcome outcome;
    std::string publishedState = generation->state;
    std::optional<CurriculumEvaluationContext> evaluationContext;
    if (curriculum)
    {
        evaluationContext = CurriculumEvaluationContext{
            curriculum->StageName(), curriculum->Payload(curriculum->Stage()), curriculum->Stage()};
    }
    for (eval::EvaluationSuite const& suite : setup.suites)
    {
        auto const waiting = std::find(due.begin(), due.end(), suite.name);
        if (waiting == due.end())
        {
            continue;
        }
        auto const actor = OpenActor(setup, file, generation->policyDigest);
        CampaignPlayers players{*actor, *observers};
        players.another = [&] { return CampaignSeat{OpenActor(setup, file, generation->policyDigest), {}}; };
        ProcessControl playing(control);
        // Asked for each suite: a stage applied after one may lose a computer.
        auto report = PlayWith(helpers ? helpers->Campaigns() : nullptr, {setup, suite, generation->state, generation->rewardWeights, evaluationContext},
            {file, generation->policyDigest, {}, {}}, players, options.threads.value_or(0), playing).report;
        report.policySha256 = generation->policyDigest;
        // The BEST keeps the training checkpoint published with the policy: networks and optimizers.
        eval::BestCandidate const candidate{file, setup.project.LatestCheckpoint(), generation->trainingDigest};
        // The BEST keeps the training state (a training resumes from it) and, apart, the stage
        // the campaign applied on top of it: a replay of the BEST plays what this campaign scored.
        std::optional<eval::CampaignStage> campaignStage;
        if (evaluationContext) campaignStage = eval::CampaignStage{evaluationContext->name, evaluationContext->payload};
        bool promoted = !suite.best.empty()
            && eval::OfferBest(setup.project.Checkpoints(), suite, updates, candidate, report, generation->state,
                generation->rewardWeights, campaignStage);
        if (resumed && !promoted && !suite.best.empty())
        {
            // Promoted just before the interruption: this campaign's own BEST does not rank above itself.
            auto const best = eval::ReadBest(setup.project.Checkpoints(), suite.name);
            promoted = best && best->update == updates && best->sha256 == generation->policyDigest;
        }
        if (!resumed || !CampaignJournaled(journal.Path(), suite.name, updates))
            journal.WriteEvaluation(ToRecord(updates, report, promoted));
        PrintCampaign(report, updates, promoted);
        // Every due suite observes the original evaluation context. The training state,
        // however, must include each completed campaign even if Stop interrupts a later one.
        bool const curriculumChanged = curriculum && TellCurriculum(report, outcome);
        // Once a campaign promotes, the others of this update are not played (below).
        if (curriculumChanged) due.clear();
        else due.erase(waiting);
        std::string const state = EncodeTrainingState(environments.TrainingStates(), curriculum, paused, environments.competition.get());
        if (state != publishedState)
        {
            // Reuse the published artifact bytes: a curriculum transition does not update weights.
            runtime::PublishGeneration(setup.project, updates, state, generation->rewardWeights,
                [&](fs::path const& learner, fs::path const& policy) {
                    fs::copy_file(setup.project.LatestCheckpoint(), learner);
                    fs::copy_file(file, policy);
                    if (artifacts::Sha256OfFile(learner) != generation->trainingDigest
                        || artifacts::Sha256OfFile(policy) != generation->policyDigest)
                    {
                        throw std::runtime_error("published artifacts changed during curriculum state publication");
                    }
                },
                due);
            publishedState = state;
            // The promotion is published: the status the Studio reads must name the new stage too.
            if (curriculum) WriteCurriculumStatus(setup.project, curriculum->StatusJson());
        }
        else runtime::SetPendingCampaigns(setup.project, due);
        outcome.goalReached = outcome.goalReached || (suite.name == options.untilPassed && report.GoalReached());
        // Every due campaign evaluated the stage captured before this loop. Once it
        // promotes, another suite must wait for a publication under the new payload.
        if (curriculumChanged) break;
    }
    return outcome;
}

/**
 * @brief Plays the campaigns due on the generation of this update.
 * @return The exit code of a training that ends with them: the goal of --until-passed is reached, or a stop
 *         interrupted one. Nothing when it goes on.
 */
std::optional<int> TrainingRun::PlayCampaigns(std::vector<std::string> const& due, bool resumed)
{
    std::size_t const stage = curriculum ? curriculum->Stage() : 0;
    CampaignOutcome outcome;
    try
    {
        outcome = RunDueCampaigns(due, resumed);
    }
    catch (RunStopped const&)
    {
        // The generation of this update was published before its campaigns; the one
        // stopped is not reported (a partial campaign is no score), the next run plays it.
        std::cout << "Stopped on request during the evaluation at update " << updates
                  << ", checkpoint saved." << std::endl;
        return StoppedExitCode(options, updates);
    }
    // The promotion gave the training environments their new stage after this update's
    // rollout: as after a stage change at an update, the next step starts an episode.
    if (outcome.trainingStageChanged) AbandonEpisodes(trainee, ledger, environments);
    if (curriculum && curriculum->Stage() != stage) stageStarted = std::chrono::steady_clock::now();
    if (!outcome.goalReached) return std::nullopt;
    std::cout << "Suite '" << options.untilPassed << "' passed at update " << updates << ", checkpoint saved."
              << std::endl;
    // The Studio has its buttons for what comes next.
    if (!control) PrintNextSteps(setup, options);
    return 0;
}

/** @brief Plays the campaigns of a former run that was interrupted between this checkpoint and its evaluations. @return As PlayCampaigns. */
std::optional<int> TrainingRun::FinishCampaigns(std::vector<std::string> const& pending)
{
    std::vector<std::string> const due = CampaignsToResume(setup.suites, pending);
    if (due.empty())
    {
        runtime::SetPendingCampaigns(setup.project, {});
        return std::nullopt;
    }
    std::cout << "Playing the evaluation of update " << updates << " that the former run did not finish." << std::endl;
    if (std::optional<int> const code = PlayCampaigns(due, true)) return code;
    ended = EndsWithStage();
    return std::nullopt;
}

/** @brief Whether the training ends because it passed its one stage: says so. */
bool TrainingRun::EndsWithStage() const
{
    if (!StagePassed()) return false;
    std::cout << "The selected curriculum stage passed at update " << updates << "." << std::endl;
    return true;
}

/** @brief Ends the training on the stop that was asked, its last update saved. @param saved What the line says of it. @return Its exit code. */
int TrainingRun::Stop(char const* saved)
{
    if (published != updates)
    {
        stopGate.Saving();
        Save();
    }
    std::cout << "Stopped on request at update " << updates << saved << "." << std::endl;
    return StoppedExitCode(options, updates);
}

/** @brief The last lines of a training that was not stopped. @return Its exit code. */
int TrainingRun::End() const
{
    if (!nothingLeft && setup.plan.Imitates()) PrintCopyScore(setup.project);
    // Not a failure: the run ended where it was told to.
    if (options.untilCurriculum && curriculum && !curriculum->Completed())
        std::cout << "The curriculum is not completed: it is at stage " << curriculum->Stage() + 1 << "/"
                  << curriculum->Stages() << " '" << curriculum->StageName() << "'.\n";
    if (!nothingLeft)
        std::cout << "Done. " << setup.project.LatestCheckpoint().string() << " resumes training, "
                  << setup.project.TrainingPolicy().string() << " is the policy.\n";
    if (!options.untilPassed.empty())
    {
        std::cout << "Suite '" << options.untilPassed << "' did not pass by update " << updates << ".\n";
        return NotPassedExitCode;
    }
    if (!control) PrintNextSteps(setup, options);
    return 0;
}

} // namespace ppokit::tools
