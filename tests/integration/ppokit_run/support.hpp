// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief What the tests of `ppokit-run` share: the projects they write, the program they start, what it left.
 * @details One file per subject beside this one; ppokit_run_tests.cpp plays them in order, as one program.
 */
#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "ppokit/ipc/control.hpp"

namespace run_tests {

namespace fs = std::filesystem;
using Json = nlohmann::ordered_json;

/** @brief Checks that failed, over all the files. */
extern int failures;

void Check(bool condition, std::string const& description);

bool Contains(std::string const& text, std::string const& part);

Json ReadJson(fs::path const& path);

void WriteJson(fs::path const& path, Json const& json);

/** @brief Read every byte after an artifact's JSON header, including its original line endings. */
std::string CheckpointBody(fs::path const& path);

/** @brief Output and exit code of a command. */
struct Outcome final
{
    int code = -1;
    std::string output;
};

/** @brief Runner under test; an override lets qualification use a non-conflicting output path. */
std::string Runner();

Outcome RunProgram(std::string const& program, std::string const& arguments);

Outcome Run(std::string const& arguments);

/** @brief Pump the supervisor with a deadline while the real runner is executing in another process. */
template<class Done>
bool PollUntil(ppokit::ipc::Supervisor& supervisor, Done done, std::chrono::seconds timeout = std::chrono::seconds(6))
{
    auto const end = std::chrono::steady_clock::now() + timeout;
    do
    {
        supervisor.Tick();
        if (done()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    } while (std::chrono::steady_clock::now() < end);
    return false;
}

/**
 * @brief The reach project for ppokit-run: task.json with a world (agent and target
 *        positions), network.json with a "bounded" observer on the world, and project.json
 *        naming the two libraries.
 */
fs::path MakeProject(fs::path const& folder, double observerLimit);

/**
 * @brief An evaluation suite of the project, run during training every `every` updates.
 * @param goal Condition on reached.rate for the training to be finished; empty for none.
 * @param ranksBest Whether the suite declares "best": a project keeps one BEST, so one suite ranks it.
 */
void WriteSuite(fs::path const& project, std::string const& name, std::string const& gate, std::size_t every,
    std::string const& goal = {}, bool ranksBest = true);

/** @brief Attach a canonical common curriculum to a generated integration-test project. */
void WriteCurriculum(fs::path const& project, Json const& stages);

/** @brief Rewrites only the "curriculumEnabled" key of a project.json, as the studio's switch does. */
void SwitchCurriculum(fs::path const& project, bool enabled);

/** @brief The published training state of a project: the envelope ppokit-run wrote with its last generation. */
Json PublishedState(fs::path const& project);

/** @brief The curriculum progress inside a published training state. */
Json PublishedCurriculum(fs::path const& project);

void WriteText(fs::path const& path, std::string const& text);

/** @brief SHA-256 of every file under `folder`, by path relative to it. */
std::map<std::string, std::string> Fingerprint(fs::path const& folder);

/** @brief The archives of former runs (checkpoints/archive/run-*). */
std::vector<fs::path> Archives(fs::path const& project);

/**
 * @brief The team_line project: three agent rows, two agents present (one leaves during
 *        each episode), its networks only in the team DLL (no network.json), one suite.
 * @param maximumAgents task.json "agents" max (3 matches the DLLs).
 */
fs::path MakeTeamProject(fs::path const& folder, std::size_t maximumAgents);

/** @brief A stage of the team_line curriculum: `present` agents at the start of its episodes. */
Json TeamStage(std::string const& name, std::size_t present, Json const& promotion);

/** @brief The reach project of MakeProject, collecting from `environments` environments of `library`. */
fs::path MakeEnvironmentsProject(fs::path const& folder, std::size_t environments,
    std::string const& library = PPOKIT_REACH_ENVIRONMENT);

/** @brief A checkpoint without what differs from one run to the next: the creation time of its header. */
std::string CheckpointWithoutDate(fs::path const& path);

/** @brief The events of a run journal without their wall-clock measures (elapsed_s, timing). */
std::vector<std::string> JournalEvents(fs::path const& project);

/**
 * @brief Whether two training runs produced the same thing: learner and policy (weights,
 *        optimizers, generator, update count), published state and reward weights, journal.
 */
bool SameRun(fs::path const& first, fs::path const& second);

/** @brief The evaluation events of a journal, as "suite@update", in order. */
std::vector<std::string> JournaledCampaigns(fs::path const& project);

/** @brief The updates journaled so far by a run in progress (0 before its journal exists). */
std::size_t JournaledUpdates(fs::path const& project);

std::string ReadText(fs::path const& path);

/** @brief The lines of an output, in order. */
std::vector<std::string> Lines(std::string const& output);

/** @brief The team_line task with a centralized critic, trained by the PPOKit graph networks (MAPPO). */
fs::path MakeTeamGraphProject(fs::path const& folder, std::size_t environments);

/** @brief The updates of the snapshots history/index.json lists. */
std::vector<std::uint64_t> HistoryUpdates(fs::path const& project);

/**
 * @brief The reach project with a memory (gru block) after the trunk of the actor and of the
 *        critic, trained through sequences of 8 steps on `environments` environments.
 */
fs::path MakeMemoryProject(fs::path const& folder, std::size_t environments);

/** @brief Environments and steps of a rollout of the recording networks, and the end code of a terminated step (step_end.h). */
inline constexpr std::uint32_t RecordedEnvironments = 3;

inline constexpr std::uint32_t RecordedRolloutSteps = 12;

/** @brief Files of a folder with their contents, to check that a command left it as it was. */
std::map<std::string, std::string> Snapshot(fs::path const& folder);

// command_line.cpp
void CliNumbersAreStrict();
void FlagsWithoutValueEndTheCommandLine();
void OptionsBelongToTheirCommands();
void NotBuiltYet(fs::path const& root);
void ActionKindChange(fs::path const& root);
void Contracts(fs::path const& root);
void RefusalsTheStudioExplains(fs::path const& root);
void SeparateManifestRuns(fs::path const& root);
void ModelRoles(fs::path const& project, std::string const& at);
void ArtifactCheckLoadsTheFile(fs::path const& root);
void ExportHeader(fs::path const& root);
void ExportPackagedBest(fs::path const& root);

// curriculum.cpp
void DecisionBootstrap(fs::path const& root);
void CurriculumEndsTraining(fs::path const& root);
void CurriculumIsOptional(fs::path const& root);
void BestFollowsTheCurriculumStage(fs::path const& root);
void CurriculumProgressSurvivesAPause(fs::path const& root);
void NoCurriculumOptionKeepsTheProgress(fs::path const& root);
void ChangedCurriculumRestartsAtTheStageReached(fs::path const& root);
void CompletedCurriculumSaysNothingIsLeft(fs::path const& root);
void StageWaitingForAnEvaluationThatNeverRuns(fs::path const& root);
void UpdateLimitWithUntilCurriculum(fs::path const& root);
void OneStageRunSavesTheStagePassed(fs::path const& root);
void TeamCurriculumChangesTheTeam(fs::path const& root);
void PlayAndEvalAtAStage(fs::path const& root);
void CompletionDuringARehearsal(fs::path const& root);

// dynamic_range.cpp
void DynamicRange(fs::path const& root);

// run_state.cpp
void BestOfTheProjectForASuiteWithoutOne(fs::path const& root);
void BestOfAFormerSuiteIsSaidAtTheStart(fs::path const& root);
void RefusedFreshRunKeepsTheFormerRun(fs::path const& root);
void CampaignEndsTraining(fs::path const& root);
void Evaluations(fs::path const& root);
void EvaluateEveryNeedsASuiteDuringTraining(fs::path const& root);
void ConcurrentWriters(fs::path const& root);
void RunState(fs::path const& root);
void FreshAfterSuiteEdits(fs::path const& root);
void InterruptedSaveIsFinishedByReaders(fs::path const& root);
void UnreadableJournalIsKept(fs::path const& root);
void LeftoversOfKilledRunsAreRemoved(fs::path const& root);
void PendingCampaignsOfAGeneration(fs::path const& root);
void FailedUpdateSavesTheLastGoodState(fs::path const& root);
void FailedTeamUpdateSavesTheLastGoodState(fs::path const& root);
void FailedUpdatePublishesTheLastUpdate(fs::path const& root);
void FailedEpisodesNameTheLastCheckpoint(fs::path const& root);
void ResumeTakesTheMissedSnapshot(fs::path const& root);
void FailedTeamUpdatePublishesTheLastUpdate(fs::path const& root);

// environments.cpp
void Team(fs::path const& root);
void SeveralEnvironmentsThreads(fs::path const& root);
void OneEnvironmentIsUnchanged(fs::path const& root);
void SeveralEnvironmentsResume(fs::path const& root);
void ResumesDrawNewEpisodes(fs::path const& root);
void SeveralEnvironmentsFailure(fs::path const& root);
void SeveralEnvironmentsCurriculum(fs::path const& root);
void SeveralEnvironmentsObservers(fs::path const& root);
void WorldTooLargeForTheLiveView(fs::path const& root);
void SeveralEnvironmentsTakeTurns(fs::path const& root);
void SeveralEnvironmentsStop(fs::path const& root);
void TeamOnSeveralEnvironments(fs::path const& root);
void TeamMemoryOnSeveralEnvironments(fs::path const& root);
void MemoryOnSeveralEnvironments(fs::path const& root);
void LibrariesSeeTheirCallOrder(fs::path const& root);
void UpdateThreadsChangeNothing(fs::path const& root);
void CampaignThreadsChangeNothing(fs::path const& root);

// signals.cpp
#ifndef _WIN32
void SearchesCopyOneSnapshot(fs::path const& root);
void SignalStopsTrainingWithASave(fs::path const& root);
void SignalEndsAPause(fs::path const& root);
void SecondSignalEndsTheRun(fs::path const& root);
void SignalEndsABenchWithoutLeftovers(fs::path const& root);
void SignalStopsACampaignAndIsNoSuccess(fs::path const& root);
void SignalEndsASharedEvaluation(fs::path const& root);
void SignalEndsARecordingWithoutLeftovers(fs::path const& root);
void InterruptedCampaignIsPlayedByTheResume(fs::path const& root);
void StoppedUpdateKeepsItsCampaign(fs::path const& root);
void StoppedCollectionLeavesItsCampaign(fs::path const& root);
void CurriculumStatusFollowsTheRun(fs::path const& root);
#endif

// inspection.cpp
void EvaluationReplay(fs::path const& root);
void InterruptedRecordingKeepsTheFormer(fs::path const& root);
void SingleAgentProbes(fs::path const& root);
void XrayCommandIsTheOneOfTheProject(fs::path const& root);
void HistoryAndTimeline(fs::path const& root);
void TimelineWaitsForTheTraining(fs::path const& root);
void TeamHistoryAndTimeline(fs::path const& root);
void DecisionXray(fs::path const& root);
void XrayOfANetworkWithMemory(fs::path const& root);

// searches.cpp
void ImprovesACopy(fs::path const& root);
void CopiesATeacher(fs::path const& root);
void Bench(fs::path const& root);
void SweepAndRewards(fs::path const& root);
void CopiesResolveLinks(fs::path const& root);
void CopiesStayInside(fs::path const& root);
void Tune(fs::path const& root);
void CopiesLeaveOutRunsAndBuildTrees(fs::path const& root);
void CompletedCurriculaAreScored(fs::path const& root);
void SearchesPlayTheEvaluationsACurriculumWaitsFor(fs::path const& root);
void SearchesTrainTheLastStageToTheirBudget(fs::path const& root);
void SweepsRecordedWithASeedAreCompleted(fs::path const& root);
void ShortRunsCountAsFailed(fs::path const& root);
void SearchesHoldTheirFolder(fs::path const& root);
void SweepsReadTheReachedUpdateOfAnyNetwork(fs::path const& root);
void CopiesKeepWhatProjectJsonNames(fs::path const& root);
void CompanionsAreCopiedToo(fs::path const& root);
void CopiesSkipLinksToNothing(fs::path const& root);
void RefusedSearchKeepsTheFormer(fs::path const& root);
void InfrastructureFailuresStopTheSearch(fs::path const& root);

} // namespace run_tests
