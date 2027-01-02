// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief ppokit-run on a project made of the reach environment DLL and the reach network
 *        DLL: it trains, resumes, plays, and calls the observers of network.json with the
 *        world state after every step. Several environments stepped together give the same
 *        run on any number of threads.
 */
#include "integration/ppokit_run/support.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "ppokit/artifacts/artifact.hpp"
#include "ppokit/editor/evaluation_replay.hpp"
#include "ppokit/runtime/run_log.hpp"

using namespace run_tests;

int main()
{
    fs::path const root = fs::temp_directory_path() / "ppokit_run_tests";
    std::error_code ignored;
    fs::remove_all(root, ignored);
    try
    {
        CliNumbersAreStrict();
        SingleAgentProbes(root);
        FlagsWithoutValueEndTheCommandLine();
        OptionsBelongToTheirCommands();
        ArtifactCheckLoadsTheFile(root);
        NotBuiltYet(root / "not_built");
        fs::path const project = MakeProject(root / "reach", 100.0);
        std::string const at = " --project \"" + project.string() + "\"";

        Outcome const usage = Run("trian" + at);
        Check(usage.code == 2 && Contains(usage.output, "unknown command 'trian'") && Contains(usage.output, "ppokit-run --help")
                && !Contains(usage.output, "ppokit-run eval"),
            "a usage error says what is wrong, not every option: " + usage.output);
        for (char const* const help : {"--help", "-h", "help"})
        {
            Outcome const shown = Run(help);
            Check(shown.code == 0 && Contains(shown.output, "start here when it does not learn")
                    && Contains(shown.output, "ppokit-run sweep")
                    && Contains(shown.output, "  play        run a policy and print what each episode returned\n"),
                std::string("the help, ") + help + ": " + shown.output);
        }

        for (char const* const command : {"train --help", "compare --help", "sweep -h"})
        {
            Outcome const shown = Run(command);
            Check(shown.code == 0 && Contains(shown.output, "start here when it does not learn"),
                std::string("the help after a command, ") + command + ": " + shown.output);
        }
        for (std::string const command : {"report", "rewards"})
        {
            Outcome const untrained = Run(command + at);
            Check(untrained.code == 1 && Contains(untrained.output, "has no training journal")
                    && Contains(untrained.output, "train it first"),
                command + " of an untrained project says to train it: " + untrained.output);
        }

        Outcome const absent = Run("train --resume --updates 1" + at);
        Check(absent.code == 1 && Contains(absent.output, "--resume requires")
                && !fs::exists(project / "checkpoints/latest.ppokit"),
            "explicit resume cannot create a random learner");
        Check(Run("train --fresh --resume" + at).code == 2, "contradictory training modes are refused");
        Check(Run("play --fresh" + at).code == 2, "training mode is refused for inference");

        Outcome const trained = Run("train --updates 3 --fresh" + at);
        Check(trained.code == 0 && Contains(trained.output, "update 3/3"), "ppokit-run trains: " + trained.output);
        Check(ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates == 3,
            "the training checkpoint holds 3 updates");
        ppokit::runtime::RunLog const log = ppokit::runtime::LoadRunLog(project / "checkpoints" / "metrics.jsonl");
        Check(log.updates.size() == 3 && log.header.channels.size() == 3,
            "the journal has the updates and the task's channels");

        Outcome const resumed = Run("train --resume --updates 1" + at);
        Check(resumed.code == 0 && Contains(resumed.output, "Resuming from") && Contains(resumed.output, "update 4/4"),
            "a second session resumes: " + resumed.output);
        Outcome const mistyped = Run("compare" + at + at + " --suite nope");
        Check(mistyped.code == 1 && Contains(mistyped.output, "no evaluation suite named 'nope'")
                && Contains(mistyped.output, "The project has none"),
            "compare says which suites exist when the name is wrong: " + mistyped.output);
        auto const continuedLog = ppokit::runtime::LoadRunLog(project / "checkpoints/metrics.jsonl");
        auto const& currentRewards = continuedLog.updates.back().rewards;
        for (std::size_t i = 0; i < currentRewards.channels.size(); ++i)
        {
            auto const& channel = currentRewards.channels[i];
            double const expected = log.updates.back().rewards.channels[i].cumulative
                + channel.weightedStepMean * static_cast<double>(currentRewards.steps);
            Check(std::abs(channel.cumulative - expected) < 1e-9, "the CLI continues each weighted channel total after resume");
        }

        Outcome const reported = Run("report" + at);
        fs::path const report = project / "checkpoints" / "report.html";
        // Read whole and closed at once: on Windows an open stream would hold the file that the
        // checks below replace.
        std::string const html = ReadText(report);
        Check(reported.code == 0 && Contains(reported.output, report.string()) && Contains(html, "reach_run")
                && Contains(html, "id=\"verdict\"") && Contains(html, "id=\"curves\""),
            "report writes the HTML page next to the journal and prints its path: " + reported.output);
        fs::path const named = root / "named-report.html";
        Outcome const again = Run("report --output \"" + named.string() + "\"" + at);
        Check(again.code == 0 && ReadText(named) == html,
            "the same journal gives the same report at the --output path");
        Check(Run("report").code == 2, "report without a project or a journal is a usage error");
        // The report goes through the atomic writer: a page that cannot take its place (a
        // folder holds its name) fails and leaves no temporary file; a file named like its
        // backup is the user's and stays.
        fs::path const blocked = root / "blocked-report.html";
        fs::create_directories(blocked / "inside");
        std::ofstream(named.string() + ".bak", std::ios::binary) << "the user's copy";
        Outcome const refusedReport = Run("report --output \"" + blocked.string() + "\"" + at);
        Outcome const rewritten = Run("report --output \"" + named.string() + "\"" + at);
        std::vector<std::string> reportFiles;
        for (fs::directory_entry const& entry : fs::directory_iterator(root))
        {
            std::string const name = entry.path().filename().string();
            if (name.find("report.html") != std::string::npos) reportFiles.push_back(name);
        }
        std::sort(reportFiles.begin(), reportFiles.end());
        std::string listed;
        for (std::string const& name : reportFiles) listed += name + " ";
        Check(refusedReport.code == 1 && fs::is_directory(blocked / "inside") && rewritten.code == 0
                && reportFiles
                    == std::vector<std::string>({"blocked-report.html", "named-report.html", "named-report.html.bak"})
                && ReadText(named.string() + ".bak") == "the user's copy",
            "a report that cannot be written leaves no temporary, and a file named like a backup is kept: exit "
                + std::to_string(refusedReport.code) + " then " + std::to_string(rewritten.code) + ", files "
                + listed + ": " + refusedReport.output + rewritten.output);

        ModelRoles(project, at);
        Outcome const played = Run("play --episodes 2" + at);
        Check(played.code == 0 && Contains(played.output, "episode 2:") && !Contains(played.output, "stopped"),
            "play runs the policy and the observer sees what it expects: " + played.output);

        // A paused, real-time play must accept Stop before even the first episode ends.
        ppokit::ipc::Supervisor supervisor;
        auto child = std::async(std::launch::async, [&] {
            return Run("play --episodes 1 --realtime --step-seconds 0.1 --control " + supervisor.Endpoint() + at);
        });
        Check(supervisor.Request(ppokit::ipc::Command::Pause), "pause can be queued before HELLO");
        bool const paused = PollUntil(supervisor, [&] { return supervisor.LastState() == ppokit::ipc::State::Paused; });
        Check(paused, "the child confirms pause at a simulation boundary");
        supervisor.Request(ppokit::ipc::Command::Stop);
        Check(PollUntil(supervisor, [&] { return child.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }),
            "stop during pause exits at the next safe point");
        auto const stopped = child.get();
        Check(stopped.code == 0 && Contains(stopped.output, "Stopped on request at a simulation step")
            && !Contains(stopped.output, "episode 1:"), "a partial episode is never reported: " + stopped.output);

        // The observer receives the world: with a tiny limit, the target position exceeds it.
        fs::path const strict = MakeProject(root / "strict", 1.0e-6);
        fs::copy(project / "checkpoints", strict / "checkpoints", fs::copy_options::recursive);
        Outcome const watched = Run("play --episodes 1 --project \"" + strict.string() + "\"");
        Check(watched.code == 0 && Contains(watched.output, "observer 'watch' stopped")
                && Contains(watched.output, "above the limit"),
            "the observer is called with the world and switched off when it fails: " + watched.output);

        DecisionBootstrap(root);
        SweepAndRewards(root);
        CopiesResolveLinks(root);
        CopiesStayInside(root);
        ExportHeader(root);
        ExportPackagedBest(root);
        Tune(root);
        CopiesLeaveOutRunsAndBuildTrees(root);
        CompletedCurriculaAreScored(root);
        SearchesPlayTheEvaluationsACurriculumWaitsFor(root);
        SearchesTrainTheLastStageToTheirBudget(root);
        SweepsRecordedWithASeedAreCompleted(root);
        CompletionDuringARehearsal(root);
        ShortRunsCountAsFailed(root);
        SweepsReadTheReachedUpdateOfAnyNetwork(root);
        CopiesKeepWhatProjectJsonNames(root);
        CopiesSkipLinksToNothing(root);
        CompanionsAreCopiedToo(root);
        RefusedSearchKeepsTheFormer(root);
        InfrastructureFailuresStopTheSearch(root);
        SearchesHoldTheirFolder(root);
        Evaluations(root);
        EvaluateEveryNeedsASuiteDuringTraining(root);
        CurriculumEndsTraining(root);
        CurriculumIsOptional(root);
        BestFollowsTheCurriculumStage(root);
        CurriculumProgressSurvivesAPause(root);
        NoCurriculumOptionKeepsTheProgress(root);
        ChangedCurriculumRestartsAtTheStageReached(root);
        CompletedCurriculumSaysNothingIsLeft(root);
        StageWaitingForAnEvaluationThatNeverRuns(root);
        UpdateLimitWithUntilCurriculum(root);
        OneStageRunSavesTheStagePassed(root);
        BestOfTheProjectForASuiteWithoutOne(root);
        BestOfAFormerSuiteIsSaidAtTheStart(root);
        RefusedFreshRunKeepsTheFormerRun(root);
        CampaignEndsTraining(root);
        RunState(root);
        FreshAfterSuiteEdits(root);
        ConcurrentWriters(root);
        RefusalsTheStudioExplains(root);
        XrayCommandIsTheOneOfTheProject(root);
        Contracts(root);
        ActionKindChange(root);
        Team(root);
        TeamCurriculumChangesTheTeam(root);
        PlayAndEvalAtAStage(root);
        EvaluationReplay(root);
        InterruptedRecordingKeepsTheFormer(root);
        CopiesATeacher(root);
        ImprovesACopy(root);
        OneEnvironmentIsUnchanged(root);
        SeveralEnvironmentsThreads(root);
        SeveralEnvironmentsResume(root);
        ResumesDrawNewEpisodes(root);
        InterruptedSaveIsFinishedByReaders(root);
        UnreadableJournalIsKept(root);
        LeftoversOfKilledRunsAreRemoved(root);
        PendingCampaignsOfAGeneration(root);
        SeveralEnvironmentsFailure(root);
        SeveralEnvironmentsCurriculum(root);
        SeveralEnvironmentsObservers(root);
        WorldTooLargeForTheLiveView(root);
        SeveralEnvironmentsTakeTurns(root);
        SeveralEnvironmentsStop(root);
#ifndef _WIN32
        SignalStopsTrainingWithASave(root);
        SignalEndsAPause(root);
        SecondSignalEndsTheRun(root);
        SignalStopsACampaignAndIsNoSuccess(root);
        SignalEndsASharedEvaluation(root);
        SignalEndsARecordingWithoutLeftovers(root);
        InterruptedCampaignIsPlayedByTheResume(root);
        StoppedUpdateKeepsItsCampaign(root);
        StoppedCollectionLeavesItsCampaign(root);
        CurriculumStatusFollowsTheRun(root);
        SignalEndsABenchWithoutLeftovers(root);
        SearchesCopyOneSnapshot(root);
#endif
        FailedUpdateSavesTheLastGoodState(root);
        FailedTeamUpdateSavesTheLastGoodState(root);
        FailedUpdatePublishesTheLastUpdate(root);
        FailedEpisodesNameTheLastCheckpoint(root);
        ResumeTakesTheMissedSnapshot(root);
        FailedTeamUpdatePublishesTheLastUpdate(root);
        HistoryAndTimeline(root);
        TimelineWaitsForTheTraining(root);
        TeamHistoryAndTimeline(root);
        DecisionXray(root);
        TeamOnSeveralEnvironments(root);
        MemoryOnSeveralEnvironments(root);
        XrayOfANetworkWithMemory(root);
        TeamMemoryOnSeveralEnvironments(root);
        SeparateManifestRuns(root);
        Bench(root);
        CampaignThreadsChangeNothing(root);
        UpdateThreadsChangeNothing(root);
        LibrariesSeeTheirCallOrder(root);
        DynamicRange(root);

        fs::remove(project / "project.json");
        Outcome const missing = Run("play" + at);
        Check(missing.code == 1 && Contains(missing.output, "not a PPOStudio project"), "a folder without project.json");
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        ++failures;
    }
    fs::remove_all(root, ignored);
    if (failures != 0)
    {
        std::cerr << failures << " ppokit-run check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "ppokit-run tests passed\n";
    return EXIT_SUCCESS;
}
