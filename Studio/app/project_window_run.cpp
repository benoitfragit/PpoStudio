// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The program that runs for a project: followed, steered, stopped, and how it ended.
 */
#include "project_window.hpp"

#include "evaluation_view.hpp"
#include "launch_settings.hpp"
#include "project_window_parts.hpp"
#include "scenario_view.hpp"
#include "time_machine_view.hpp"
#include "train_settings_view.hpp"
#include "training_dashboard_view.hpp"

#include "ppokit/editor/computers_session.hpp"
#include "ppokit/editor/curriculum_document.hpp"
#include "ppokit/editor/program_failure.hpp"
#include "ppokit/editor/run_health.hpp"
#include "ppokit/editor/task_rewards.hpp"
#include "ppokit/editor/train_start.hpp"
#include "ppokit/editor/trained_agents.hpp"
#include "ppokit/ipc/control.hpp"
#include "ppokit/runtime/run_log.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/project.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace ppokit::studio {
namespace {

/** @brief Exit code of ppokit-run eval when a suite is not passed (Tools/run/campaign_report.hpp). */
constexpr int NotPassedExitCode = 3;
constexpr char TimelineCommandWord[] = " timeline ";

/** @brief Whether the training that ends saved its agent: one that had nothing left to train leaves the file as it was `before`. */
bool Saved(std::filesystem::path const& checkpoint, std::optional<std::filesystem::file_time_type> const& before)
{
    std::error_code error;
    auto const written = std::filesystem::last_write_time(checkpoint, error);
    return !error && (!before || written != *before);
}

} // namespace

void ProjectWindow::ReadProgramLine(std::string line)
{
    loadedModel_.Read(line);
    // ppokit-run announces the training once its checkpoint holds the weights it was given.
    if (weightsGiven_ && line.rfind("Training '", 0) == 0)
    {
        weightsGiven_ = false;
        editor::RewardWeightsTaken(project_);
    }
    // Nothing moves until somebody answers on the other computer: said under the bar, not only in the Console.
    if (editor::AwaitsPermission(line)) Report(line, false);
    else if (editor::AwaitsPermission(status_)) Report(std::string(Verb(*running_)) + ".", false);
    console_.Add(std::move(line));
}

bool ProjectWindow::Running() noexcept
{
    return process_.Running();
}

void ProjectWindow::StartOverOnlyOnce()
{
    if (launchSettings_.start == LaunchSettings::Start::Fresh && Saved(project_.LatestCheckpoint(), checkpointBefore_))
    {
        launchSettings_.start = LaunchSettings::Start::Project;
    }
}

bool ProjectWindow::ReadyToClose()
{
    Poll();
    if (!process_.Running())
    {
        viewer_.RequestStop();
        return !viewer_.Running();
    }
    if (!stopRequested_)
    {
        RequestStop();
    }
    return false;
}

void ProjectWindow::RequestStop()
{
    if (!process_.Running())
    {
        // The training may have ended since the last Poll, which would then start the game of the demo.
        playAfterTraining_ = false;
        return;
    }
    if (stopRequested_) return;
    if (!control_)
    {
        // A program the studio does not supervise cannot be asked to save: it is ended.
        Kill();
        return;
    }
    control_->Request(ipc::Command::Stop);
    stopRequested_ = true;
    userStopped_ = true;
    stopAt_ = std::chrono::steady_clock::now();
    savingAt_.reset();
    if (viewerForRun_) viewer_.RequestStop();
    Report(running_ == schema::ProjectCommand::Train
        ? "Stop requested: waiting for a complete update and checkpoint."
        : "Stop requested: closing inference/evaluation and its viewer.", false);
}

void ProjectWindow::Kill()
{
    userStopped_ = userStopped_ || process_.Running();
    playAfterTraining_ = false;
    if (viewerForRun_) viewer_.RequestStop();
    process_.Kill();
    Poll();
}

void ProjectWindow::WatchEnvironment(std::uint32_t environment) noexcept
{
    if (ChoosesWatchedEnvironment() && environment < runEnvironments_)
    {
        watchedEnvironment_ = environment;
    }
}

bool ProjectWindow::ChoosesWatchedEnvironment() const noexcept
{
    return running_ == schema::ProjectCommand::Train && control_ && runEnvironments_ > 1 && runObserved_;
}

bool ProjectWindow::HasObservers() const
{
    if (!task_)
    {
        return false;
    }
    try
    {
        return !schema::LoadBlockGraph(project_.Network(), *task_).observers.empty();
    }
    catch (std::exception const&)
    {
        // A network that does not load starts no training: nothing to watch.
        return false;
    }
}

void ProjectWindow::SendWatchedEnvironment()
{
    if (!ChoosesWatchedEnvironment() || watchedEnvironment_ == requestedEnvironment_ || !control_->Connected())
    {
        return;
    }
    // Refused while another command is pending: asked again at the next poll.
    if (control_->Observe(watchedEnvironment_))
    {
        requestedEnvironment_ = watchedEnvironment_;
    }
}

void ProjectWindow::Poll()
{
    SendWatchedEnvironment();
    if (control_) control_->Tick();
    viewer_.Tick();
    PollViewerOutput();
    PollRewardProbe();
    environmentCheck_.Poll();
    scenario_->PollStageCheck();
    if (dashboard_)
    {
        dashboard_->PollReport();
        if (std::optional<ReportNotice> const notice = dashboard_->TakeReportNotice()) Report(notice->text, notice->problem);
        dashboard_->PollElsewhere();
    }
    viewer_.Release();
    StartPendingReplayViewer();
    if (livePending_ && !viewer_.Running())
    {
        livePending_ = false;
        if (running_) OpenViewer(true);
    }
    StopUnwatchedPlay();
    // "improve" puts the files back when it is stopped: it is given the time to.
    auto const timeout = running_ == schema::ProjectCommand::Train || improving_
        ? std::chrono::seconds(launchSettings_.stopTimeoutSeconds) : InteractiveStopTimeout;
    if (stopRequested_ && control_ && control_->LastState() == ipc::State::Saving && !savingAt_)
    {
        // A save is forward progress, not a hung stop. Give this bounded phase its
        // own deadline so a large durable checkpoint is not killed at the old edge.
        savingAt_ = std::chrono::steady_clock::now();
    }
    auto const stopPhaseStarted = savingAt_.value_or(stopAt_);
    if (stopRequested_ && process_.Running()
        && std::chrono::steady_clock::now() - stopPhaseStarted >= timeout)
    {
        escalated_ = true;
        process_.Kill();
    }
    for (std::string& line : process_.TakeLines()) ReadProgramLine(std::move(line));
    console_.Trim();
    if (running_ && !process_.Running())
    {
        int const code = process_.ExitCode().value_or(-1);
        for (std::string& line : process_.TakeLines()) ReadProgramLine(std::move(line));
        console_.Add("< exit code " + std::to_string(code));
        if (*running_ == schema::ProjectCommand::Train) StartOverOnlyOnce();
        std::string const what = timelineRunning_ ? "The timeline build"
            : (recordingTeacher_ ? "The recording of the teacher" : improving_ ? "The preparation of the training" : trialRunning_ ? "The trial" : tuneRunning_ ? "The search of settings" : *running_ == schema::ProjectCommand::Inference ? "Play" : schema::CommandName(*running_));
        ReportEnd(what, code);
        if (escalated_) Report(what + " exceeded its stop timeout and was terminated.", true);
        playWatched_ = false;
        gameClosed_.clear();
        // The demo goes on with its best agent, in the player already open.
        bool const play = std::exchange(playAfterTraining_, false) && *running_ == schema::ProjectCommand::Train
            && code == 0 && !userStopped_ && HasBest();
        if (viewerForRun_ && !play) viewer_.RequestStop();
        viewerForRun_ = play && viewerForRun_ && viewer_.Running();
        dashboard_->SetSupervisor(nullptr);
        control_.reset();
        if (*running_ == schema::ProjectCommand::Train) dashboard_->TrainingEnded();
        // The user went to another page, or there is no replay: nothing opens by itself any more.
        if (std::exchange(recordingReplay_, false)
            && (section_ != Section::Evaluation || userStopped_ || (code != 0 && code != NotPassedExitCode)))
            episodeToWatch_.reset();
        if (std::exchange(recordingXray_, false)) dashboard_->XrayRecorded();
        if (std::exchange(recordingTeacher_, false)) recordings_.ReadSoon();
        if (std::exchange(improving_, false) && code == 0)
        {
            // training.json is another one, and its training a new one.
            if (training_) training_->Revert();
            launchSettings_.start = LaunchSettings::Start::Fresh;
        }
        if (evaluation_ && *running_ != schema::ProjectCommand::Inference && !timelineRunning_ && !tuneRunning_)
        {
            dashboard_->Refresh();
            evaluation_->RefreshResults();
        }
        // A search just wrote its summary: the Training page reads it again.
        if (tuneRunning_ && training_ && training_->Tune() != nullptr) training_->Tune()->Refresh();
        if (trialRunning_ && training_ && training_->Trial() != nullptr) training_->Trial()->Refresh();
        tuneRunning_ = false;
        trialRunning_ = false;
        // A training may have kept snapshots, a timeline has new scores: the Time machine reads again.
        timeMachine_->Refresh();
        timelineRunning_ = false;
        running_.reset();
        stopRequested_ = false;
        savingAt_.reset();
        // The run that just ended may have written a checkpoint, and the last status of its curriculum.
        trainStartReadAt_.reset();
        curriculumReadAt_.reset();
        if (play)
        {
            Section const shown = section_;
            // Where a new demo was put is still said while its best agent plays.
            if (Launch(schema::ProjectCommand::Inference)) Report("It learned! The best agent plays." + demoPlace_, false);
            else if (viewerForRun_) viewer_.RequestStop();
            demoPlace_.clear();
            section_ = shown;
        }
    }
    ApplyEditingPolicy();
}

std::string ProjectWindow::GoalReached() const
{
    // ppokit-run says it on a line of its own: "Suite 'x' passed at update 45, checkpoint saved."
    constexpr std::string_view Marker = "' passed at update ";
    for (std::string const& line : ConsoleSince(" train "))
    {
        std::size_t const found = line.find(Marker);
        if (line.rfind("Suite '", 0) != 0 || found == std::string::npos) continue;
        std::size_t const start = found + Marker.size();
        return line.substr(start, line.find_first_not_of("0123456789", start) - start);
    }
    return {};
}

std::string ProjectWindow::CurriculumCompletedAt() const
{
    // ppokit-run says it on a line of its own: "The curriculum ended the training at update 53, checkpoint saved."
    constexpr std::string_view Start = "The curriculum ended the training at update ";
    for (std::string const& line : ConsoleSince(" train "))
    {
        if (line.rfind(Start, 0) != 0) continue;
        return line.substr(Start.size(), line.find_first_not_of("0123456789", Start.size()) - Start.size());
    }
    return {};
}

editor::RunGoal ProjectWindow::GoalOfRun() const
{
    return {goalSuite_ ? *goalSuite_ : editor::TrainGoalOf(NextArguments(schema::ProjectCommand::Train)),
        project_.RunsCommonCurriculum() && scenario_->SavedCurriculum().kind == editor::CurriculumResume::Kind::Completed};
}

std::string ProjectWindow::TrainingEndText(std::string const& what, bool goalMissed)
{
    std::string const goal = GoalReached();
    if (!goal.empty())
    {
        return "Goal reached at update " + goal + ". Press Play to watch it.";
    }
    std::string const withoutGoal = droppedGoal_.empty() ? std::string()
        : " Test '" + droppedGoal_ + "' no longer runs during training, so it did not stop it.";
    std::optional<editor::TrainCheckpoint> const checkpoint = editor::ReadTrainCheckpoint(project_.LatestCheckpoint());
    // The journal of the run that just ended holds its last tests: how far they were is said with the end.
    std::string shortfall;
    if (TrainsWithRunner())
    {
        dashboard_->Refresh();
        if (runtime::RunLog const* const log = dashboard_->Log()) shortfall = editor::GoalShortfall(*log, GoalOfRun().suite);
    }
    // ppokit-run found every stage passed and trained nothing: "finished" would hide that nothing happened.
    constexpr std::string_view NothingLeft = "The curriculum is completed: nothing is left to train.";
    for (std::string const& line : ConsoleSince(" train "))
    {
        if (line.rfind(NothingLeft, 0) == 0) return editor::CurriculumCompletedStatus;
    }
    // The run passed the last stage of its curriculum: said with the end. Train has nothing left to
    // continue, so a test that falls short is followed by the two ways to train further.
    if (std::string const completed = CurriculumCompletedAt(); !completed.empty())
    {
        std::string const start = "Curriculum completed at update " + completed;
        return (shortfall.empty() ? start + ". Press Play to watch it."
                   : start + ", goal not reached: " + shortfall
                       + ". To train further, change a stage or switch off \"Use a curriculum\".")
            + withoutGoal;
    }
    // The length was reached before it started: its journal and its tests are those of the run before. An environment that
    // decides may have started over, up to the same update; without one, only the weights of the rewards were saved.
    bool const startedOver = startLeftToEnvironment_ && Saved(project_.LatestCheckpoint(), checkpointBefore_);
    if (TrainsWithRunner() && trainedFrom_ && trainedFrom_->update && checkpoint && checkpoint->update == trainedFrom_->update
        && !startedOver)
    {
        return editor::NothingTrainedText(trainLimit_, limitFromLaunchSettings_);
    }
    if (shortfall.empty() && !goalMissed)
    {
        return what + " finished." + withoutGoal;
    }
    std::vector<std::string> const next = NextArguments(schema::ProjectCommand::Train);
    std::optional<std::uint64_t> const reached = checkpoint ? checkpoint->update : std::nullopt;
    // Without a number of updates, a run profile gives a last update: the one this training just reached.
    bool const numbered = std::any_of(next.begin(), next.end(),
        [](std::string const& argument) { return argument == "--updates" || argument == "--until-curriculum"; });
    std::optional<std::uint64_t> const limit = editor::TrainLimitOf(next);
    return editor::GoalNotReachedText(shortfall,
               editor::TrainFurtherStep(editor::TrainStartOf(next, project_.environmentRunProfile),
                   limit || numbered || !project_.environmentRunProfile ? limit : reached, reached),
               BestPlayWouldShow())
        + withoutGoal;
}

editor::ProgramFailure ProjectWindow::Failure(std::string const& what, int code) const
{
    editor::ProgramFailure failure = editor::ExplainFailure(what, code, ConsoleSince(""), project_.root);
    if (failure.cause == editor::FailureCause::NoBest)
    {
        failure.text = NoBestHelp(failure.detail);
    }
    else if (failure.cause == editor::FailureCause::Killed && running_ == schema::ProjectCommand::Train && TrainsWithRunner()
        && !tuneRunning_ && !timelineRunning_)
    {
        failure.text += " " + editor::TrainAgainStep(editor::TrainStartOf(NextArguments(schema::ProjectCommand::Train), project_.environmentRunProfile),
            editor::ReadTrainCheckpoint(project_.LatestCheckpoint()));
    }
    else if (failure.cause == editor::FailureCause::NoPolicy)
    {
        // The policy of the project itself is missing before any training; another file was chosen by the user.
        std::filesystem::path const file = (project_.root / std::filesystem::u8path(failure.detail)).lexically_normal();
        if (file == project_.Policy().lexically_normal() || file == project_.TrainingPolicy().lexically_normal())
        {
            failure.text = editor::NotTrainedStatus;
        }
    }
    return failure;
}

std::string ProjectWindow::ScoreOfPlay() const
{
    if (running_ != schema::ProjectCommand::Inference || viewerForRun_) return {};
    std::vector<std::string> const lines = ConsoleSince("");
    // "mean return over 5 episodes: 3.2", as ppokit-run writes it.
    constexpr std::string_view Start = "mean return over ";
    auto const score = std::find_if(lines.rbegin(), lines.rend(),
        [&](std::string const& line) { return line.rfind(Start, 0) == 0; });
    std::size_t const value = score == lines.rend() ? std::string::npos : score->rfind(": ");
    if (value == std::string::npos) return {};
    return ": return per episode " + score->substr(value + 2) + " over " + score->substr(Start.size(), value - Start.size());
}

void ProjectWindow::ReportEnd(std::string const& what, int code)
{
    bool const training = running_ == schema::ProjectCommand::Train && !tuneRunning_;
    if (userStopped_ && !gameClosed_.empty())
    {
        Report(gameClosed_, gameClosedIsError_);
    }
    else if (recordingReplay_ && !userStopped_ && (code == 0 || code == NotPassedExitCode))
    {
        Report("Replay ready. Press the play icon of an episode.", false);
    }
    else if (recordingXray_ && !userStopped_ && (code == 0 || code == NotPassedExitCode))
    {
        // Whether the test passed is not the question: the page says what the X-ray shows.
        Report("X-ray recorded.", false);
    }
    else if (recordingTeacher_ && !userStopped_ && code == 0)
    {
        Report("The teacher is recorded: Train copies it.", false);
    }
    // Asked to stop too late, it is ready all the same.
    else if (improving_ && code == 0)
    {
        Report("Ready: Train goes on from the copy.", false);
    }
    else if (code == 0)
    {
        Report(userStopped_ ? what + " stopped, as you asked."
                : training ? TrainingEndText(what, false) : what + " finished" + ScoreOfPlay() + ".",
            false);
    }
    else if (userStopped_ && tuneRunning_)
    {
        // Ended at the user's request: the exit code of a killed program is not an error.
        Report(trialRunning_ ? "Trial stopped; your settings are unchanged." : "Search stopped; your settings are unchanged.", false);
    }
    else if (userStopped_)
    {
        Report(what + " stopped.", false);
    }
    else if (code == NotPassedExitCode && running_ == schema::ProjectCommand::Evaluate && TrainsWithRunner() && !tuneRunning_)
    {
        // The program did its work: the agent missed a condition, which is a result and not an error.
        Report(what + " finished: the conditions are not all met. See the results in Evaluation.", false);
    }
    else if (code == NotPassedExitCode && training && TrainsWithRunner())
    {
        Report(TrainingEndText(what, true), false);
    }
    else
    {
        // The cause in plain words, from what the program wrote last; the Console keeps every line.
        editor::ProgramFailure const failure = Failure(what, code);
        Report(failure.text, true);
        // Said of a file whose page shows the same problem: the line goes once the file reads again (ReadAgain).
        fileRefused_ = failure.cause == editor::FailureCause::UnreadableFile;
        statusOffersFresh_ = training && failure.cause == editor::FailureCause::NeedsFreshStart;
    }
}

void ProjectWindow::StopOrKill()
{
    if (stopRequested_)
    {
        Kill();
        return;
    }
    RequestStop();
}

std::vector<std::string> ProjectWindow::TimelineConsole() const
{
    // From the last command line of a timeline on: what the build in progress wrote.
    return ConsoleSince(TimelineCommandWord);
}

std::vector<std::string> ProjectWindow::ConsoleSince(char const* commandWord) const
{
    std::vector<std::string> const& lines = console_.Lines();
    for (std::size_t line = lines.size(); line-- > 0;)
    {
        if (lines[line].rfind(ConsoleCommandPrefix, 0) == 0 && lines[line].find(commandWord) != std::string::npos)
        {
            return std::vector<std::string>(lines.begin() + static_cast<std::ptrdiff_t>(line + 1), lines.end());
        }
    }
    // The first lines of a long run have left the console, its command with them: what is left is all its own.
    bool const longRun = consoleCommand_.find(commandWord) != std::string::npos
        && std::none_of(lines.begin(), lines.end(),
            [](std::string const& line) { return line.rfind(ConsoleCommandPrefix, 0) == 0; });
    std::size_t const start = longRun ? 0 : lines.size();
    return std::vector<std::string>(lines.begin() + static_cast<std::ptrdiff_t>(start), lines.end());
}

void ProjectWindow::ConnectTerminalRun()
{
    try
    {
        control_ = NewSession();
        dashboard_->SetSupervisor(control_.get());
    }
    catch (std::exception const& error)
    {
        Report(error.what(), true);
    }
}

} // namespace ppokit::studio
