// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The programs the window of a project starts: Train, Evaluate, Play, a timeline, a search of settings, a trial.
 */
#include "project_window.hpp"

#include "assistant_xray.hpp"
#include "evaluation_view.hpp"
#include "launch_settings.hpp"
#include "project_window_parts.hpp"
#include "scenario_view.hpp"
#include "time_machine_view.hpp"
#include "train_settings_view.hpp"
#include "training_dashboard_view.hpp"
#include "tune_panel.hpp"

#include "ppokit/artifacts/artifact.hpp"
#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/editor/algorithm_catalog.hpp"
#include "ppokit/editor/computers.hpp"
#include "ppokit/editor/computers_session.hpp"
#include "ppokit/editor/curriculum_document.hpp"
#include "ppokit/editor/evaluation_replay.hpp"
#include "ppokit/editor/process.hpp"
#include "ppokit/editor/seed_trial.hpp"
#include "ppokit/editor/task_rewards.hpp"
#include "ppokit/editor/train_settings_document.hpp"
#include "ppokit/editor/train_start.hpp"
#include "ppokit/editor/trained_agents.hpp"
#include "ppokit/ipc/control.hpp"
#include "ppokit/schema/project.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace ppokit::studio {
namespace {

/** @brief A game played for someone who looks: at its speed and until Stop, unless the command says how it plays. */
void PlayToBeWatched(std::vector<std::string>& arguments)
{
    auto const has = [&](char const* option) {
        return std::find(arguments.begin(), arguments.end(), option) != arguments.end();
    };
    if (has("--realtime") || has("--episodes")) return;
    arguments.insert(arguments.end(), {"--realtime", "--episodes", "1000"});
}

/** @brief Share of the threads of the PC a search trains on at the same time: the studio stays responsive. */
constexpr std::size_t TuneThreadDivisor = 2;

/** @brief Environments a training of these settings steps together. */
std::size_t EnvironmentsOf(editor::TrainSettingsDocument const& settings)
{
    if (editor::AlgorithmEntry const* const algorithm = settings.Algorithm())
    {
        for (std::size_t index = 0; index < algorithm->count; ++index)
        {
            if (std::string_view(algorithm->specs[index].name) == "environments")
                return static_cast<std::size_t>(settings.OwnValue(index));
        }
    }
    // An algorithm without that setting plays one environment, whatever the "ppo" section kept in the file says.
    return settings.Algorithm() != nullptr ? std::size_t{1} : settings.Values().Environments();
}

} // namespace

void ProjectWindow::GiveRewardWeights(std::vector<std::string>& arguments)
{
    auto const has = [&](char const* option) {
        return std::find(arguments.begin(), arguments.end(), option) != arguments.end();
    };
    ReadRewardWeights();
    weightsGiven_ = true;
    if (!task_ || has("--reward-weights")) return;
    bool const fresh = has("--fresh") || !std::filesystem::exists(project_.LatestCheckpoint());
    std::optional<std::filesystem::path> const file = editor::WriteRewardWeightsForTraining(project_, *task_, fresh);
    if (!file) return;
    arguments.insert(arguments.end(), {"--reward-weights", file->u8string()});
}

bool ProjectWindow::Launch(schema::ProjectCommand command, std::string const& suite)
{
    return Start(command, suite, {});
}

void ProjectWindow::RecordXray(std::string const& suite)
{
    // The page asked stays on screen: the recording is a step of its check, not an evaluation to read.
    if (std::filesystem::path(schema::CommandExecutable(project_, schema::ProjectCommand::Evaluate)).stem() != "ppokit-run")
        Report("X-rays are recorded by ppokit-run: this project evaluates with its own program.", true);
    else if (ConfigurationLocked())
        Report("Stop the running program, then check the X-ray again.", true);
    else if (Unsaved())
        // A check writes none of the user's files.
        Report("Save your changes, then check the X-ray again.", true);
    else
        recordingXray_ = Start(schema::ProjectCommand::Evaluate, suite, tools::XrayRecordArguments(project_.root.u8string(), suite));
    if (!recordingXray_) dashboard_->XrayRecorded();
}

void ProjectWindow::RecordTeacher(std::size_t episodes)
{
    if (std::filesystem::path(schema::CommandExecutable(project_, schema::ProjectCommand::Evaluate)).stem() != "ppokit-run")
    {
        Report("A teacher is recorded by ppokit-run: this project evaluates with its own program.", true);
        return;
    }
    std::vector<std::string> arguments{"demonstrate", "--project", project_.root.u8string(), "--episodes", std::to_string(episodes)};
    if (!AddTaskWeights(arguments)) return;
    recordingTeacher_ = Start(schema::ProjectCommand::Evaluate, {}, arguments);
    if (recordingTeacher_) Report("The teacher plays " + std::to_string(episodes) + " episodes and is recorded.", false);
}

bool ProjectWindow::AddTaskWeights(std::vector<std::string>& arguments)
{
    try
    {
        ReadRewardWeights();
        if (!task_) return true;
        if (std::optional<std::filesystem::path> const file = editor::WriteRewardWeightsForTraining(project_, *task_, true))
            arguments.insert(arguments.end(), {"--reward-weights", file->u8string()});
        return true;
    }
    catch (std::exception const& error)
    {
        Report(std::string("Nothing was started: ") + error.what(), true);
        return false;
    }
}

void ProjectWindow::ImproveCopy()
{
    // Train goes on from the copy, and Evaluate is the command that prepares it.
    for (schema::ProjectCommand const command : {schema::ProjectCommand::Train, schema::ProjectCommand::Evaluate})
    {
        if (std::filesystem::path(schema::CommandExecutable(project_, command)).stem() == "ppokit-run") continue;
        Report("A copy is improved by ppokit-run: this project trains or evaluates with its own program.", true);
        return;
    }
    std::vector<std::string> arguments{"improve", "--project", project_.root.u8string()};
    if (!AddTaskWeights(arguments)) return;
    improving_ = Start(schema::ProjectCommand::Evaluate, {}, arguments);
    if (improving_) Report("Preparing the training that goes on from the copy.", false);
}

bool ProjectWindow::Start(schema::ProjectCommand command, std::string const& suite, std::vector<std::string> const& instead)
{
    Poll();
    if (ConfigurationLocked())
    {
        Report("A program is already running: stop it first.", true);
        return false;
    }
    if (viewer_.Closing())
    {
        Report("The previous viewer is still closing.", true);
        return false;
    }
    // A file repaired a moment ago counts for this launch.
    if (ReadChangedProject() || !openIssues_.empty()) ReadAgain();
    std::optional<std::vector<std::string>> const arguments = schema::CommandArguments(project_, command);
    if (!arguments)
    {
        Report(std::string("This project has no ") + schema::CommandName(command) + " command (project.json).", true);
        return false;
    }
    std::filesystem::path const program = schema::FindProgram(project_, command, programs_);
    if (program.empty())
    {
        std::string const executable = schema::CommandExecutable(project_, command);
        Report(MissingProgramText(executable), true);
        return false;
    }
    if (RefuseWithoutLibraries(command) || RefuseBrokenNetwork("Nothing was started")
        || (command == schema::ProjectCommand::Train && RefuseUnreadyAlgorithm()))
    {
        return false;
    }
    // ppokit-run would refuse and end at once: the reason is said here, in the words of the dimmed button.
    agents_ = ReadAgents();
    if (std::string const nothing = instead.empty() ? NothingToRun(command, suite) : std::string(); !nothing.empty())
    {
        Report(nothing == editor::TrainFirstHelp ? std::string(editor::NotTrainedStatus) : nothing, true);
        return false;
    }
    ApplyEditingPolicy();
    bool const unsaved = Unsaved();
    if (!SaveAll())
    {
        return false;
    }
    std::string publicCommand;
    std::string curriculumNote;
    std::string computersNote;
    try
    {
        auto launchArguments = *arguments;
        if (!instead.empty()) launchArguments = instead;
        else if (program.stem() == "ppokit-run") launchArguments = launchSettings_.Arguments(command, std::move(launchArguments));
        if (command == schema::ProjectCommand::Inference && program.stem() == "ppokit-run" && HasObservers())
            PlayToBeWatched(launchArguments);
        weightsGiven_ = false;
        if (command == schema::ProjectCommand::Train && program.stem() == "ppokit-run") GiveRewardWeights(launchArguments);
        if (program.stem() == "ppokit-run" && !suite.empty() && instead.empty()) SelectSuite(launchArguments, suite);
        if (command == schema::ProjectCommand::Train && program.stem() == "ppokit-run") droppedGoal_ = DropGoalWithoutTest(launchArguments);
        if (command == schema::ProjectCommand::Train)
        {
            // The training keeps the change of task.json: undoing it afterwards would make its models unusable.
            actionMapAfter_.clear();
            goalSuite_ = editor::TrainGoalOf(launchArguments);
            trainLimit_ = editor::TrainLimitOf(launchArguments);
            limitFromLaunchSettings_ = trainLimit_ != editor::TrainLimitOf(*arguments);
            editor::TrainStart const start = editor::TrainStartOf(launchArguments, project_.environmentRunProfile);
            startLeftToEnvironment_ = start == editor::TrainStart::Environment;
            trainedFrom_ = start == editor::TrainStart::Fresh ? std::nullopt : editor::ReadTrainCheckpoint(project_.LatestCheckpoint());
        }
        if (command == schema::ProjectCommand::Train && program.stem() == "ppokit-run")
        {
            if (RefuseBrokenCurriculum(launchArguments))
            {
                return false;
            }
            std::optional<std::string> const note = ContinueCurriculum(launchArguments);
            if (!note)
            {
                // ppokit-run would load the agent and end at once: Train did nothing, and the line says why.
                Report(editor::CurriculumCompletedStatus, true);
                curriculumSaid_ = CurriculumSaid::Completed;
                curriculumCompleted_ = true;
                return false;
            }
            curriculumNote = *note;
        }
        // The teacher plays without any policy: an old one, of another network, does not matter.
        if (program.stem() == "ppokit-run" && launchArguments.front() != "demonstrate") VerifyLaunchCompatibility(command, launchArguments);
        if (program.stem() == "ppokit-run" && instead.empty()) computersNote = ShareWithComputers(launchArguments);
        publicCommand = editor::QuoteCommandLine(program, launchArguments);
        std::unique_ptr<ipc::Supervisor> session;
        if (program.stem() == "ppokit-run" || project_.controlProtocol == "udp/1")
        {
            session = NewSession();
            launchArguments.insert(launchArguments.end(), {"--control", session->Endpoint()});
        }
        process_.Start(program, launchArguments, project_.root);
        control_ = std::move(session);
        dashboard_->SetSupervisor(command == schema::ProjectCommand::Train ? control_.get() : nullptr);
    }
    catch (artifacts::ArtifactMismatch const& mismatch)
    {
        // The agent was trained for other files: a training can start without it.
        Report(mismatch.what(), true);
        statusOffersFresh_ = command == schema::ProjectCommand::Train;
        return false;
    }
    catch (std::exception const& error)
    {
        Report(error.what(), true);
        return false;
    }
    running_ = command;
    std::error_code noCheckpoint;
    auto const checkpointTime = std::filesystem::last_write_time(project_.LatestCheckpoint(), noCheckpoint);
    checkpointBefore_ = noCheckpoint ? std::nullopt : std::optional(checkpointTime);
    timelineRunning_ = false;
    tuneRunning_ = false;
    trialRunning_ = false;
    // A training starts with its observers on environment 0; the saved settings say how many it steps.
    runEnvironments_ = command == schema::ProjectCommand::Train && training_
        ? EnvironmentsOf(training_->Document()) : 1;
    runObserved_ = runEnvironments_ > 1 && HasObservers();
    watchedEnvironment_ = 0;
    requestedEnvironment_ = 0;
    ApplyEditingPolicy();
    started_ = std::chrono::steady_clock::now();
    stopRequested_ = false;
    savingAt_.reset();
    escalated_ = false;
    userStopped_ = false;
    playWatched_ = false;
    gameClosed_.clear();
    consoleCommand_ = ConsoleCommandPrefix + publicCommand;
    console_.Add(consoleCommand_);
    loadedModel_.StartRun();
    Report(std::string(Verb(command)) + (unsaved ? " (changes saved first)." : ".") + curriculumNote + computersNote, false);
    if (command == schema::ProjectCommand::Train)
    {
        section_ = Section::Run;
        // What a save said about "the next Train" is this one.
        scenario_->ClearStatus();
    }
    else if (command == schema::ProjectCommand::Evaluate && instead.empty())
    {
        // The results of ppokit-run come on the Evaluation page; a program of its own only writes lines.
        section_ = program.stem() == "ppokit-run" ? Section::Evaluation : Section::Console;
    }
    // Play keeps the page: the game has its own window.
    if (command == schema::ProjectCommand::Train)
    {
        dashboard_->SetFollow(true);
        dashboard_->TrainingStarted();
    }
    // Open the world's view for training and inference when the project has a Visualiseur.
    if (command == schema::ProjectCommand::Train || command == schema::ProjectCommand::Inference)
    {
        // A replay left open gives its place to the game that starts, once it is closed (Poll).
        livePending_ = viewer_.Running() && viewer_.ShowsReplay();
        if (livePending_)
        {
            viewer_.Replace();
        }
        else if (!viewer_.Running())
        {
            OpenViewer(true);
        }
    }
    return true;
}

bool ProjectWindow::TrainThenPlay(bool busy, std::string const& where)
{
    if (busy)
    {
        section_ = Section::Run;
        Report("Already training in another window.", false);
        return false;
    }
    LaunchSettings::Start const chosen = std::exchange(launchSettings_.start, LaunchSettings::Start::Fresh);
    playAfterTraining_ = Launch(schema::ProjectCommand::Train);
    launchSettings_.start = chosen;
    trainStartReadAt_.reset();
    demoPlace_ = playAfterTraining_ && !where.empty() ? " " + where : std::string();
    if (playAfterTraining_) Report("Learning from zero." + demoPlace_, false);
    return playAfterTraining_;
}

bool ProjectWindow::LaunchTimeline(std::string const& suite)
{
    Poll();
    if (ConfigurationLocked())
    {
        Report("A program is already running: stop it first.", true);
        return false;
    }
    if (!TrainsWithRunner())
    {
        Report("Timelines are built by ppokit-run: this project trains with its own program.", true);
        return false;
    }
    std::filesystem::path const program = schema::FindProgram(project_, schema::ProjectCommand::Train, programs_);
    if (program.empty())
    {
        Report(MissingProgramText("ppokit-run"), true);
        return false;
    }
    if (RefuseWithoutLibraries() || RefuseBrokenNetwork("Nothing was started"))
    {
        return false;
    }
    ApplyEditingPolicy();
    bool const unsaved = Unsaved();
    if (!SaveAll())
    {
        return false;
    }
    try
    {
        std::vector<std::string> arguments = TimelineArguments(project_.root, suite);
        std::string const publicCommand = editor::QuoteCommandLine(program, arguments);
        std::unique_ptr<ipc::Supervisor> session = NewSession();
        arguments.insert(arguments.end(), {"--control", session->Endpoint()});
        process_.Start(program, arguments, project_.root);
        control_ = std::move(session);
        dashboard_->SetSupervisor(nullptr);
        consoleCommand_ = ConsoleCommandPrefix + publicCommand;
        console_.Add(consoleCommand_);
    }
    catch (std::exception const& error)
    {
        Report(error.what(), true);
        return false;
    }
    // A timeline is a read-only campaign, as an evaluation is: it is stopped and ended like one.
    timelineRunning_ = true;
    BeginReadOnlyRun();
    Report(std::string("Building the timeline") + (unsaved ? " (changes saved first)." : "."), false);
    return true;
}

void ProjectWindow::BeginReadOnlyRun()
{
    running_ = schema::ProjectCommand::Evaluate;
    runEnvironments_ = 1;
    runObserved_ = false;
    watchedEnvironment_ = 0;
    requestedEnvironment_ = 0;
    ApplyEditingPolicy();
    started_ = std::chrono::steady_clock::now();
    stopRequested_ = false;
    savingAt_.reset();
    escalated_ = false;
    userStopped_ = false;
    loadedModel_.StartRun();
}

bool ProjectWindow::LaunchTune(std::uint64_t budgetUpdates)
{
    std::size_t const parallel = std::thread::hardware_concurrency() / TuneThreadDivisor;
    return LaunchSearch([&] { return TuneArguments(project_.root, parallel, budgetUpdates); }, "Searching for good settings");
}

bool ProjectWindow::LaunchTrial(editor::SeedTrial const& trial)
{
    if (std::string const problem = editor::SeedTrialProblem(trial); !problem.empty())
    {
        Report(problem, true);
        return false;
    }
    std::filesystem::path spec;
    auto const arguments = [&] {
        spec = editor::NextSeedTrialPath(project_.Checkpoints());
        std::filesystem::create_directories(spec.parent_path());
        artifacts::WriteFileAtomically(spec, [&](std::ostream& out) { out << editor::SeedTrialSpec(trial); },
            artifacts::AtomicWriteOptions::Binary(), "trial");
        std::size_t const parallel = std::max<std::size_t>(1, std::thread::hardware_concurrency() / TuneThreadDivisor);
        return std::vector<std::string>{"sweep", "--project", project_.root.u8string(), "--spec", spec.u8string(),
            "--parallel", std::to_string(parallel)};
    };
    // Refused while a trial runs: that one goes on.
    if (!LaunchSearch(arguments, "Trying one change on " + std::to_string(trial.seeds) + " seeds"))
    {
        // A trial that never started must not hide the verdict of the last one.
        std::error_code ignored;
        if (!spec.empty()) std::filesystem::remove(spec, ignored);
        return false;
    }
    trialRunning_ = true;
    return true;
}

bool ProjectWindow::LaunchSearch(std::function<std::vector<std::string>()> const& command, std::string const& what)
{
    Poll();
    if (ConfigurationLocked())
    {
        Report("A program is already running: stop it first.", true);
        return false;
    }
    if (!TrainsWithRunner())
    {
        Report("Settings are searched by ppokit-run: this project trains with its own program.", true);
        return false;
    }
    std::filesystem::path const program = schema::FindProgram(project_, schema::ProjectCommand::Train, programs_);
    if (program.empty())
    {
        Report(MissingProgramText("ppokit-run"), true);
        return false;
    }
    if (RefuseWithoutLibraries() || RefuseBrokenNetwork("Nothing was started"))
    {
        return false;
    }
    ApplyEditingPolicy();
    bool const unsaved = Unsaved();
    if (!SaveAll())
    {
        return false;
    }
    try
    {
        std::vector<std::string> arguments = command();
        ShareWithComputers(arguments);
        // The search supervises its own trainings: the studio has no session with it, and Stop ends it.
        process_.Start(program, arguments, project_.root);
        control_.reset();
        dashboard_->SetSupervisor(nullptr);
        consoleCommand_ = ConsoleCommandPrefix + editor::QuoteCommandLine(program, arguments);
        console_.Add(consoleCommand_);
    }
    catch (std::exception const& error)
    {
        Report(error.what(), true);
        return false;
    }
    // A search trains copies: the project is read, as by an evaluation, and its settings are not touched.
    tuneRunning_ = true;
    BeginReadOnlyRun();
    Report(what + (unsaved ? " (changes saved first)." : "."), false);
    return true;
}

bool ProjectWindow::AlgorithmShares() const
{
    return training_ && training_->Document().Algorithm() == nullptr;
}

std::string ProjectWindow::ShareWithComputers(std::vector<std::string>& arguments)
{
    editor::ComputersSession& computers = computers_.Session();
    // The launch needs the processor, and the other computers.
    computers.StopEstimate();
    if (arguments.empty() || computers.Missing() || std::find(arguments.begin(), arguments.end(), "--computers") != arguments.end()) return {};
    bool const ready = AlgorithmShares() && training_->Document().RandomPerEnvironment();
    switch (editor::UseOfComputers(arguments.front(), computers.OthersEnabled(true), ready))
    {
    case editor::ComputersUse::Shared:
        arguments.emplace_back("--computers");
        return {};
    case editor::ComputersUse::TrainingNotReady:
        return " On this computer only: see Computers in Launch settings.";
    case editor::ComputersUse::Alone:
        break;
    }
    return {};
}

bool ProjectWindow::RecordEvaluationReplay()
{
    auto const* saved = evaluation_->SavedResult();
    if (!saved) return false;
    if (Unsaved())
    {
        Report("Save your changes, then evaluate again before recording.", true);
        return false;
    }
    try
    {
        auto const suite = saved->report.suite;
        auto const arguments = editor::EvaluationRecordingArguments(project_, suite, evaluation_->SavedDigest());
        recordingReplay_ = Start(schema::ProjectCommand::Evaluate, suite, arguments);
        if (recordingReplay_) Report("Recording the replay: it opens when it is ready.", false);
    }
    catch (std::exception const& error) { Report(error.what(), true); }
    return recordingReplay_;
}

} // namespace ppokit::studio
