// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The pages of the window of a project whose view is a class of its own: what each is given, and what it asks.
 */
#include "project_window.hpp"

#include "card.hpp"
#include "console_view.hpp"
#include "evaluation_view.hpp"
#include "export_panel.hpp"
#include "graph_editor_view.hpp"
#include "page_header.hpp"
#include "project_window_parts.hpp"
#include "scenario_view.hpp"
#include "studio_icons.hpp"
#include "studio_theme.hpp"
#include "terminal_run_card.hpp"
#include "time_machine_view.hpp"
#include "train_settings_view.hpp"
#include "training_dashboard_view.hpp"
#include "tune_panel.hpp"
#include "view_layout.hpp"

#include "ppokit/core/ppo_settings.hpp"
#include "ppokit/editor/console_lines.hpp"
#include "ppokit/editor/curriculum_document.hpp"
#include "ppokit/editor/evaluation_document.hpp"
#include "ppokit/editor/export_session.hpp"
#include "ppokit/editor/file_texts.hpp"
#include "ppokit/editor/graph_document.hpp"
#include "ppokit/editor/settings_layout.hpp"
#include "ppokit/editor/tune_document.hpp"
#include "ppokit/ipc/control.hpp"
#include "ppokit/runtime/run_log.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <imgui.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace ppokit::studio {
namespace {

/** @brief The word of a console command line that says it started a search of settings. */
constexpr char TuneCommandWord[] = " tune ";
constexpr char TrialCommandWord[] = " sweep ";
/** @brief Width, in font sizes, of the selector of the environment the viewer watches. */
constexpr float WatchedEnvironmentWidthInEms = 6.F;

} // namespace

bool ProjectWindow::ApplyTune()
{
    Poll();
    if (ConfigurationLocked())
    {
        Report("A program is running: apply the settings when it has ended.", true);
        return false;
    }
    if (!training_)
    {
        Report("This project keeps its training configuration itself: there is nothing to apply.", true);
        return false;
    }
    // Unsaved edits are written first: the winner is applied to the file, which is then read again.
    if (RefuseBrokenNetwork("Nothing was applied") || !SaveAll())
    {
        return false;
    }
    try
    {
        editor::TuneApplied const applied = editor::ApplyTuneWinner(project_, programs_);
        training_->Revert();
        training_->Tune()->Refresh();
        Report("Applied the settings of '" + applied.winner + "' to training.json (the former file is kept as "
                + applied.backup.filename().string() + ").",
            false);
    }
    catch (std::exception const& error)
    {
        Report(std::string("Not applied: ") + error.what() + ".", true);
        return false;
    }
    return true;
}

void ProjectWindow::DrawWatchedEnvironment()
{
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * WatchedEnvironmentWidthInEms);
    std::string const current = "Env " + std::to_string(watchedEnvironment_);
    if (ImGui::BeginCombo("##watched-environment", current.c_str()))
    {
        for (std::uint32_t environment = 0; environment < runEnvironments_; ++environment)
        {
            std::string const label = "Env " + std::to_string(environment);
            if (ImGui::Selectable(label.c_str(), environment == watchedEnvironment_))
            {
                WatchEnvironment(environment);
            }
        }
        ImGui::EndCombo();
    }
    std::string const help = "Environment the viewer shows. This training steps " + std::to_string(runEnvironments_)
        + " environments together and the viewer watches one of them; choose another at any time, the view "
          "starts over on it at the next step. Watching changes nothing in the training.";
    ItemTooltip(help.c_str());
}

void ProjectWindow::OpenCurriculum()
{
    Open(Section::Curriculum);
}

void ProjectWindow::DrawNetwork()
{
    if (network_)
    {
        network_->Draw();
        if (network_->TakeFileRequest()) TakeNetworkFile();
        return;
    }
    ViewHeader("Network", "The blocks that turn what the agent sees into actions.");
    // Without a network the first line of the view already says why (DrawSectionIssues).
    if (!task_) EmptyState(StudioIcon::Network, "The network needs a valid task.json first.");
}

void ProjectWindow::DrawEvaluation()
{
    RefreshAgents();
    if (evaluation_)
    {
        std::string const nothing = NothingToRun(schema::ProjectCommand::Evaluate, evaluation_->SelectedSuite());
        evaluation_->SetOpponent(launchSettings_.EvaluationOpponent());
        evaluation_->SetExportOffer(OfferedExport());
        if (evaluation_->Draw(dashboard_->Log(), CanLaunch(schema::ProjectCommand::Evaluate) && nothing.empty(), nothing))
        {
            Launch(schema::ProjectCommand::Evaluate, evaluation_->SelectedSuite());
        }
        if (evaluation_ && evaluation_->TakeMetricsRequest())
        {
            section_ = Section::Rewards;
        }
        if (evaluation_)
        {
            if (auto const episode = evaluation_->TakeWatchRequest()) WatchEpisode(*episode);
            else if (episodeToWatch_ && !running_)
            {
                // Another suite was chosen meanwhile: its episode was not asked for.
                if (evaluation_->SelectedSuite() == suiteToWatch_) WatchEpisode(*episodeToWatch_);
                else episodeToWatch_.reset();
            }
        }
        return;
    }
    if (BeginViewColumn("evaluation"))
    {
        // An agent can be exported even when a suite does not read: the first line of the view says which one (DrawSectionIssues).
        ExportOffer const offer = OfferedExport();
        std::optional<std::size_t> const action = task_ ? ViewHeader("Evaluation", EvaluationPurpose, {ExportViewAction(offer), ImportViewAction()})
                                                        : ViewHeader("Evaluation", EvaluationPurpose);
        ExportAnswer answer;
        if (task_) answer = DrawExportMenus(offer, 0, action == 0U);
        else EmptyState(StudioIcon::Verdict, "The suites need a valid task.json first.");
        if (answer.agent) exportChoice_ = answer.agent;
        if (action == 1U) answer.format = editor::ExportAction::ImportOnnx;
        if (answer.format) OpenExport(*answer.format);
    }
    EndViewColumn();
}

void ProjectWindow::DrawCurriculum()
{
    if (BeginViewColumn("curriculum"))
    {
        RefreshCurriculum();
        if (std::optional<bool> const use = scenario_->DrawCurriculum()) SwitchCurriculum(*use);
    }
    EndViewColumn();
}

void ProjectWindow::SwitchCurriculum(bool enabled)
{
    try
    {
        bool const upToDate = editor::TextsOnDisk({project_.Manifest()}) == projectOnDisk_;
        schema::SetCurriculumEnabled(project_, enabled);
        if (!enabled) scenario_->StopStageCheck();
        if (upToDate) projectOnDisk_ = editor::TextsOnDisk({project_.Manifest()});
        // Switched on, Train finds the progress kept meanwhile: where it continues is said at once.
        Report(enabled ? editor::CurriculumSwitchedOnText(TrainContinuesCurriculum() ? editor::ResumeOfCurriculum(project_)
                                                                                     : editor::CurriculumResume{})
                       : "Curriculum switched off: Train runs standard training. The stages are kept.",
            false);
        // Said of the curriculum as it is now: the line goes with the next change of its file.
        if (enabled) curriculumSaid_ = CurriculumSaid::SwitchedOn;
        trainStartReadAt_.reset();
    }
    catch (std::exception const& error)
    {
        Report(std::string("The curriculum switch was not saved: ") + error.what(), true);
    }
}

void ProjectWindow::DrawTraining()
{
    if (training_)
    {
        TuneContext context = TuneState();
        std::vector<std::string> const console = tuneRunning_
            ? ConsoleSince(trialRunning_ ? TrialCommandWord : TuneCommandWord) : std::vector<std::string>();
        context.console = tuneRunning_ ? &console : nullptr;
        training_->SetDemonstrations({DemonstrationsNow(), recordingTeacher_,
            ConfigurationLocked() ? "A program is running: the teacher can be recorded when it has ended."
                : evaluationNotBuilt_ ? std::string(NotBuiltTooltip) : std::string(),
            HasCopy()});
        std::optional<TuneAction> const asked = training_->Draw(context);
        if (std::optional<std::size_t> const episodes = training_->Demonstrations().TakeRequest()) RecordTeacher(*episodes);
        if (training_->Demonstrations().TakeImprove()) ImproveCopy();
        if (asked == std::optional<TuneAction>(TuneAction::Search))
        {
            LaunchTune();
        }
        else if (asked == std::optional<TuneAction>(TuneAction::Apply))
        {
            ApplyTune();
        }
        else if (asked == std::optional<TuneAction>(TuneAction::TryChange))
        {
            LaunchTrial(training_->Trial()->Trial());
        }
        return;
    }
    // A program that keeps its own training configuration: the page shows it, read only.
    if (BeginViewColumn("training"))
    {
        bool const learner = !project_.learnerSettings.empty();
        bool const own = learner || !project_.settings.empty();
        // Without its own configuration, the project has a training.json that does not read: it is read again by itself.
        std::optional<std::size_t> const action = !own ? ViewHeader("Training", "How the agent learns.")
            : ViewHeader("Training",
                "How the program learns. This project keeps its training configuration itself: it is shown read only.",
                {{"Read again", "Read the configuration files again.", true}});
        if (action)
        {
            scenario_->Reload();
            ReadAgain();
        }
        if (!learner && !project_.settings.empty())
        {
            MutedWrapped("This program owns its training configuration. The scenario source is shown below.");
            if (ImGui::TextLink("Open environment settings")) section_ = Section::Environment;
            if (project_.HasDeclaredCurriculum())
            {
                ImGui::SameLine();
                if (ImGui::TextLink("Open curriculum")) section_ = Section::Curriculum;
            }
        }
        if (learner || !project_.settings.empty())
        {
            scenario_->DrawLearnerSettings();
        }
        // Else training.json does not read: the first line of the view says why (DrawSectionIssues).
    }
    EndViewColumn();
}

std::string ProjectWindow::StageLine() const
{
    // A curriculum that is switched off is not part of where the run stands.
    if (!project_.RunsCommonCurriculum())
    {
        return {};
    }
    // The status is the one of the curriculum as it was: what is true now is what Train does.
    if (std::string const restart = scenario_->CurriculumRestartLine(); !restart.empty())
    {
        return "Curriculum changed: " + restart;
    }
    runtime::RunLog const* const log = dashboard_->Log();
    bool const journal = log != nullptr && !log->updates.empty();
    return editor::CurriculumStageLine(editor::ReadCurriculumProgress(scenario_->CurriculumStatus()),
        journal ? log->updates.back().stage : std::string(), journal ? log->updates.back().update : 0,
        scenario_->CurriculumStageNames());
}

void ProjectWindow::RefreshCurriculum()
{
    if (!project_.HasDeclaredCurriculum())
    {
        return;
    }
    // A run writes its status and a text editor the file: both are read again every second.
    auto const now = std::chrono::steady_clock::now();
    if (curriculumReadAt_ && now - *curriculumReadAt_ < OverviewPeriod)
    {
        return;
    }
    curriculumReadAt_ = now;
    if (section_ == Section::Curriculum)
    {
        scenario_->ReloadCurriculumIfChanged();
    }
    scenario_->ReloadCurriculumStatus();
}

void ProjectWindow::DrawRun()
{
    if (BeginViewColumn("run"))
    {
        dashboard_->OfferConnection(!control_ && !running_ && TrainingTakesOrders());
        if (dashboard_->DrawHeader(ViewerAction()))
        {
            if (viewer_.Running()) viewer_.RequestStop();
            else OpenViewer();
        }
        if (control_ && !running_) DrawCommandLineRun();
        RefreshCurriculum();
        dashboard_->SetGoal(GoalOfRun());
        ProgressPage page;
        page.staged = project_.RunsCommonCurriculum();
        page.stage = StageLine();
        page.team = task_ && task_->maximumAgents > 1;
        if (ChoosesWatchedEnvironment())
        {
            page.corner = [this] { DrawWatchedEnvironment(); };
            page.cornerWidth = ImGui::GetFontSize() * WatchedEnvironmentWidthInEms;
        }
        dashboard_->Draw(page);
        if (std::optional<std::string> const suite = dashboard_->TakeXrayRequest()) RecordXray(*suite);
        if (std::optional<std::string> const setting = dashboard_->TakeSettingRequest())
        {
            OpenTrainingSetting(*setting);
        }
        DrawLastConsoleLine();
        if (dashboard_->TakeConnectionRequest()) ConnectTerminalRun();
    }
    EndViewColumn();
}

std::vector<core::PpoParameter> ProjectWindow::IdleSettings() const
{
    using core::PpoParameter;
    // The actor and the critic of a graph have their own optimizers: the weight of the value loss changes nothing.
    std::vector<PpoParameter> idle{PpoParameter::ValueCoefficient};
    bool const gaussian = !task_ || std::any_of(task_->actions.begin(), task_->actions.end(),
        [](auto const& group) { return group.head == schema::ActionHead::Gaussian; });
    if (!gaussian)
        idle.insert(idle.end(), {PpoParameter::InitialLogStd, PpoParameter::MinimumLogStd, PpoParameter::MaximumLogStd});
    // Sequences only matter to a memory, or to a component that may hold one.
    auto const remembers = [](auto const& node) {
        return node.type == "gru" || node.type == "lstm" || node.type.rfind("component:", 0) == 0;
    };
    auto const holdsMemory = [&](editor::Network network) {
        auto const& nodes = network_->Document().At(network).nodes;
        return std::any_of(nodes.begin(), nodes.end(), remembers);
    };
    if (network_ && !holdsMemory(editor::Network::Actor) && !holdsMemory(editor::Network::Critic))
        idle.push_back(PpoParameter::SequenceLength);
    return idle;
}

TuneContext ProjectWindow::TuneState() const
{
    TuneContext context;
    context.runner = TrainsWithRunner();
    context.hasSuite = evaluation_ && !evaluation_->Document().Suites().empty();
    context.idle = !ConfigurationLocked();
    context.unsaved = Unsaved();
    context.searching = tuneRunning_ && !trialRunning_;
    context.tryingChange = trialRunning_;
    context.idleSettings = IdleSettings();
    if (evaluation_)
    {
        for (bool const validation : {true, false})
            for (editor::EditableSuite const& suite : evaluation_->Document().Suites())
            {
                if (suite.duringTraining != validation) continue;
                context.suites.push_back(suite.name);
                if (suite.duringTraining && !suite.gates.empty() && !project_.RunsCommonCurriculum()) context.speedSuites.emplace(suite.name, suite.everyUpdates);
            }
    }
    return context;
}

TimeMachineContext ProjectWindow::TimeMachineState() const
{
    TimeMachineContext context;
    if (evaluation_)
    {
        // Build timeline saves the suites first: the suites as edited are what a build plays.
        editor::EvaluationDocument const& suites = evaluation_->Document();
        // The suite that follows trainings first: the confirmation suite is for the final check.
        for (bool const validation : {true, false})
        {
            for (std::size_t index = 0; index < suites.Suites().size(); ++index)
            {
                editor::EditableSuite const& suite = suites.Suites()[index];
                if (suite.duringTraining != validation) continue;
                context.suites.push_back(suite.name);
                context.sources.suiteSha256[suite.name] = suites.Sha256(index);
            }
        }
    }
    if (task_)
    {
        context.sources.taskContract = task_->contract;
    }
    context.runner = TrainsWithRunner();
    context.canBuild = !ConfigurationLocked();
    context.building = timelineRunning_;
    context.viewerProblem = replayViewerProblem_;
    context.project = &project_;
    return context;
}

void ProjectWindow::DrawTimeMachine()
{
    RefreshReplayViewerProblem();
    TimeMachineContext context = TimeMachineState();
    std::vector<std::string> const console = timelineRunning_ ? TimelineConsole() : std::vector<std::string>();
    context.buildConsole = timelineRunning_ ? &console : nullptr;
    std::optional<TimeMachineAction> const action = timeMachine_->Draw(launchSettings_, context);
    if (!action)
    {
        return;
    }
    if (action->kind == TimeMachineAction::Kind::BuildTimeline)
    {
        LaunchTimeline(action->suite);
    }
    else
    {
        OpenReplayViewer(action->replay);
    }
}

void ProjectWindow::DrawCommandLineRun()
{
    bool const connected = control_->Connected();
    switch (DrawTerminalRun(connected))
    {
    case TerminalRunClick::Copy:
        ImGui::SetClipboardText(("--control " + control_->Endpoint()).c_str());
        break;
    case TerminalRunClick::Stop:
        control_->Request(ipc::Command::Stop);
        break;
    case TerminalRunClick::Disconnect:
        dashboard_->SetSupervisor(nullptr);
        control_.reset();
        break;
    case TerminalRunClick::None:
        break;
    }
}

void ProjectWindow::OpenTrainingSetting(std::string const& setting)
{
    section_ = Section::Training;
    if (!training_)
    {
        return; // Settings the Studio does not edit: the Training page says where they are.
    }
    training_->Focus(setting);
}

void ProjectWindow::DrawLastConsoleLine()
{
    std::vector<std::string> const& lines = console_.Lines();
    if (lines.empty())
    {
        return;
    }
    ImGui::Spacing();
    ImGui::Separator();
    float const link = ImGui::CalcTextSize("Open console").x + ImGui::GetStyle().ItemSpacing.x;
    float const available = ImGui::GetContentRegionAvail().x - link;
    // A long line is cut, with room for the count of what is left out: the console has it whole.
    PushMonoFont();
    std::size_t const capacity = static_cast<std::size_t>(std::max(available / ImGui::CalcTextSize("0").x, 32.F));
    PopMonoFont();
    // The mark of the end ("< exit code 0") tells nothing the status does not say.
    bool const ended = lines.size() > 1 && lines.back().rfind("< ", 0) == 0;
    std::string const shown = editor::ShortenText(ended ? lines[lines.size() - 2] : lines.back(), capacity - 3, false);
    MonoText(shown.c_str(), FaintText);
    ImGui::SameLine(ImGui::GetCursorPosX() + available + ImGui::GetStyle().ItemSpacing.x);
    if (ImGui::TextLink("Open console"))
    {
        section_ = Section::Console;
    }
}

void ProjectWindow::FilterConsole(ConsoleFilter filter, std::string const& search)
{
    consoleState_.filter = filter;
    std::snprintf(consoleState_.search.data(), consoleState_.search.size(), "%s", search.c_str());
}

void ProjectWindow::DrawConsole()
{
    if (studio::DrawConsole(console_, consoleState_).clear) console_.Clear();
}

} // namespace ppokit::studio
