// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The top bar of the window of a project: what runs, and what can be started, paused or stopped.
 */
#include "project_window.hpp"

#include "computers_panel.hpp"
#include "launch_settings.hpp"
#include "project_window_parts.hpp"
#include "studio_icons.hpp"
#include "top_bar.hpp"
#include "train_settings_view.hpp"
#include "training_dashboard_view.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/algorithm_readiness.hpp"
#include "ppokit/editor/computers_session.hpp"
#include "ppokit/editor/loaded_model.hpp"
#include "ppokit/editor/run_health.hpp"
#include "ppokit/ipc/control.hpp"
#include "ppokit/schema/project.hpp"

#include <imgui.h>

#include <chrono>
#include <filesystem>
#include <optional>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace ppokit::studio {
namespace {

/** @brief How often the "where Train starts from" line is read again from the disk. */
constexpr auto TrainStartPeriod = std::chrono::seconds(1);
/** @brief What the state of the run says while `ppokit-run timeline` runs. */
constexpr char TimelineVerb[] = "Building timeline";
constexpr char TuneVerb[] = "Searching settings";
constexpr char TrialVerb[] = "Trying a change";

char const* CommandHelp(schema::ProjectCommand command) noexcept
{
    switch (command)
    {
    case schema::ProjectCommand::Train:
        return "Train the agent. Training > Progress shows the curves live.";
    case schema::ProjectCommand::Evaluate:
        return "Evaluate the trained policy on the seeds of the evaluation suites (eval/), which training never sees.";
    case schema::ProjectCommand::Inference:
        return "Watch the trained agent play.";
    }
    return "";
}

std::string Elapsed(std::chrono::steady_clock::time_point start)
{
    double const seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return editor::FormatDuration(seconds);
}

} // namespace

void ProjectWindow::DrawTopBar()
{
    std::vector<TopButton> const buttons = running_ ? RunningButtons() : LaunchButtons();
    TopBar bar;
    bar.name = project_.name;
    bar.folder = project_.root.u8string();
    // What the start of a training said is not true while it is held: the state beside it says that it is paused.
    bool const held = Paused() && !statusIsError_ && status_.rfind(Verb(*running_), 0) == 0;
    bar.message = held ? std::string() : status_;
    bar.problem = statusIsError_;
    if (statusIsError_ && statusOffersFresh_) bar.remedy = "Start from scratch";
    bar.state = RunStateText();
    if (std::optional<editor::LoadedModel> const& model = loadedModel_.Model())
    {
        // What the program itself reported: the model really loaded, not the one selected.
        if (running_) bar.state += " \xC2\xB7 " + model->role + ", update " + model->update;
        bar.stateHelp = "Agent loaded: " + model->role + ", update " + model->update + "\n" + model->file + "\nSHA-256 " + model->sha256
            + "\n\nReported by the program after it verified the file.";
    }
    for (TopButton const& button : buttons)
    {
        bar.actions.push_back(button.action);
        bar.actions.back().tooltip = button.help.c_str();
    }
    if (!running_)
    {
        bar.last = [this] { launchSettings_.Draw(project_, references_, TrainsWithRunner(), programs_, [this] { DrawComputers(); }); };
        bar.lastWidth = LaunchSettings::OpenerWidth();
    }
    TopBarClick const click = studio::DrawTopBar(bar);
    stopButtonCenter_ = running_ ? TopBarActionCenter(buttons.size() - 1) : ImVec2{};
    DrawRunProblems();
    if (click.back) closeRequested_ = true;
    if (click.remedy) Repair(editor::ReadinessFix::StartFresh);
    if (click.action) buttons[*click.action].press();
}

std::string ProjectWindow::RunStateText() const
{
    if (running_)
    {
        char const* verb = timelineRunning_ ? TimelineVerb : (trialRunning_ ? TrialVerb : tuneRunning_ ? TuneVerb : Verb(*running_));
        if (stopRequested_)
        {
            verb = "Stopping";
        }
        else if (editor::AwaitsPermission(status_))
        {
            verb = "Waiting";
        }
        else if (Paused())
        {
            verb = "Paused";
        }
        return std::string(verb) + " \xC2\xB7 " + Elapsed(started_);
    }
    if (control_)
    {
        // A run started from a terminal and followed here (Progress > ... > Connect a terminal run).
        return control_->Connected() ? std::string("Terminal run \xC2\xB7 ") + ipc::Name(control_->LastState())
                                     : std::string("Waiting for the terminal run");
    }
    if (dashboard_ && dashboard_->TrainsElsewhere()) return "Training elsewhere";
    return "Idle";
}

bool ProjectWindow::Pausable() const noexcept
{
    return control_ && control_->Connected() && !stopRequested_;
}

bool ProjectWindow::Paused() const noexcept
{
    return running_ && control_ && control_->Connected() && control_->LastState() == ipc::State::Paused;
}

ProjectWindow::TopButton ProjectWindow::PauseButton()
{
    bool const paused = control_->LastState() == ipc::State::Paused;
    TopButton button;
    button.action.label = paused ? "Resume" : "Pause";
    button.action.icon = paused ? StudioIcon::Train : StudioIcon::Pause;
    button.help = paused ? "Continue the run where it paused." : "Hold the run after its current step; nothing is lost.";
    button.press = [this, paused] { control_->Request(paused ? ipc::Command::Resume : ipc::Command::Pause); };
    return button;
}

std::string ProjectWindow::UnreadyText() const
{
    std::string text;
    for (SectionIssue const& issue : frameIssues_)
    {
        if (issue.readiness) text += "\n- " + issue.problem.summary;
    }
    return text.empty() ? text : "Before training, on the Training page:" + text;
}

ProjectWindow::TopButton ProjectWindow::LaunchButton(schema::ProjectCommand command)
{
    bool const train = command == schema::ProjectCommand::Train;
    bool const evaluate = command == schema::ProjectCommand::Evaluate;
    bool const offered = schema::CommandArguments(project_, command).has_value();
    // A project not built yet starts nothing, a project not trained yet has nothing to evaluate
    // or to play: the buttons are dimmed and say what to do.
    bool const notBuilt = train ? notBuilt_ : evaluate ? evaluationNotBuilt_ : playNotBuilt_;
    std::string const nothing = offered && !notBuilt ? NothingToRun(command) : std::string();
    std::string const unready = train ? UnreadyText() : std::string();
    TopButton button;
    // Train is the only filled button of the window.
    button.action.label = train ? "Train" : evaluate ? "Evaluate" : "Play";
    button.action.icon = train ? StudioIcon::Train : evaluate ? StudioIcon::Verdict : StudioIcon::Watch;
    button.action.emphasized = train;
    button.action.enabled = CanLaunch(command) && !notBuilt && nothing.empty() && unready.empty();
    button.press = [this, command] { Launch(command); };
    if (!offered) button.help = "project.json has no such command.";
    else if (notBuilt) button.help = NotBuiltTooltip;
    else if (!nothing.empty()) button.help = nothing;
    else if (!unready.empty()) button.help = unready;
    else if (train && dashboard_ && dashboard_->TrainsElsewhere())
        button.help = "A training already runs in this project, in a terminal or another window.";
    else button.help = CommandHelp(command) + (train && !trainStart_.empty() ? "\n\n" + trainStart_ : std::string());
    if (std::string const promise = train && offered ? computers_.Promise() : std::string(); !promise.empty()) button.help += "\n\n" + promise;
    return button;
}

std::vector<ProjectWindow::TopButton> ProjectWindow::LaunchButtons()
{
    // The checkpoint changes on disk (a run from a terminal) and the launch settings in their
    // panel: where Train starts from is read again every second while nothing runs.
    if (!trainStartReadAt_ || std::chrono::steady_clock::now() - *trainStartReadAt_ >= TrainStartPeriod) RefreshTrainStart();
    std::vector<TopButton> buttons;
    // A terminal run followed here can be paused; its own terminal stops it.
    if (Pausable()) buttons.push_back(PauseButton());
    for (schema::ProjectCommand const command : {schema::ProjectCommand::Train, schema::ProjectCommand::Evaluate, schema::ProjectCommand::Inference})
        buttons.push_back(LaunchButton(command));
    return buttons;
}

void ProjectWindow::DrawComputers()
{
    ComputersContext context;
    context.project = project_.root;
    for (std::filesystem::path const& file : {project_.Manifest(), project_.Training(), project_.Task(), project_.Network()})
    {
        std::error_code missing;
        auto const written = std::filesystem::last_write_time(file, missing);
        context.projectState += missing ? "-" : std::to_string(written.time_since_epoch().count());
        context.projectState += ' ';
    }
    context.idle = !ConfigurationLocked() && !notBuilt_;
    context.lacksRandomKey = AlgorithmShares() && !training_->Document().RandomPerEnvironment();
    if (dashboard_) context.helping = dashboard_->ComputersHelping();
    if (!computers_.Draw(context) || ConfigurationLocked()) return;
    bool const unsaved = training_->Dirty();
    training_->Document().SetRandomPerEnvironment(true);
    // Other changes that wait to be saved keep waiting, this one with them: Train saves them all.
    if (!unsaved && !training_->Save()) Report(training_->Status(), true);
    else Report("The next trainings can be shared.", false);
}

std::vector<ProjectWindow::TopButton> ProjectWindow::RunningButtons()
{
    std::vector<TopButton> buttons;
    if (Pausable()) buttons.push_back(PauseButton());
    TopButton stop;
    stop.action.label = StopLabel();
    stop.action.icon = StudioIcon::Stop;
    stop.help = stopRequested_ ? "End the program at once (the last complete checkpoint stays)."
        : running_ == schema::ProjectCommand::Train ? "Ask training to save a checkpoint and stop after the current update."
                                                    : "Stop the run and its automatically opened viewer.";
    stop.press = [this] { StopOrKill(); };
    buttons.push_back(std::move(stop));
    return buttons;
}

void ProjectWindow::DrawRunProblems()
{
    if (!control_) return;
    if (!control_->LastError().empty()) StatusLine(editor::Health::Watch, control_->LastError().c_str());
    auto const command = control_->LastCommandResult();
    if (command && command->state == ipc::CommandState::Indeterminate)
        StatusLine(editor::Health::Watch, "The run did not confirm the last command.", command->message.c_str());
}

char const* ProjectWindow::StopLabel() const noexcept
{
    // A search of settings has no session but ends cleanly when stopped: it is a Stop for the user.
    bool const unmanaged = running_ && !control_ && !tuneRunning_;
    return stopRequested_ || unmanaged ? "Kill" : "Stop";
}

} // namespace ppokit::studio
