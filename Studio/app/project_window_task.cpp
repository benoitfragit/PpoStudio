// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The pages of task.json in the window of a project: its observations, actions and rewards, and what changes them.
 */
#include "project_window.hpp"

#include "form_panel.hpp"
#include "open_file.hpp"
#include "project_window_parts.hpp"
#include "reward_view.hpp"
#include "studio_icons.hpp"
#include "task_dialog.hpp"
#include "task_header.hpp"
#include "task_view.hpp"
#include "train_settings_view.hpp"
#include "training_dashboard_view.hpp"

#include "ppokit/editor/algorithm_catalog.hpp"
#include "ppokit/editor/curriculum_builder.hpp"
#include "ppokit/editor/file_texts.hpp"
#include "ppokit/editor/reward_estimate.hpp"
#include "ppokit/editor/task_actions.hpp"
#include "ppokit/editor/task_edit.hpp"
#include "ppokit/editor/task_rewards.hpp"
#include "ppokit/editor/train_settings_document.hpp"
#include "ppokit/editor/train_start.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "ppokit/schema/train_schema.hpp"

#include <imgui.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace ppokit::studio {

void ProjectWindow::ReadRewardWeights()
{
    std::error_code error;
    std::filesystem::file_time_type const written = std::filesystem::last_write_time(project_.Task(), error);
    if (!task_ || error || written == taskWrittenAt_) return;
    taskWrittenAt_ = written;
    try
    {
        std::vector<schema::RewardChannel> rewards = schema::LoadTaskSchema(project_.Task()).rewards;
        // Another list of rewards is another task: it takes the project to be opened again.
        bool const same = std::equal(rewards.begin(), rewards.end(), task_->rewards.begin(), task_->rewards.end(),
            [](schema::RewardChannel const& left, schema::RewardChannel const& right) { return left.name == right.name; });
        if (same) task_->rewards = std::move(rewards);
    }
    catch (std::exception const&)
    {
        // Being edited: read again once it is written.
    }
}

bool ProjectWindow::ChangeRewardWeight(std::string const& channel, double weight)
{
    Poll();
    if (ConfigurationLocked())
    {
        Report("A program is running: change the weights in Training > Progress.", true);
        return false;
    }
    try
    {
        CheckTaskWrite();
        editor::SaveRewardWeight(project_, channel, weight, weightBefore_.empty() ? &TaskText() : &weightBefore_);
        // Enter on an unchanged weight may have written nothing. Only adopt a matching task.
        if (!task_ || !SameTaskOnDisk()) readAgainAt_.reset();
        trainStartReadAt_.reset();
    }
    catch (std::exception const& error)
    {
        readAgainAt_.reset();
        Report(error.what(), true);
        return false;
    }
    return true;
}

void ProjectWindow::CheckTaskWrite() const
{
    if (!projectError_.empty()) throw std::runtime_error("Fix the project file before editing the task.");
    editor::CheckTaskProject(project_, projectOnDisk_);
}

bool ProjectWindow::EnvironmentOutdated() const
{
    return compiledEnvironment_.Outdated(task_);
}

bool ProjectWindow::ChangeActionMap(std::vector<std::string> const& groups, std::string const& map)
{
    if (ConfigurationLocked())
    {
        Report("Stop the running process before changing the task contract.", true);
        return false;
    }
    try
    {
        CheckTaskWrite();
        compiledEnvironment_.NoteContract(task_);
        std::string before = editor::SaveActionMap(project_, groups, map,
            actionMapSource_.empty() ? &TaskText() : &actionMapSource_);
        TakeTask();
        if (before == TaskText()) return true;
        actionMapBefore_ = std::move(before);
        actionMapAfter_ = TaskText();
    }
    catch (std::exception const& error)
    {
        Report(std::string("task.json was not changed: ") + error.what(), true);
        return false;
    }
    Report("task.json saved: actions mapped with " + map + "."
        + (EnvironmentOutdated() ? " The Training page says how to build the environment again." : ""), false);
    return true;
}

bool ProjectWindow::CanUndoActionMap() const
{
    return !actionMapAfter_.empty() && TaskText() == actionMapAfter_;
}

bool ProjectWindow::UndoActionMap()
{
    if (ConfigurationLocked() || !CanUndoActionMap()) return false;
    try
    {
        CheckTaskWrite();
        compiledEnvironment_.NoteContract(task_);
        if (!editor::UndoTaskChange(project_, actionMapBefore_, actionMapAfter_))
        {
            Report("task.json changed since: nothing was undone.", true);
            return false;
        }
        TakeTask();
    }
    catch (std::exception const& error)
    {
        Report(std::string("task.json was not changed: ") + error.what(), true);
        return false;
    }
    actionMapAfter_.clear();
    Report("task.json is back as it was.", false);
    return true;
}

void ProjectWindow::DrawActionMapUndo()
{
    if (!CanUndoActionMap()) return;
    ImGui::BeginDisabled(ConfigurationLocked());
    if (ImGui::TextLink("Undo the change of task.json###undo-action-map")) (void)UndoActionMap();
    ImGui::EndDisabled();
}

void ProjectWindow::AskActionMap(std::vector<std::string> groups, std::string map)
{
    actionMapSource_ = TaskText();
    actionMapGroups_ = std::move(groups);
    actionMap_ = std::move(map);
    actionMapAsked_ = !actionMapGroups_.empty();
}

void ProjectWindow::DrawActionMapConfirmation()
{
    std::string const title = "Use " + actionMap_ + " at the limits?###action-map";
    if (std::exchange(actionMapAsked_, false)) OpenDialog(title.c_str());
    if (!BeginDialog(title.c_str())) return;
    std::string names;
    for (std::string const& group : actionMapGroups_) names += (names.empty() ? "'" : ", '") + group + "'";
    ImGui::TextWrapped("Changes %s in task.json. You can undo it.", names.c_str());
    if (!compiledEnvironment_.Library().empty()) ImGui::TextWrapped("Build the environment again before running the project.");
    DrawTaskModelImpact(project_);
    FormAnswer const answer = FormButtons({"Change", StudioIcon::Check});
    if (answer == FormAnswer::Accept) ChangeActionMap(actionMapGroups_, actionMap_);
    if (answer != FormAnswer::None)
    {
        actionMapSource_.clear();
        CloseDialog();
    }
    EndDialog();
}

EnvironmentCheckModel ProjectWindow::CheckShown() const
{
    EnvironmentCheckModel check;
    check.offered = TrainsWithRunner();
    check.running = environmentCheck_.Running();
    check.refusal = !task_ ? "The check needs a valid task.json first." : notBuilt_ ? NotBuiltTooltip : nullptr;
    check.report = environmentCheck_.Report() ? &*environmentCheck_.Report() : nullptr;
    return check;
}

TaskModel ProjectWindow::TaskShown() const
{
    TaskModel model;
    model.header.check = CheckShown();
    if (!task_) return model; // The first line of the page says why (DrawSectionIssues).
    model.header.addsCurriculum = !task_->scenario.empty() && TrainsWithRunner() && !project_.HasDeclaredCurriculum();
    model.header.curriculumRefusal = ConfigurationLocked() ? TaskLocked : nullptr;
    model.task = &*task_;
    model.blocked = TaskEditBlocked();
    model.locked = ConfigurationLocked();
    model.maps = actionMaps_;
    model.mapUndo = CanUndoActionMap();
    model.facts = {project_.Task().u8string(), project_.environmentLibrary, project_.networkLibrary, HasPage(Section::Curriculum)};
    return model;
}

RewardModel ProjectWindow::RewardsShown()
{
    RewardModel model;
    model.editable = TrainsWithRunner();
    model.running = Running();
    model.probe = randomPlay_.Result() ? &*randomPlay_.Result() : nullptr;
    model.refused = randomPlay_.Refused();
    model.gamma = TrainingGamma();
    // The training that runs has taken those that waited.
    model.pending = running_ == schema::ProjectCommand::Train ? waitingWeights_.kept : waitingWeights_.Text();
    return model;
}

void ProjectWindow::Answer(TaskAction action)
{
    switch (action)
    {
    case TaskAction::None:
        break;
    case TaskAction::Check:
        environmentCheck_.Start(schema::FindProgram(project_, schema::ProjectCommand::Train, programs_),
            project_.manifestName.empty() ? project_.root : project_.Manifest());
        checkAsked_ = true; // Also from its own dialog, to play again: it is open already then.
        break;
    case TaskAction::Stop:
        environmentCheck_.Stop();
        break;
    case TaskAction::OpenFile:
        if (!OpenWithDefaultProgram(project_.Task())) Report("No program opens " + project_.Task().u8string() + ".", true);
        break;
    case TaskAction::AddCurriculum:
        AddCurriculum();
        break;
    }
}

void ProjectWindow::Answer(TaskClick click)
{
    Answer(click.header);
    if (click.edit) taskDialog_.emplace(std::move(*click.edit), TaskText());
    if (!click.mapOf.empty()) AskActionMap({click.mapOf}, click.map);
    if (click.undoMap) (void)UndoActionMap();
    if (click.curriculum) OpenCurriculum();
}

void ProjectWindow::Answer(RewardClick click)
{
    Answer(click.header);
    if (click.edit) taskDialog_.emplace(std::move(*click.edit), TaskText());
    if (click.keepLongest) KeepLongestEpisode();
    // A click can deactivate one weight and activate the next in either row order.
    // Commit against the outgoing snapshot before recording the new field's starting point.
    if (!click.changed.empty()) ChangeRewardWeight(click.changed, rewardView_.weight);
    if (click.left)
    {
        rewardView_.typed.clear();
        weightBefore_.clear();
    }
    if (click.entered) weightBefore_ = TaskText();
    if (click.evaluation) section_ = Section::Evaluation;
    if (click.progress)
    {
        section_ = Section::Run;
        dashboard_->SelectTab(TrainingDashboardView::Tab::Rewards);
    }
}

void ProjectWindow::DrawTask()
{
    TaskModel const model = TaskShown();
    if (section_ == Section::Task) Answer(DrawObservations(model, taskView_));
    else if (section_ == Section::Actions) Answer(DrawActions(model, taskView_));
    else
    {
        if (task_) ProbeRewards();
        Answer(DrawRewards(model, taskView_, RewardsShown(), rewardView_));
    }
    Answer(DrawEnvironmentCheck(CheckShown(), std::exchange(checkAsked_, false)));
    // A successful submission can invalidate every reference held by a row. Do it last.
    DrawTaskDialog();
}

void ProjectWindow::AddCurriculum()
{
    try
    {
        editor::CreateCurriculum(project_, *task_, projectOnDisk_);
        projectOnDisk_ = editor::TextsOnDisk({project_.Manifest()});
        OpenCurriculum();
        Report("Curriculum created and enabled.", false);
    }
    catch (std::exception const& error)
    {
        Report(std::string("Cannot create curriculum: ") + error.what(), true);
    }
}

char const* ProjectWindow::TaskEditBlocked() const noexcept
{
    if (ConfigurationLocked()) return TaskLocked;
    if (!projectError_.empty()) return "Fix the project file before editing the task.";
    if (Unsaved()) return "Save or revert the other changes of the project first.";
    return nullptr;
}

void ProjectWindow::DrawTaskDialog()
{
    if (!taskDialog_ || !task_) return;
    auto const result = taskDialog_->Draw(project_, *task_, projectOnDisk_, TaskEditBlocked());
    if (result == TaskDialog::Result::Editing) return;
    if (result == TaskDialog::Result::Saved)
    {
        auto const& entry = taskDialog_->Entry();
        if (!entry.remove) taskView_.savedRow = entry.name;
        if (editor::ChangesTaskContract(entry)) compiledEnvironment_.NoteContract(task_);
        Reload();
        trainStartReadAt_.reset();
        overviewReadAt_.reset();
        Report(std::string(entry.remove ? "Deleted '" : "Saved '") + entry.name + "'.", false);
    }
    taskDialog_.reset();
    readAgainAt_.reset();
}

ProjectWindow::WaitingWeights ProjectWindow::ReadWaitingWeights() const
{
    WaitingWeights waiting;
    if (!task_) return waiting;
    for (editor::RewardWeightChange const& change :
        editor::RewardWeightChanges(project_, *task_, trainStartMode_ == editor::TrainStart::Fresh))
    {
        char weights[64];
        if (change.taken && change.trained) std::snprintf(weights, sizeof weights, " %g (now %g)", change.wanted, *change.trained);
        else std::snprintf(weights, sizeof weights, " %g", change.taken ? change.wanted : *change.trained);
        std::string& text = change.taken ? waiting.taken : waiting.kept;
        text += (text.empty() ? "" : ", ") + change.label + weights;
    }
    if (!waiting.taken.empty()) waiting.taken = "At the next Train: " + waiting.taken + ".";
    if (!waiting.kept.empty()) waiting.kept = "The training keeps " + waiting.kept + ".";
    return waiting;
}

void ProjectWindow::KeepLongestEpisode()
{
    std::size_t const steps = static_cast<std::size_t>(rewardView_.longestEpisode);
    try
    {
        // The measured one is not kept: it follows the game when its time limit changes.
        editor::SaveLongestEpisode(project_,
            randomPlay_.Result() && steps == randomPlay_.Result()->longestEpisode ? std::nullopt : std::optional<std::size_t>(steps));
    }
    catch (std::exception const& error)
    {
        Report(error.what(), true);
    }
}

double ProjectWindow::TrainingGamma() const
{
    if (training_)
    {
        editor::TrainSettingsDocument const& settings = training_->Document();
        if (editor::AlgorithmEntry const* const algorithm = settings.Algorithm())
        {
            for (std::size_t index = 0; index < algorithm->count; ++index)
            {
                if (std::string_view(algorithm->specs[index].name) == "gamma") return settings.OwnValue(index);
            }
        }
        return settings.Values()[core::PpoParameter::Gamma];
    }
    try
    {
        return schema::LoadTrainingPlan(project_.Training()).Settings().gamma;
    }
    catch (std::exception const&)
    {
        return core::PpoParameterValues{}[core::PpoParameter::Gamma];
    }
}

void ProjectWindow::PollRewardProbe()
{
    if (!randomPlay_.Poll()) return;
    rewardView_.longestEpisode = static_cast<double>(editor::SavedLongestEpisode(project_).value_or(randomPlay_.Result()->longestEpisode));
}

void ProjectWindow::ProbeRewards()
{
    if (!randomPlay_.Due() || !TrainsWithRunner() || Running()) return;
    if (notBuilt_) randomPlay_.ForgetResult();
    else randomPlay_.Measure(project_, programs_);
}

bool ProjectWindow::ChangeActionKind(std::string const& group, editor::ActionKind const& kind)
{
    if (ConfigurationLocked())
    {
        Report("Stop the running process before changing the task contract.", true);
        return false;
    }
    if (Unsaved())
    {
        Report("Save the project's changes before changing the kind of an action: the project is reloaded.", true);
        return false;
    }
    try
    {
        CheckTaskWrite();
        compiledEnvironment_.NoteContract(task_);
        editor::SaveActionKind(project_, group, kind, &TaskText());
    }
    catch (std::exception const& error)
    {
        Report(std::string("task.json was not changed: ") + error.what(), true);
        return false;
    }
    Reload();
    Report("task.json saved: '" + group + "' is now " + editor::ActionKindLabel(kind.head)
            + ". Rebuild the environment library and give the actor its " + schema::ActionHeadName(kind.head)
            + "_head node before training.",
        false);
    return true;
}

} // namespace ppokit::studio
