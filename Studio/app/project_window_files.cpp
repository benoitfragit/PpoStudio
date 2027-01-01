// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The files of the project in its window: read, read again when another program changes them, and saved.
 */
#include "project_window.hpp"

#include "evaluation_view.hpp"
#include "graph_editor_view.hpp"
#include "project_window_parts.hpp"
#include "scenario_view.hpp"
#include "time_machine_view.hpp"
#include "train_settings_view.hpp"
#include "training_dashboard_view.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/file_texts.hpp"
#include "ppokit/editor/graph_document.hpp"
#include "ppokit/editor/program_failure.hpp"
#include "ppokit/editor/seed_trial.hpp"
#include "ppokit/editor/task_actions.hpp"
#include "ppokit/schema/policy_reference.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace ppokit::studio {
namespace {

/** @brief The answer of a page to a Save, for a line that already says what was not saved. */
std::string WithoutNotSaved(std::string const& status)
{
    constexpr std::string_view Start = "Not saved: ";
    return status.rfind(Start, 0) == 0 ? status.substr(Start.size()) : status;
}

/** @brief The section whose view shows the part of the project a remark is about. */
ProjectWindow::Section SectionOf(schema::ProjectPart part) noexcept
{
    switch (part)
    {
    case schema::ProjectPart::Task:
        return ProjectWindow::Section::Task;
    case schema::ProjectPart::Network:
        return ProjectWindow::Section::Network;
    case schema::ProjectPart::Settings:
        return ProjectWindow::Section::Environment;
    case schema::ProjectPart::Curriculum:
        return ProjectWindow::Section::Curriculum;
    case schema::ProjectPart::Training:
        return ProjectWindow::Section::Training;
    case schema::ProjectPart::Evaluation:
        return ProjectWindow::Section::Evaluation;
    case schema::ProjectPart::Program:
        break;
    }
    // The program belongs to the project as a whole.
    return ProjectWindow::Section::Overview;
}

/**
 * @brief A remark of the project check as a problem. A remark reads "<what is wrong>: <what
 *        follows from it>."; the first part is the summary, the second the detail.
 */
ViewProblem ProblemOf(std::string const& remark)
{
    std::size_t const colon = remark.find(": ");
    if (colon == std::string::npos || colon + 2 >= remark.size())
    {
        return {remark, {}};
    }
    std::string detail = remark.substr(colon + 2);
    detail[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(detail[0])));
    return {remark.substr(0, colon) + ".", std::move(detail)};
}

} // namespace

void ProjectWindow::Open()
{
    openIssues_.clear();
    if (!projectError_.empty()) ReportUnreadable(Section::Task, "project.json", projectError_);
    for (schema::ProjectRemark const& remark : schema::CheckProjectParts(project_))
    {
        // "No suite yet" is what the page of the evaluation shows then.
        openIssues_.push_back({SectionOf(remark.part), ProblemOf(remark.message), remark.part == schema::ProjectPart::Evaluation});
    }
    try { references_ = schema::LoadPolicyReferences(project_.root); }
    catch (std::exception const& error)
    {
        ReportUnreadable(Section::Evaluation, "The policy references of the project", error.what());
    }
    // What a former reading built is kept, with its unsaved changes: only what is missing is read.
    if (!task_ && std::filesystem::exists(project_.Task()))
    {
        try
        {
            ReadTaskSnapshot();
            // The training settings read without the task did not know whether it is a team.
            if (training_ && !training_->Dirty()) training_.reset();
        }
        catch (std::exception const& error)
        {
            ReportUnreadable(Section::Task, "task.json", error.what());
        }
    }
    // A task.json being written does not read for a moment: the choice of the user stays.
    if (task_) launchSettings_.ConfigureProbes(project_, task_->maximumAgents);
    launchSettings_.ConfigureHistory(project_);
    // A project that needs a network and has none yet opens on an empty drawing: Save writes the file.
    if (task_ && !network_ && (std::filesystem::exists(project_.Network()) || ReadsNetworkFile()))
    {
        try
        {
            editor::GraphDocument document = OpenGraphDocument(project_.Network(), project_.NetworkLayout());
            document.SetTeamCriticRequired(ReadsNetworkFile());
            network_ = std::make_unique<GraphEditorView>(*task_, std::move(document),
                GraphFiles{project_.Network(), project_.NetworkLayout()});
            network_->SetComponentFolder(project_.Components());
            if (!project_.networkEditable)
            {
                network_->SetReadOnly("This network is compiled into the program: it is shown here to read. "
                                      "Changing it needs a change of the program.");
            }
        }
        catch (std::exception const& error)
        {
            ReportUnreadable(Section::Network, "network.json", error.what());
        }
    }
    // An explicitly declared native learner owns its settings even if an old training.json
    // is still present. Never show an editor whose values are ignored by the runtime.
    bool const ownSettings = !project_.learnerSettings.empty()
        || (!project_.settings.empty() && !std::filesystem::exists(project_.Training()));
    try
    {
        if (!ownSettings && !training_)
        {
            bool const separateTeamNetworks = task_ && task_->maximumAgents > 1
                && std::filesystem::path(project_.networkLibrary).stem() == "ppokit_graph_network";
            training_ = std::make_unique<TrainSettingsView>(project_.Training(), separateTeamNetworks);
            std::vector<editor::SeedTrialInput> inputs;
            std::vector<std::filesystem::path> files{
                project_.Training(), project_.Task(), project_.Network(), project_.Evaluations(), project_.root / "project.json"};
            if (!project_.externalCurriculum.empty()) files.push_back(project_.root / project_.externalCurriculum);
            // A rebuilt game or network is another project too.
            for (std::string const& library : {project_.environmentLibrary, project_.networkLibrary})
                for (std::filesystem::path const& file : schema::LocalLibraryFiles(project_, library)) files.push_back(file);
            for (std::filesystem::path const& file : files)
                inputs.push_back({file, file.lexically_relative(project_.root)});
            training_->ShowTune(project_.Checkpoints(), std::move(inputs));
        }
    }
    catch (std::exception const& error)
    {
        ReportUnreadable(Section::Training, "training.json", error.what());
    }
    if (training_ && task_) training_->SetTask(*task_);
    if (task_ && !evaluation_)
    {
        try
        {
            evaluation_ = std::make_unique<EvaluationView>(
                project_.Evaluations(), project_.Checkpoints(), task_->metrics, references_);
            evaluation_->SetProject({project_.TrainingPolicy(), project_.LatestCheckpoint()}, project_.name);
            evaluation_->SetWatchAvailable(task_->world && !compiledEnvironment_.Library().empty()
                && std::filesystem::path(schema::CommandExecutable(project_, schema::ProjectCommand::Evaluate)).stem() == "ppokit-run");
            evaluation_->SelectSuite(suiteShown_);
        }
        catch (std::exception const& error)
        {
            ReportUnreadable(Section::Evaluation, "The evaluation suites (eval/)", error.what());
        }
    }
    if (!dashboard_)
    {
        dashboard_ = std::make_unique<TrainingDashboardView>(project_.Journal(), project_.Checkpoints(), project_);
    }
}

bool ProjectWindow::DropPagesOfChangedFiles()
{
    // While a program runs, the pages show what it was started with.
    if (ConfigurationLocked())
    {
        return false;
    }
    bool dropped = false;
    // First: the pages below may all be forgotten, and the drawing with them.
    if (network_ && (!network_->Dirty() || network_->FileRemoved()) && network_->ChangedOnDisk())
    {
        if (!std::filesystem::exists(project_.Network()) && project_.networkEditable)
        {
            network_->KeepWithoutFile(); // The drawing on the page may be the last copy.
        }
        else if (!network_->FileRemoved() || NetworkFileReads())
        {
            network_.reset();
            dropped = true;
        }
    }
    // A modal owns the bytes the user started from, including if an external editor removes the task.
    if (taskDialog_ || !actionMapSource_.empty()) return dropped;
    if (ReadChangedProject()) return true;
    if (task_ && editor::TextsOnDisk({project_.Task()}) != taskOnDisk_ && !scenario_->Dirty() && !SameTaskOnDisk())
    {
        // Every page holds the task it was built for.
        if (!Unsaved())
        {
            ForgetPages();
            return true;
        }
        // Changes wait to be saved: they stay, and the pages that judge the task judge the new one.
        dropped = TakeTaskChangedOutside() || dropped;
    }
    if (training_ && !training_->Dirty() && training_->ChangedOnDisk())
    {
        training_.reset();
        dropped = true;
    }
    if (evaluation_ && !evaluation_->Dirty() && evaluation_->ChangedOnDisk())
    {
        suiteShown_ = evaluation_->SelectedSuite();
        evaluation_.reset();
        dropped = true;
    }
    return dropped;
}

bool ProjectWindow::ReadChangedProject()
{
    editor::FileTexts texts = editor::TextsOnDisk({project_.Manifest()});
    if (texts == projectOnDisk_ || Unsaved()) return false;
    projectOnDisk_ = std::move(texts);
    schema::Project changed;
    try
    {
        changed = schema::LoadProject(project_.manifestName.empty() ? project_.root : project_.Manifest());
        projectError_.clear();
    }
    catch (std::exception const& error)
    {
        // The project goes on as it was last read, with the reason on screen until the file reads.
        projectError_ = error.what();
        return true;
    }
    project_ = std::move(changed);
    ForgetPages();
    dashboard_.reset();
    timeMachine_ = std::make_unique<TimeMachineView>(project_.Checkpoints());
    scenario_->ReadProject(programs_);
    overviewReadAt_.reset();
    curriculumReadAt_.reset();
    return true;
}

bool ProjectWindow::SameTaskOnDisk()
{
    editor::FileTexts texts = editor::TextsOnDisk({project_.Task()});
    try
    {
        if (texts.empty() || taskOnDisk_.empty()
            || WithoutRewardWeights(texts.begin()->second) != WithoutRewardWeights(TaskText()))
        {
            return false;
        }
        // Keep the draft and its conflict snapshot in sync even when a writer restored the timestamp.
        task_->rewards = schema::ParseTaskSchema(texts.begin()->second, project_.Task().filename().u8string()).rewards;
        trainStartReadAt_.reset();
    }
    catch (std::exception const&)
    {
        return false;
    }
    taskOnDisk_ = std::move(texts);
    return true;
}

void ProjectWindow::ReadAgain()
{
    readAgainAt_ = std::chrono::steady_clock::now();
    Open();
    ApplyEditingPolicy();
    trainStartReadAt_.reset();
    if (fileRefused_ && openIssues_.empty())
    {
        // The file a program refused was repaired: what the status said of it no longer holds.
        Report({}, false);
    }
}

void ProjectWindow::ReportUnreadable(Section section, std::string const& file, std::string const& error)
{
    openIssues_.push_back({section, {file + " cannot be read.",
        editor::PlainReason(error) + ". Fix the file and save it: it is read again at once."}});
    // Read again every second until it is repaired: the Console keeps each error once.
    std::string line = "! " + file + ": " + error;
    if (std::find(unreadableSaid_.begin(), unreadableSaid_.end(), line) == unreadableSaid_.end())
    {
        console_.Add(line);
        unreadableSaid_.push_back(std::move(line));
    }
}

void ProjectWindow::Reload()
{
    ForgetPages();
    Open();
}

void ProjectWindow::ForgetPages()
{
    // The views hold the task they were built for: none may outlive it.
    environmentCheck_.Stop();
    scenario_->StopStageCheck();
    if (evaluation_) suiteShown_ = evaluation_->SelectedSuite();
    network_.reset();
    training_.reset();
    evaluation_.reset();
    task_.reset();
    randomPlay_.Forget();
}

bool ProjectWindow::Unsaved() const noexcept
{
    return (network_ && network_->Dirty()) || (training_ && training_->Dirty())
        || (evaluation_ && evaluation_->Dirty()) || scenario_->Dirty();
}

bool ProjectWindow::SaveAll()
{
    if (ConfigurationLocked())
    {
        Report("Stop the running process before saving project changes.", true);
        return false;
    }
    if (scenario_->Dirty() && !scenario_->Save())
    {
        Report(scenario_->Status(), true);
        // The page says the same: the line goes when the page says something else (a Revert, a Save).
        curriculumSaid_ = CurriculumSaid::SaveAnswer;
        return false;
    }
    if (network_ && network_->Dirty() && !network_->Save())
    {
        Report("network.json was not saved: see the Network page.", true);
        return false;
    }
    // A training needs a training.json to be compared and repeated: one is made with the defaults shown.
    std::error_code unknown;
    if (training_ && (training_->Dirty() || !std::filesystem::exists(project_.Training(), unknown)) && !training_->Save())
    {
        Report("training.json was not saved: " + WithoutNotSaved(training_->Status()), true);
        return false;
    }
    if (evaluation_ && evaluation_->Dirty() && !evaluation_->Save())
    {
        Report("The evaluation suites were not saved: " + evaluation_->Status(), true);
        return false;
    }
    return true;
}

ProjectWindow::LeaveQuestion ProjectWindow::UnsavedQuestion() const
{
    LeaveQuestion question;
    bool const network = network_ && network_->Dirty();
    if (network)
    {
        std::size_t const count = std::max<std::size_t>(1, network_->UnsavedChanges().size());
        std::string line = std::to_string(count) + (count == 1 ? " change to " : " changes to ")
            + project_.Network().filename().string() + (count == 1 ? " is not saved" : " are not saved");
        std::string const changes = network_->UnsavedChangesText();
        question.lines.push_back(line + (changes.empty() ? "." : ": " + changes + "."));
        if (!network_->LastValidation().valid)
        {
            question.lines.push_back("This network has a problem: Save keeps it as a draft that cannot train yet.");
        }
    }
    std::size_t const networkLines = question.lines.size();
    if (scenario_->EnvironmentDirty())
    {
        question.lines.push_back("The scenario settings have unsaved changes.");
    }
    if (scenario_->CurriculumDirty())
    {
        question.lines.push_back("The curriculum has unsaved changes.");
    }
    if (training_ && training_->Dirty())
    {
        question.lines.push_back("training.json has unsaved changes.");
    }
    if (evaluation_ && evaluation_->Dirty())
    {
        question.lines.push_back("The evaluation suites (eval/) have unsaved changes.");
    }
    bool const onlyNetwork = network && question.lines.size() == networkLines;
    question.title = onlyNetwork ? "Save the network before leaving?" : "Save the project before leaving?";
    return question;
}

bool ProjectWindow::NetworkFileReads()
{
    std::string reason = "network.json is no longer there";
    try
    {
        if (std::filesystem::exists(project_.Network()))
        {
            (void)OpenGraphDocument(project_.Network(), project_.NetworkLayout());
            return true;
        }
    }
    catch (std::exception const& error)
    {
        reason = "network.json cannot be read (" + editor::PlainReason(error.what()) + ")";
    }
    network_->ShowMessage(reason + ": the drawing is kept.");
    return false;
}

void ProjectWindow::TakeNetworkFile()
{
    if (!NetworkFileReads()) return;
    auto drawing = std::move(network_);
    ReadAgain();
    // Written again, or removed, since the check above.
    if (!network_ || !std::filesystem::exists(project_.Network())) network_ = std::move(drawing);
    else network_->ShowMessage("network.json opened.");
}

bool ProjectWindow::ReadsNetworkFile() const
{
    return TrainsWithRunner() && project_.networkEditable
        && std::filesystem::path(project_.networkLibrary).stem() == "ppokit_graph_network";
}

std::string const& ProjectWindow::TaskText() const
{
    static std::string const none;
    return taskOnDisk_.empty() ? none : taskOnDisk_.begin()->second;
}

void ProjectWindow::ReadTaskSnapshot()
{
    auto texts = editor::TextsOnDisk({project_.Task()});
    if (texts.empty()) throw std::runtime_error("The task file could not be read.");
    task_ = schema::ParseTaskSchema(texts.begin()->second, project_.Task().filename().u8string());
    taskOnDisk_ = std::move(texts);
    actionMaps_.clear();
    for (schema::ActionGroup const& group : task_->actions)
        actionMaps_.push_back(group.head == schema::ActionHead::Gaussian ? editor::ActionMapOf(TaskText(), group.name) : std::string());
}

void ProjectWindow::TakeTask()
{
    randomPlay_.Forget();
    environmentCheck_.Stop();
    ReadTaskSnapshot();
    if (network_) network_->SetTask(*task_);
    if (training_) training_->SetTask(*task_);
    overviewReadAt_.reset();
}

bool ProjectWindow::TakeTaskChangedOutside()
{
    schema::TaskSchema changed;
    try
    {
        changed = schema::LoadTaskSchema(project_.Task());
    }
    catch (std::exception const&)
    {
        return false; // Being edited: read again once it is written.
    }
    if (evaluation_ && evaluation_->Dirty()) return false;
    // Only the way the actions are written may differ: with other observations or actions the network is another one.
    if (changed.observation.size != task_->observation.size || changed.actionSize != task_->actionSize
        || changed.maximumAgents != task_->maximumAgents)
    {
        return false;
    }
    TakeTask();
    // The tests are judged on the metrics of the task: their page, with nothing to save, is read again.
    if (evaluation_) suiteShown_ = evaluation_->SelectedSuite();
    evaluation_.reset();
    return true;
}

} // namespace ppokit::studio
