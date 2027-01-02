// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief What the next Train, Evaluate or Play would do, and what keeps it from starting, with its repair.
 */
#include "project_window.hpp"

#include "demonstration_panel.hpp"
#include "evaluation_view.hpp"
#include "graph_editor_view.hpp"
#include "launch_settings.hpp"
#include "project_window_parts.hpp"
#include "scenario_view.hpp"
#include "train_settings_view.hpp"
#include "training_dashboard_view.hpp"
#include "view_layout.hpp"

#include "ppokit/artifacts/artifact.hpp"
#include "ppokit/component/native_module.hpp"
#include "ppokit/core/imitation_settings.hpp"
#include "ppokit/editor/algorithm_catalog.hpp"
#include "ppokit/editor/algorithm_readiness.hpp"
#include "ppokit/editor/curriculum_document.hpp"
#include "ppokit/editor/evaluation_document.hpp"
#include "ppokit/editor/graph_document.hpp"
#include "ppokit/editor/imitation_progress.hpp"
#include "ppokit/editor/program_failure.hpp"
#include "ppokit/editor/task_actions.hpp"
#include "ppokit/editor/train_start.hpp"
#include "ppokit/editor/trained_agents.hpp"
#include "ppokit/eval/best_store.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace ppokit::studio {
namespace {

/** @brief The component libraries network.json names ("components"); none when it does not read. */
std::vector<std::string> NetworkComponents(std::filesystem::path const& network)
{
    std::vector<std::string> components;
    std::ifstream stream(network);
    nlohmann::json const json = nlohmann::json::parse(stream, nullptr, false);
    if (!json.is_object() || !json.contains("components") || !json.at("components").is_array())
    {
        return components;
    }
    for (nlohmann::json const& component : json.at("components"))
    {
        if (component.is_string())
        {
            components.push_back(component.get<std::string>());
        }
    }
    return components;
}

} // namespace

void ProjectWindow::VerifyLaunchCompatibility(schema::ProjectCommand command,
    std::vector<std::string> const& arguments) const
{
    if (!task_ || !std::filesystem::is_regular_file(project_.Network())) return;
    std::filesystem::path artifact;
    if (command != schema::ProjectCommand::Train)
        artifact = editor::SelectedAgentFile(project_, command, arguments, agents_, references_);
    else if (std::find(arguments.begin(), arguments.end(), "--fresh") == arguments.end()) artifact = project_.LatestCheckpoint();
    if (artifact.empty() || !std::filesystem::is_regular_file(artifact)) return;
    std::ifstream stream(artifact, std::ios::binary);
    std::string line;
    // A checkpoint in the program's own format is not PPOKit's to check.
    if (!std::getline(stream, line) || !artifacts::IsArtifactHeaderLine(line)) return;
    artifacts::ArtifactHeader const header = artifacts::ReadArtifactHeader(artifact);
    if (header.identity.backend != "graph") return;
    auto const graphs = schema::LoadBlockGraph(project_.Network(), *task_);
    artifacts::RequireCompatible(header.identity,
        schema::ArtifactIdentityOf(*task_, graphs, header.identity.backend), artifact.filename().u8string());
}

void ProjectWindow::RefreshTrainStart()
{
    trainStartReadAt_ = std::chrono::steady_clock::now();
    trainStart_.clear();
    waitingWeights_ = {};
    curriculumCompleted_ = false;
    ReadRewardWeights();
    bool const wasNotBuilt = notBuilt_;
    notBuilt_ = NotBuilt();
    evaluationNotBuilt_ = NotBuilt(schema::ProjectCommand::Evaluate);
    playNotBuilt_ = NotBuilt(schema::ProjectCommand::Inference);
    bool const wasOutdated = std::exchange(environmentOutdated_, EnvironmentOutdated());
    if (wasOutdated && !environmentOutdated_ && CanUndoActionMap())
        Report("The environment is built with the new actions.", false);
    if (wasNotBuilt && !notBuilt_ && status_ == NotBuiltStatus) Report({}, false);
    if (wasNotBuilt && !notBuilt_ && network_)
    {
        // Built in a terminal meanwhile: the libraries the network names are there now.
        network_->Revalidate();
    }
    // A training of this window or of a terminal may have saved its first agent: Evaluate and Play come back.
    agents_ = ReadAgents();
    agentsReadAt_ = trainStartReadAt_;
    trainStartMode_ = editor::TrainStart::Default;
    std::optional<std::vector<std::string>> const arguments =
        schema::CommandArguments(project_, schema::ProjectCommand::Train);
    bool const runner = TrainsWithRunner();
    computers_.Session().SetRunner(runner ? schema::FindProgram(project_, schema::ProjectCommand::Train, programs_) : std::filesystem::path());
    if (!arguments || !runner)
    {
        return;
    }
    if (std::exchange(freshForAlgorithm_, false) && launchSettings_.start == LaunchSettings::Start::Fresh)
    {
        // Asked for another algorithm: with the former one chosen again, its agent goes on.
        std::string const chosen = !training_ || training_->Document().Algorithm() == nullptr ? "ppo" : training_->Document().Algorithm()->name;
        if (AlgorithmToContinue() == chosen) launchSettings_.start = LaunchSettings::Start::Project;
        else freshForAlgorithm_ = true;
    }
    editor::TrainStart start = editor::TrainStartOf(*arguments, project_.environmentRunProfile);
    try
    {
        start = editor::TrainStartOf(launchSettings_.Arguments(schema::ProjectCommand::Train, *arguments), project_.environmentRunProfile);
    }
    catch (std::exception const&)
    {
        // Launch settings that cannot launch yet (an update budget of zero) say so themselves.
    }
    bool const asked = start == editor::TrainStart::Fresh || start == editor::TrainStart::Resume;
    if (!asked && training_ && training_->Document().Improves() && AlgorithmToContinue() == "imitation")
    {
        // The copy is where this training starts, not a training to continue: it makes an agent of its own.
        launchSettings_.start = LaunchSettings::Start::Fresh;
        freshForAlgorithm_ = true;
        start = editor::TrainStart::Fresh;
    }
    curriculumRuns_ = project_.RunsCommonCurriculum()
        && std::find(arguments->begin(), arguments->end(), "--no-curriculum") == arguments->end();
    trainStartMode_ = start;
    waitingWeights_ = ReadWaitingWeights();
    // Every stage passed and a Train that would continue: it has nothing left to train, and no caption promises a resume.
    curriculumCompleted_ = TrainContinuesCurriculum()
        && editor::ResumeOfCurriculum(project_).kind == editor::CurriculumResume::Kind::Completed;
    continuedAlgorithm_ = start == editor::TrainStart::Fresh ? std::string() : AlgorithmToContinue();
    trainStart_ = editor::DescribeTrainStart(editor::ReadTrainCheckpoint(project_.LatestCheckpoint()), start,
        curriculumCompleted_, training_ && training_->Document().Improves());
    if (std::string const weights = waitingWeights_.Text(); !weights.empty()) trainStart_ += (trainStart_.empty() ? "" : "\n") + weights;
}

std::string ProjectWindow::DropGoalWithoutTest(std::vector<std::string>& arguments) const
{
    auto const goal = std::find(arguments.begin(), arguments.end(), "--until-passed");
    if (!evaluation_ || goal == arguments.end() || std::next(goal) == arguments.end()) return {};
    auto const& suites = evaluation_->Document().Suites();
    auto const suite = std::find_if(suites.begin(), suites.end(),
        [&](editor::EditableSuite const& candidate) { return candidate.name == *std::next(goal); });
    if (suite != suites.end() && suite->duringTraining) return {};
    // Renamed, removed or taken off the training on the Evaluation page: the number of updates ends the training.
    std::string const name = *std::next(goal);
    arguments.erase(goal, std::next(goal, 2));
    return name;
}

std::optional<std::string> ProjectWindow::ContinueCurriculum(std::vector<std::string>& arguments) const
{
    // These choose themselves what the curriculum does: nothing saved is continued, another file
    // or another plan than the one of the file runs.
    if (editor::TrainChoosesCurriculum(arguments))
    {
        // The plan these make may no longer be the one of the checkpoint. ppokit-run, the only one
        // to know, then starts it again with the trained agent instead of refusing to train.
        auto const has = [&](char const* option) {
            return std::find(arguments.begin(), arguments.end(), option) != arguments.end();
        };
        if (!has("--fresh") && !has("--no-curriculum") && !has("--restart-curriculum"))
        {
            arguments.emplace_back("--restart-curriculum");
        }
        return std::string();
    }
    bool const named = std::find(arguments.begin(), arguments.end(), "--curriculum-stage") != arguments.end();
    // Kept while the curriculum was switched off or saved while it ran: the same progress, the same answer.
    editor::CurriculumResume const resume = editor::ResumeOfCurriculum(project_);
    if (resume.kind == editor::CurriculumResume::Kind::Completed && !named)
    {
        return std::nullopt;
    }
    if (resume.kind != editor::CurriculumResume::Kind::Changed)
    {
        return std::string();
    }
    // ppokit-run refuses the progress of a curriculum that changed: the agent is kept, and it
    // starts again at the stage named, else at the one the training had reached (the rule of
    // editor::ResumeOfCurriculumState, which ppokit-run applies itself).
    arguments.emplace_back("--restart-curriculum");
    if (named)
    {
        return " The curriculum changed: its stage starts again with the trained agent.";
    }
    return " " + editor::CurriculumRestartedText(resume);
}

bool ProjectWindow::TrainContinuesCurriculum() const
{
    std::optional<std::vector<std::string>> arguments = schema::CommandArguments(project_, schema::ProjectCommand::Train);
    if (!arguments || !TrainsWithRunner())
    {
        return false;
    }
    try
    {
        *arguments = launchSettings_.Arguments(schema::ProjectCommand::Train, std::move(*arguments));
    }
    catch (std::exception const&)
    {
        // Launch settings that cannot launch yet say so themselves.
        return false;
    }
    return !editor::TrainChoosesCurriculum(*arguments)
        && std::find(arguments->begin(), arguments->end(), "--curriculum-stage") == arguments->end();
}

bool ProjectWindow::RefuseBrokenCurriculum(std::vector<std::string> const& arguments)
{
    auto const has = [&](char const* option) {
        return std::find(arguments.begin(), arguments.end(), option) != arguments.end();
    };
    // Switched off, or another file runs: ppokit-run does not read this one.
    if (!project_.RunsCommonCurriculum() || has("--no-curriculum") || has("--curriculum"))
    {
        return false;
    }
    // A file repaired a moment ago counts for this launch.
    scenario_->ReloadCurriculumIfChanged();
    ViewProblem const problem = scenario_->CurriculumProblem();
    if (!problem.Any())
    {
        return false;
    }
    // The page shows the whole reason, with the link that opens the file.
    Show(Section::Curriculum);
    std::string const line = editor::LineOfReason(problem.detail);
    std::string summary = problem.summary;
    if (!line.empty() && !summary.empty() && summary.back() == '.')
    {
        summary.insert(summary.size() - 1, ", " + line);
    }
    Report("Nothing was started: " + summary + " Fix the file, then press Train (Environment > Curriculum).", true);
    curriculumSaid_ = CurriculumSaid::Unreadable;
    return true;
}

void ProjectWindow::DropStaleCurriculumStatus()
{
    switch (curriculumSaid_)
    {
    case CurriculumSaid::Nothing:
        return;
    case CurriculumSaid::Unreadable:
        // Read again every second until it is repaired, whatever the page shown.
        if (!curriculumReadAt_ || std::chrono::steady_clock::now() - *curriculumReadAt_ >= OverviewPeriod)
        {
            curriculumReadAt_ = std::chrono::steady_clock::now();
            scenario_->ReloadCurriculumIfChanged();
        }
        if (scenario_->CurriculumProblem().Any()) return;
        break;
    case CurriculumSaid::Completed:
        // True while the next Train would continue a training whose stages are all passed: looked
        // at again at once when the file changes (a save, a text editor), every second with the
        // checkpoint (RefreshTrainStart), and at every frame for the launch settings.
        if (scenario_->CurriculumRevision() != curriculumSaidAt_)
        {
            curriculumSaidAt_ = scenario_->CurriculumRevision();
            RefreshTrainStart();
        }
        if (curriculumCompleted_ && TrainContinuesCurriculum()) return;
        break;
    case CurriculumSaid::SaveAnswer:
        if (scenario_->Status() == status_) return;
        break;
    case CurriculumSaid::SwitchedOn:
        // "Train continues at stage 2" was said of the file as it was: a save answers for the file as it is.
        if (scenario_->CurriculumRevision() == curriculumSaidAt_) return;
        break;
    }
    Report({}, false);
}

bool ProjectWindow::HasCopy() const
{
    std::error_code unknown;
    runtime::RunLog const* const log = dashboard_ ? dashboard_->Log() : nullptr;
    return log != nullptr && editor::IsImitationJournal(*log) && std::filesystem::exists(project_.TrainingPolicy(), unknown);
}

editor::TrainedAgents ProjectWindow::ReadAgents() const
{
    std::vector<std::string> suites;
    if (evaluation_)
    {
        for (editor::EditableSuite const& suite : evaluation_->Document().Suites()) suites.push_back(suite.name);
    }
    // One suite refused closes the page: the BEST of the others is still there.
    else suites = editor::SuiteNames(project_, true);
    return editor::ReadTrainedAgents(project_, suites, references_);
}

std::string ProjectWindow::NoBestHelp(std::string const& suite) const
{
    // The BEST a suite keeps is also the one loaded for a suite that keeps none (editor::ChooseBest).
    std::vector<std::string> keeping;
    if (evaluation_)
    {
        for (editor::EditableSuite const& candidate : evaluation_->Document().Suites())
        {
            if (!candidate.ranking.empty()) keeping.push_back(candidate.name);
        }
    }
    return editor::NoBestText(suite, keeping);
}

std::string ProjectWindow::NothingToRun(schema::ProjectCommand command, std::string const& suite) const
{
    std::optional<std::vector<std::string>> arguments = schema::CommandArguments(project_, command);
    // A program of its own finds its agent itself.
    if (!arguments || std::filesystem::path(schema::CommandExecutable(project_, command)).stem() != "ppokit-run")
    {
        return {};
    }
    try
    {
        *arguments = launchSettings_.Arguments(command, std::move(*arguments));
    }
    catch (std::exception const&)
    {
        // Launch settings that cannot launch yet (a custom file not chosen) say so themselves.
        return {};
    }
    if (!suite.empty()) SelectSuite(*arguments, suite);
    std::vector<std::string> suites;
    std::vector<std::string> keeping;
    if (evaluation_)
    {
        for (editor::EditableSuite const& candidate : evaluation_->Document().Suites())
        {
            suites.push_back(candidate.name);
            if (!candidate.ranking.empty()) keeping.push_back(candidate.name);
        }
    }
    editor::MissingAgent const missing = editor::MissingAgentOf(project_, command, *arguments, suites, keeping, agents_);
    switch (missing.kind)
    {
    case editor::MissingAgent::Kind::NotTrained:
        return editor::TrainFirstHelp;
    case editor::MissingAgent::Kind::NoBest:
        return NoBestHelp(missing.suite);
    case editor::MissingAgent::Kind::SeveralBest:
        return editor::SeveralBestText(missing.candidates);
    case editor::MissingAgent::Kind::None:
        break;
    }
    return {};
}

std::string ProjectWindow::AlgorithmToContinue()
{
    std::error_code error;
    auto const written = std::filesystem::last_write_time(project_.LatestCheckpoint(), error);
    if (error) return {};
    // A checkpoint is read once: it may hold a large network.
    if (checkpointRead_ != written)
    {
        checkpointRead_ = written;
        checkpointAlgorithm_ = editor::AlgorithmOfCheckpoint(project_.LatestCheckpoint());
    }
    return checkpointAlgorithm_;
}

std::vector<std::string> ProjectWindow::MissingLibraries(schema::ProjectCommand command) const
{
    std::vector<std::string> missing;
    if (std::filesystem::path(schema::CommandExecutable(project_, command)).stem() != "ppokit-run")
    {
        // A command with a program of its own: it finds its libraries itself.
        return missing;
    }
    for (std::string const& name : {project_.environmentLibrary, project_.networkLibrary})
    {
        if (!name.empty() && schema::FindLibrary(project_, name, programs_).empty())
        {
            missing.push_back(name);
        }
    }
    for (std::string const& component : NetworkComponents(project_.Network()))
    {
        try
        {
            component::ResolveNativeModule(component, project_.root, "component library");
        }
        catch (std::exception const&)
        {
            missing.push_back(component);
        }
    }
    return missing;
}

bool ProjectWindow::RefuseWithoutLibraries(schema::ProjectCommand command)
{
    if (!NotBuilt(command))
    {
        return false;
    }
    // The Overview speaks for Train: a library that only another command misses is named here.
    Report(NotBuilt() ? std::string(NotBuiltStatus) : NotBuiltTooltip + std::string(" Missing: ") + MissingLibraries(command).front(), true);
    return true;
}

bool ProjectWindow::RefuseBrokenNetwork(char const* refused)
{
    // A network compiled into the program is only shown: the program does not read this file.
    if (!network_ || !project_.networkEditable)
    {
        return false;
    }
    // The libraries the network names may have been built since it was last checked.
    network_->Revalidate();
    std::string problem = network_->ValidationText();
    if (!network_->Dirty())
    {
        // Nothing of the editor would be written: what counts is the files the program reads,
        // which may have been changed outside the studio since the project was opened.
        std::optional<schema::TaskSchema> task;
        try
        {
            task = schema::LoadTaskSchema(project_.Task());
        }
        catch (std::exception const&)
        {
            return false; // Not a problem of the network: the program says it.
        }
        try
        {
            schema::BlockGraphSchema const graphs = schema::LoadBlockGraph(project_.Network(), *task);
            if (ReadsNetworkFile()) editor::RequireTeamCritic(graphs, *task);
            return false;
        }
        catch (std::exception const& error)
        {
            if (problem.empty()) problem = editor::PlainReason(error.what()) + ".";
        }
    }
    else if (problem.empty())
    {
        return false;
    }
    // The page says which block, with a link to it; the draft and its history stay as they are.
    Show(Section::Network);
    Report(std::string(refused) + (Unsaved() ? " and nothing was saved" : "") + ": the network has a problem. " + problem,
        true);
    // The sentence goes away with the problem it names, when the editor is the one that saw it.
    networkRefusal_ = network_->ValidationText();
    return true;
}

bool ProjectWindow::CanLaunch(schema::ProjectCommand command) const
{
    // Two trainings never write in one project.
    bool const taken = command == schema::ProjectCommand::Train && dashboard_ && dashboard_->TrainsElsewhere();
    return schema::CommandArguments(project_, command).has_value() && !ConfigurationLocked() && !viewer_.Closing() && !taken;
}

std::vector<std::string> ProjectWindow::NextArguments(schema::ProjectCommand command) const
{
    std::vector<std::string> const arguments =
        schema::CommandArguments(project_, command).value_or(std::vector<std::string>{});
    try
    {
        return launchSettings_.Arguments(command, arguments);
    }
    catch (std::exception const&)
    {
        // Launch settings that cannot launch yet say so themselves.
        return arguments;
    }
}

std::string ProjectWindow::BestPlayWouldShow() const
{
    std::vector<std::string> keeping;
    if (evaluation_)
    {
        for (editor::EditableSuite const& suite : evaluation_->Document().Suites())
        {
            if (!suite.ranking.empty()) keeping.push_back(suite.name);
        }
    }
    try
    {
        std::string const suite =
            editor::BestPlayed(project_, NextArguments(schema::ProjectCommand::Inference), keeping, ReadAgents());
        std::optional<eval::BestRecord> const best =
            suite.empty() ? std::nullopt : eval::ReadBest(project_.Checkpoints(), suite);
        return best ? "BEST (update " + std::to_string(best->update) + ")" : std::string();
    }
    catch (std::exception const&)
    {
        return {}; // Evaluation reports a BEST that does not read.
    }
}

std::vector<editor::ReadinessProblem> ProjectWindow::ProblemsOfAlgorithm() const
{
    if (!task_ || !training_) return {};
    // A network compiled into its program is neither judged nor repaired here.
    editor::GraphDocument const* const network = network_ && project_.networkEditable ? &network_->Document() : nullptr;
    editor::AlgorithmEntry const* const algorithm = training_->Document().Algorithm();
    std::vector<editor::ReadinessProblem> problems =
        editor::ReadinessProblems(algorithm, *task_, TaskText(), network, DemonstrationsNow());
    if (!TrainsWithRunner()) return problems;
    for (editor::ReadinessProblem& problem : editor::LaunchProblems(algorithm,
             {curriculumRuns_, continuedAlgorithm_}))
        problems.push_back(std::move(problem));
    return problems;
}

editor::DemonstrationSummary const* ProjectWindow::DemonstrationsNow() const
{
    if (!task_ || !training_) return nullptr;
    editor::AlgorithmEntry const* const algorithm = training_->Document().Algorithm();
    if (!editor::CopiesATeacher(algorithm)) return nullptr;
    // The setting changes the count kept aside at once; the folder is looked at from time to time.
    auto const every = static_cast<std::size_t>(
        training_->Document().OwnValue(static_cast<std::size_t>(core::ImitationParameter::ValidationEvery)));
    return &recordings_.Read(project_.root, *task_, TaskText(), every, recordingTeacher_);
}

bool ProjectWindow::RefuseUnreadyAlgorithm()
{
    RefreshTrainStart(); // Judged on the start asked now, not on the one last shown.
    std::vector<editor::ReadinessProblem> const problems = ProblemsOfAlgorithm();
    if (problems.empty() && !EnvironmentOutdated()) return false;
    Show(Section::Training);
    Report("Nothing was started: " + (problems.empty() ? std::string(OutdatedSummary) : problems.front().summary), true);
    return true;
}

void ProjectWindow::Repair(editor::ReadinessFix fix)
{
    if (ConfigurationLocked() || !task_)
    {
        return;
    }
    if (fix == editor::ReadinessFix::RecordTeacher)
    {
        RecordTeacher(training_ ? training_->Demonstrations().Episodes() : std::size_t{DemonstrationPanel::DefaultEpisodes});
        return;
    }
    if (fix == editor::ReadinessFix::CurriculumOff)
    {
        SwitchCurriculum(false);
        RefreshTrainStart();
        return;
    }
    if (fix == editor::ReadinessFix::StartFresh)
    {
        launchSettings_.start = LaunchSettings::Start::Fresh;
        // Asked by a training that failed, it is not for another algorithm: choosing the former one again changes nothing.
        freshForAlgorithm_ = !statusOffersFresh_;
        RefreshTrainStart();
        Report("The next Train starts from scratch. The former agent will be archived.", false);
        return;
    }
    if (fix == editor::ReadinessFix::TanhActions)
    {
        std::vector<std::string> groups;
        for (schema::ActionGroup const& group : task_->actions)
        {
            if (group.head == schema::ActionHead::Gaussian && editor::ActionMapOf(TaskText(), group.name) != "tanh")
                groups.push_back(group.name);
        }
        AskActionMap(std::move(groups), "tanh");
        return;
    }
    if (!network_ || network_->ReadOnly()) return;
    try
    {
        if (fix == editor::ReadinessFix::StateLogStd)
            network_->Change("log-std computed from the state", editor::UseStateLogStd);
        else if (fix == editor::ReadinessFix::CriticAction)
            network_->Change("the critic reads the action", editor::AddCriticAction);
        else if (fix == editor::ReadinessFix::NoCriticAction)
            network_->Change("the critic no longer reads the action", editor::RemoveCriticAction);
        else
            return;
    }
    catch (std::exception const& error)
    {
        Report(error.what(), true);
        return;
    }
    Report("Network changed: Save or Train writes it, Ctrl+Z on the Network page undoes it.", false);
}

} // namespace ppokit::studio
