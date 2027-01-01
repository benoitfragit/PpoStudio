// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The Overview of a project: what it shows, read from its files, and what it opens.
 */
#include "project_window.hpp"

#include "evaluation_view.hpp"
#include "graph_editor_view.hpp"
#include "open_file.hpp"
#include "overview_view.hpp"
#include "project_window_parts.hpp"
#include "scenario_view.hpp"
#include "train_settings_view.hpp"
#include "training_dashboard_view.hpp"

#include "ppokit/editor/algorithm_catalog.hpp"
#include "ppokit/editor/evaluation_document.hpp"
#include "ppokit/editor/graph_document.hpp"
#include "ppokit/editor/imitation_progress.hpp"
#include "ppokit/editor/learning_guide.hpp"
#include "ppokit/editor/number_text.hpp"
#include "ppokit/editor/run_health.hpp"
#include "ppokit/editor/run_series.hpp"
#include "ppokit/editor/train_settings_document.hpp"
#include "ppokit/editor/train_start.hpp"
#include "ppokit/eval/best_store.hpp"
#include "ppokit/runtime/run_log.hpp"
#include "ppokit/schema/project.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace ppokit::studio {
namespace {

/**
 * @brief The criterion that says best how good the BEST is: the first share ("success.rate"), which reads
 *        at once, else the first criterion. A counter ranked first (a generation) says nothing alone.
 */
std::string FigureMetric(std::vector<editor::EditableRank> const& ranking)
{
    constexpr std::string_view Share = ".rate";
    for (editor::EditableRank const& rank : ranking)
    {
        std::string const& name = rank.metric;
        if (name.size() > Share.size() && name.compare(name.size() - Share.size(), Share.size(), Share) == 0) return name;
    }
    return ranking.empty() ? std::string() : ranking.front().metric;
}

/** @brief What ppokit-new writes beside project.json for its reader: how to build the project, first. */
constexpr char ReadmeFile[] = "README.md";

/** @brief The first problem of `section`, as the line of a part of the Overview says it: without its final point; empty for none. */
std::string PartProblem(std::vector<ProjectWindow::SectionIssue> const& issues, ProjectWindow::Section section)
{
    for (ProjectWindow::SectionIssue const& issue : issues)
    {
        if (issue.section != section) continue;
        std::string summary = issue.problem.summary;
        if (!summary.empty() && summary.back() == '.') summary.pop_back();
        return summary;
    }
    return {};
}

} // namespace

bool ProjectWindow::HasBest() const
{
    if (!evaluation_)
    {
        return false;
    }
    std::vector<editor::EditableSuite> const& suites = evaluation_->Document().Suites();
    return std::any_of(suites.begin(), suites.end(), [this](editor::EditableSuite const& suite) {
        try
        {
            return eval::ReadBest(project_.Checkpoints(), suite.name).has_value();
        }
        catch (std::exception const&)
        {
            return false; // Evaluation reports a BEST that does not read.
        }
    });
}

OverviewFigure ProjectWindow::BestOfProject(std::optional<runtime::EvaluationRecord> const& lastEvaluation) const
{
    std::vector<std::string> bestSuites;
    if (evaluation_)
    {
        // The first suite that keeps a BEST speaks for the project.
        for (editor::EditableSuite const& suite : evaluation_->Document().Suites())
        {
            if (!suite.ranking.empty())
            {
                bestSuites.push_back(suite.name);
            }
            try
            {
                if (std::optional<eval::BestRecord> const best = eval::ReadBest(project_.Checkpoints(), suite.name))
                {
                    return BestFigure(best, FigureMetric(suite.ranking));
                }
            }
            catch (std::exception const&)
            {
                // A BEST manifest that does not read is reported by Evaluation, where it is shown.
            }
        }
    }
    return NoBestFigure(bestSuites, lastEvaluation);
}

OverviewGuide ProjectWindow::GuideOfProject(runtime::RunLog const& log) const
{
    std::size_t teamAgents = 0;
    if (task_)
    {
        // A graph the studio reads says whether it has a team critic; a compiled network leaves it to the task.
        nlohmann::ordered_json const* const teamCritic = network_ ? &network_->Document().TeamCritic() : nullptr;
        if (editor::IsTeamProject(task_->maximumAgents, task_->critic.has_value(), teamCritic))
        {
            teamAgents = task_->maximumAgents;
        }
    }
    if (training_)
    {
        constexpr char const* Source = "Numbers from training.json: the settings of the next training.";
        editor::TrainSettingsDocument const& document = training_->Document();
        if (editor::AlgorithmEntry const* const algorithm = document.Algorithm(); algorithm != nullptr && teamAgents == 0)
        {
            return GuideOf(*algorithm, document.OwnValues(), Source);
        }
        return GuideOf(editor::NumbersOf(document.Values()), teamAgents, Source);
    }
    return GuideOf(editor::NumbersOf(log), teamAgents, "Numbers from the journal of the last training.");
}

std::vector<OverviewPart> ProjectWindow::PartsOfProject() const
{
    std::vector<OverviewPart> parts;
    std::vector<SectionIssue> const issues = Issues();
    std::vector<std::string> const missing = MissingLibraries(schema::ProjectCommand::Train);
    bool const built = std::find(missing.begin(), missing.end(), project_.environmentLibrary) == missing.end();
    // The rest of what is missing are the blocks of the project: until they are built, nothing can be said of the network.
    bool const networkBuilt = missing.size() == (built ? 0U : 1U);
    std::string const library = std::filesystem::path(project_.environmentLibrary).stem().string();
    // What is wrong with a part comes before what it is made of.
    std::string const task = PartProblem(issues, Section::Task);
    if (!task.empty()) parts.push_back({"Environment", task, true});
    else if (!built) parts.push_back({"Environment", library + ", not built yet", true});
    else if (task_)
    {
        parts.push_back({"Environment", "sees " + editor::CountText(task_->observation.size, "value") + ", controls "
                + editor::CountText(task_->actionSize, "output") + ", " + editor::CountText(task_->rewards.size(), "reward"), false});
    }
    else if (!library.empty()) parts.push_back({"Environment", library, false});
    std::string const network = PartProblem(issues, Section::Network);
    if (!network.empty()) parts.push_back({"Network", networkBuilt || !network_ ? network : "not built yet", true});
    else if (network_)
    {
        editor::GraphDocument const& network = network_->Document();
        parts.push_back({"Network", editor::CountText(network.At(editor::Network::Actor).nodes.size(), "actor block") + ", "
                + editor::CountText(network.At(editor::Network::Critic).nodes.size(), "critic block"), false});
    }
    if (project_.RunsCommonCurriculum())
    {
        std::size_t const stages = scenario_->CurriculumStageCount();
        std::string const curriculum = PartProblem(issues, Section::Curriculum);
        if (!curriculum.empty()) parts.push_back({"Curriculum", curriculum, true});
        else if (stages > 0) parts.push_back({"Curriculum", editor::CountText(stages, "stage"), false});
    }
    if (evaluation_)
    {
        std::size_t const suites = evaluation_->Document().Suites().size();
        parts.push_back({"Evaluation", suites == 0 ? "no test yet" : editor::CountText(suites, "test suite"), false});
    }
    return parts;
}

OverviewModel ProjectWindow::Overview() const
{
    OverviewModel model;
    runtime::RunLog const* const log = dashboard_->Log();
    runtime::RunLog const none;
    std::optional<editor::TrainCheckpoint> const latest = editor::ReadTrainCheckpoint(project_.LatestCheckpoint());
    std::optional<runtime::EvaluationRecord> const lastEvaluation = log == nullptr || log->evaluations.empty()
        ? std::nullopt : std::optional<runtime::EvaluationRecord>(log->evaluations.back());
    model.journal = log != nullptr && !log->updates.empty();
    model.best = BestOfProject(lastEvaluation);
    // A project copied with its models has no journal: it is trained all the same.
    model.trained = model.journal || latest || HasBest();
    model.notBuilt = NotBuilt();
    model.readme = std::filesystem::exists(project_.root / ReadmeFile);
    model.parts = PartsOfProject();
    model.networkUnfinished = network_ && project_.networkEditable && !network_->LastValidation().valid;
    model.guide = GuideOfProject(model.journal ? *log : none);
    if (!model.trained)
    {
        return model;
    }
    if (model.journal)
    {
        std::error_code error;
        std::filesystem::file_time_type const written = std::filesystem::last_write_time(project_.Journal(), error);
        if (!error)
        {
            model.when = WhenText(written);
        }
        model.duration = editor::FormatDuration(log->updates.back().elapsedSeconds);
        if (editor::IsImitationJournal(*log))
        {
            model.meanReturn = editor::MetricSeries(*log, "agreement");
            model.curveTitle = "Agreement with the teacher";
        }
        else
        {
            model.meanReturn = editor::ReturnSeries(*log);
        }
    }
    model.latest = LatestFigure(latest, trainStartMode_, curriculumCompleted_, running_ == schema::ProjectCommand::Train);
    model.evaluation = EvaluationFigure(model.journal ? *log : none);
    // A curriculum that is switched off is not part of where the project stands.
    if (!project_.externalCurriculum.empty() && project_.curriculumEnabled)
    {
        // The words of the Progress page, also once the curriculum changed since its status.
        std::string const restart = scenario_->CurriculumRestartLine();
        model.curriculum = restart.empty() ? CurriculumLine(scenario_->CurriculumStatus())
                                           : OverviewCurriculum{"Changed: " + restart, {}, {}};
    }
    return model;
}

void ProjectWindow::DrawOverview()
{
    // The figures come from files a run may be writing: they are read again every second.
    auto const now = std::chrono::steady_clock::now();
    if (!overviewReadAt_ || now - *overviewReadAt_ >= OverviewPeriod)
    {
        overviewReadAt_ = now;
        dashboard_->PollSupervisor();
        dashboard_->Refresh();
        scenario_->ReloadCurriculumStatus();
        *overview_ = Overview();
    }
    OverviewClick const click = studio::DrawOverview(*overview_, *overviewState_);
    if (click.run)
    {
        section_ = Section::Run;
    }
    else if (click.network)
    {
        Open(Section::Network);
    }
    else if (click.readme)
    {
        std::filesystem::path const readme = project_.root / ReadmeFile;
        if (!OpenWithDefaultProgram(readme)) Report("No program opens " + readme.u8string() + ".", true);
    }
    else if (click.part)
    {
        // The parts carry the names of their pages (PartsOfProject).
        std::string const& name = overview_->parts[*click.part].name;
        if (name == "Environment") Open(task_ ? Section::Task : Section::Environment);
        else if (name == "Network") Open(Section::Network);
        else if (name == "Curriculum") Open(Section::Curriculum);
        else Open(Section::Evaluation);
    }
}

} // namespace ppokit::studio
