// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "ppokit/editor/stage_check.hpp"

#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/editor/curriculum_document.hpp"
#include "ppokit/editor/evaluation_document.hpp"
#include "ppokit/editor/evaluation_episodes.hpp"
#include "ppokit/runtime/publication.hpp"
#include "ppokit/runtime/writer_lock.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <utility>

namespace ppokit::editor {
namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;

eval::EvaluationSuite Validation(schema::Project const& project)
{
    EvaluationDocument const document(project.Evaluations(), schema::LoadTaskSchema(project.Task()).metrics);
    std::optional<std::size_t> chosen;
    for (std::size_t i = 0; i < document.Suites().size(); ++i)
    {
        auto const& suite = document.Suites()[i];
        bool const hasFlag = std::any_of(suite.gates.begin(), suite.gates.end(), [&](EditableGate const& gate) {
            return std::any_of(document.Metrics().begin(), document.Metrics().end(), [&](auto const& metric) {
                return metric.kind == schema::MetricKind::Flag && gate.metric == metric.name + ".rate";
            });
        });
        if (!hasFlag) continue;
        if (!chosen || suite.duringTraining) chosen = i;
        if (suite.duringTraining) break;
    }
    if (!chosen) throw std::runtime_error("No success rate available. Add a yes/no condition in Evaluation.");
    return eval::ParseEvaluationSuite(document.Text(*chosen), "evaluation suite", document.Metrics());
}

// SuiteSha256 includes the exact ordered seeds and their repetition count. The curriculum
// includes stage order, names and payloads. A settings change starts a separate history.
std::string Scope(schema::Project const& project, std::string const& suiteSha)
{
    auto const settings = project.SettingsFile();
    return artifacts::Sha256Hex(suiteSha + artifacts::Sha256OfFile(project.root / project.externalCurriculum)
        + artifacts::Sha256OfFile(project.Task()) + (settings ? artifacts::Sha256OfFile(*settings) : ""));
}

void Compare(StageScore& current, StageScore const& previous, std::size_t episodes)
{
    // Do not compare different subsets when some episodes lack a measured flag.
    if (current.assessed != episodes || previous.assessed != episodes) return;
    // Visual warning only. Two proportions near 50% differ by about 1.4/sqrt(n) at two standard errors.
    double const n = static_cast<double>(episodes);
    if (static_cast<double>(previous.passed) - static_cast<double>(current.passed) >= 1.4 * std::sqrt(n))
        current.dropFrom = previous.Percent();
}
} // namespace

int StageScore::Percent() const
{
    return assessed ? static_cast<int>(std::lround(100. * static_cast<double>(passed) / static_cast<double>(assessed))) : 0;
}

fs::path StageCheck::HistoryPath() const
{
    return project_.Checkpoints() / "stage-checks" / "history.json";
}

void StageCheck::ReadHistory(bool append)
{
    auto const file = HistoryPath();
    Json data = {{"schema", "ppokit.stage-checks/1"}, {"checks", Json::object()}};
    if (fs::exists(file)) data = Json::parse(std::ifstream(file));
    auto invalid = [] { throw std::runtime_error("Cannot read the earlier stage results. The file is unchanged."); };
    if (data.at("schema") != "ppokit.stage-checks/1" || !data.at("checks").is_object()) invalid();
    auto& scopes = data.at("checks");
    if (!scopes.contains(scope_)) scopes[scope_] = Json::array();
    auto& columns = scopes.at(scope_);
    if (!columns.is_array()) invalid();
    if (append)
    {
        Json scores = Json::array();
        for (auto const& row : pending_) scores.push_back({{"passed", row.passed}, {"assessed", row.assessed}});
        columns.push_back({{"suite", Suite()}, {"episodes", Episodes()}, {"stages", std::move(scores)}});
    }
    std::vector<std::vector<StageScore>> history;
    std::vector<StageScore> bestByStage;
    for (auto const& entry : columns)
    {
        auto const& scores = entry.at("stages");
        if (entry.at("suite") != Suite() || entry.at("episodes") != Episodes() || !scores.is_array()) invalid();
        if (bestByStage.size() < scores.size()) bestByStage.resize(scores.size());
        std::vector<StageScore> column;
        for (auto const& score : scores)
        {
            if (!score.at("passed").is_number_unsigned() || !score.at("assessed").is_number_unsigned()
                || score.at("assessed") > Episodes() || score.at("passed") > score.at("assessed")) invalid();
            StageScore row{score.at("passed").get<std::size_t>(), score.at("assessed").get<std::size_t>(), {}};
            auto& best = bestByStage[column.size()];
            Compare(row, best, Episodes());
            if (row.assessed == Episodes() && (best.assessed != Episodes() || row.passed > best.passed))
                best = row;
            column.push_back(row);
        }
        history.push_back(std::move(column));
    }
    if (append)
        artifacts::WriteFileAtomically(file, [&](std::ostream& out) { out << data.dump() << '\n'; },
            artifacts::AtomicWriteOptions{}, "earlier stage checks");
    history_ = std::move(history);
}

void StageCheck::Reload()
{
    if (Running()) return;
    history_.clear();
    stages_.clear();
    error_.clear();
    if (!project_.RunsCommonCurriculum()) return;
    try
    {
        auto const generation = runtime::ReadPublicationManifest(project_);
        if (!generation) return;
        auto const plan = runtime::LoadOrchestrationPlan(project_.root / project_.externalCurriculum);
        auto const progress = ResumeOfCurriculum(plan, generation->state);
        using Kind = CurriculumResume::Kind;
        if (progress.kind != Kind::Continues && progress.kind != Kind::Completed) return;
        auto const count = progress.kind == Kind::Completed ? plan.stages.size() : progress.index;
        if (count == 0) return;
        for (std::size_t i = 0; i < count; ++i) stages_.push_back(plan.stages.at(i).name);
        policySha_ = generation->policyDigest;
        suite_ = Validation(project_);
        suiteSha_ = eval::SuiteSha256(suite_);
        scope_ = Scope(project_, suiteSha_);
        ReadHistory(false);
    }
    catch (std::exception const& error) { error_ = error.what(); }
}

void StageCheck::Start(fs::path const& runner)
{
    if (Running()) return;
    Reload();
    if (!error_.empty()) return;
    if (stages_.empty()) { error_ = "Pass a stage before checking earlier stages."; return; }
    try
    {
        runner_ = runner;
        auto const folder = artifacts::detail::UniqueTemporaryPath(fs::temp_directory_path() / "ppokit", ".stages");
        if (!fs::create_directory(folder)) throw std::runtime_error("Cannot create a temporary folder.");
        folder_ = folder;
        Launch();
    }
    catch (std::exception const& error) { Stop(); error_ = error.what(); }
}

void StageCheck::Launch()
{
    child_ = std::make_unique<Process>();
    auto const path = project_.manifestName.empty() ? project_.root : project_.Manifest();
    child_->Start(runner_, {"eval", "--project", fs::absolute(path).u8string(), "--model", "LATEST",
        "--suite", Suite(), "--curriculum-stage", stages_.at(Completed()), "--report-file", (folder_ / "stage.json").u8string()},
        project_.root);
}

void StageCheck::Stop() noexcept
{
    child_.reset();
    pending_.clear();
    if (folder_.empty()) return;
    std::error_code ignored;
    fs::remove_all(folder_, ignored);
    folder_.clear();
}

void StageCheck::Poll()
{
    if (!Running()) return;
    try
    {
        if (child_->Running()) return;
        auto const code = child_->ExitCode();
        if (code != 0 && code != 3)
            throw std::runtime_error("Could not check stage " + std::to_string(Completed() + 1) + ". Check the game in Evaluation.");
        auto const path = folder_ / "stage.json";
        nlohmann::ordered_json document;
        auto const result = ReadEvaluationEpisodes(path, suite_.metrics, &document);
        auto const& report = result.saved.report;
        if (!report.curriculum || report.curriculum->index != Completed() || report.curriculum->name != stages_[Completed()]
            || report.suite != Suite() || report.policySha256 != policySha_ || result.saved.episodeCount != Episodes()
            || !result.hasFlags || document.at("evaluation_suite_sha256") != suiteSha_ || document.at("seeds") != suite_.seeds
            || document.at("episodes_per_seed") != suite_.episodesPerSeed || Scope(project_, suiteSha_) != scope_)
            throw std::runtime_error("The stage, suite or model changed. Check again.");
        fs::remove(path);
        // A missing second condition must not make a stage look easier than it was.
        if (result.completeFlags) pending_.push_back({result.assessed - result.failed, result.assessed, {}});
        else pending_.push_back({0, 0, {}});
        if (Completed() < Total()) { Launch(); return; }
        if (eval::SuiteSha256(Validation(project_)) != suiteSha_)
            throw std::runtime_error("The evaluation suite changed. Check again.");
        runtime::WriterLock const lock({HistoryPath()});
        ReadHistory(true);
        Stop();
    }
    catch (std::exception const& error)
    {
        Stop();
        // An external edit can make the old table irrelevant while a stage is playing.
        Reload();
        error_ = error.what();
    }
}
} // namespace ppokit::editor
