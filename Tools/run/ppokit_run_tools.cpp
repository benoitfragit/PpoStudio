// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tools/ppokit_run_tools.cpp
 * @brief `ppokit-run rewards` (the reward analyzer of a run journal), `ppokit-run report`
 *        (a run explained in one self-contained HTML page), `ppokit-run sweep` (several
 *        seeds, settings and weight sets trained on copies of a project, then ranked by an
 *        independent evaluation), `ppokit-run export` (the trained actor as one C99
 *        header, ppokit/tools/policy_export.hpp) and `ppokit-run tune` (a search for better
 *        PPO settings by successive halving, ppokit/editor/tune_document.hpp).
 * @details None of them loads the project's libraries itself: `rewards` and `report` read a
 * journal,
 * `sweep` starts this same program (train, then eval) on generated copies of the project, at
 * most `--parallel` at once. The source project is never written. See
 * guides/training-stability.md on the website. CopyProject, the copy of a project, is shared with `bench`.
 */
#include "ppokit_run_tools.hpp"
#include "onnx_exchange.hpp"
#include "demonstration_tools.hpp"

#include "ppokit/editor/imitation_progress.hpp"
#include "reward_probe.hpp"
#include "stop_request.hpp"
#include "xray_shift.hpp"
#include "assistant_xray.hpp"

#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/component/native_module.hpp"
#include "ppokit/editor/curriculum_document.hpp"
#include "ppokit/editor/number_text.hpp"
#include "ppokit/editor/export_session.hpp"
#include "ppokit/editor/process.hpp"
#include "ppokit/editor/program_failure.hpp"
#include "ppokit/editor/reward_analyzer.hpp"
#include "ppokit/editor/run_report.hpp"
#include "ppokit/editor/run_compare.hpp"
#include "ppokit/editor/seed_comparison.hpp"
#include "ppokit/editor/settings_layout.hpp"
#include "ppokit/editor/training_lock.hpp"
#include "ppokit/editor/tune_document.hpp"
#include "ppokit/environment/python_game.hpp"
#include "ppokit/eval/evaluation.hpp"
#include "ppokit/runtime/publication.hpp"
#include "ppokit/runtime/run_log.hpp"
#include "ppokit/runtime/writer_lock.hpp"
#include "ppokit/eval/best_store.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "ppokit/schema/train_schema.hpp"
#include "ppokit/tools/policy_export.hpp"
#include "ppokit/tools/project_build.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <mutex>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace ppokit::tools {

std::string AvailableSuites(std::vector<eval::EvaluationSuite> const& suites)
{
    if (suites.empty()) return ". The project has none";
    std::string names;
    for (eval::EvaluationSuite const& suite : suites) names += (names.empty() ? "" : ", ") + suite.name;
    return ". Available: " + names;
}

void RequireNewSuiteName(std::vector<std::filesystem::path> const& files, std::vector<eval::EvaluationSuite> const& suites)
{
    for (std::size_t former = 0; former + 1 < suites.size(); ++former)
    {
        if (suites[former].name != suites.back().name) continue;
        throw std::runtime_error(files.at(former).string() + " and " + files.at(suites.size() - 1).filename().string()
            + " both name their suite '" + suites.back().name + "': give each its own \"suite\" name, or remove one");
    }
}

std::vector<std::filesystem::path> TrainingOutputs(schema::Project const& project)
{
    return {project.Checkpoints() / "generation.json", project.LatestCheckpoint(), project.TrainingPolicy(),
        project.Journal()};
}

void WriteText(std::filesystem::path const& path, std::string const& text, char const* what)
{
    // Binary: the bytes are the file. A `.bak` beside an exported header or a report is the user's.
    artifacts::AtomicWriteOptions options = artifacts::AtomicWriteOptions::Binary();
    options.backupPolicy = artifacts::BackupPolicy::LeaveBackupAlone;
    artifacts::WriteFileAtomically(path, [&text](std::ostream& out) { out << text; }, options, what);
}

namespace {

namespace fs = std::filesystem;
using Json = nlohmann::ordered_json;

/** @brief The value of option `name` at `index`, moving past it. */
std::string Value(int argc, char** argv, int& index, std::string const& name)
{
    if (index + 1 >= argc)
    {
        throw ToolUsageError(name + " requires a value");
    }
    return argv[++index];
}

std::size_t Count(std::string const& text, std::string const& name, bool zero)
{
    std::size_t used = 0;
    unsigned long long value = 0;
    try
    {
        value = std::stoull(text, &used);
    }
    catch (std::exception const&)
    {
        used = 0;
    }
    if (used != text.size() || text.empty() || text[0] == '-' || (!zero && value == 0))
    {
        throw ToolUsageError(name + " requires a " + (zero ? "non-negative" : "positive") + " integer: '" + text + "'");
    }
    return static_cast<std::size_t>(value);
}

Json ReadJson(fs::path const& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in)
    {
        throw std::runtime_error("cannot read " + path.string());
    }
    try
    {
        return Json::parse(in);
    }
    catch (Json::parse_error const& error)
    {
        throw std::runtime_error(path.string() + ": " + error.what());
    }
}

/** @brief Writes a JSON document into `path` atomically (WriteText), indented as people read it. */
void WriteJson(fs::path const& path, Json const& value, char const* what)
{
    WriteText(path, value.dump(2) + "\n", what);
}

/** @brief This program, to start it again for each run of a sweep. */
fs::path SelfPath(char const* argv0)
{
#if defined(_WIN32)
    std::wstring buffer(32768, L'\0');
    DWORD const length = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
    if (length != 0 && length < buffer.size())
    {
        buffer.resize(length);
        return fs::path(buffer);
    }
#else
    std::error_code error;
    fs::path const self = fs::read_symlink("/proc/self/exe", error);
    if (!error)
    {
        return self;
    }
#endif
    return fs::absolute(argv0);
}

/** @brief Joins the threads of a vector when it goes, however the scope ends: none is left joinable. */
class JoinAll final
{
public:
    explicit JoinAll(std::vector<std::thread>& threads) noexcept : threads_(threads) {}
    ~JoinAll()
    {
        for (std::thread& thread : threads_)
        {
            if (thread.joinable()) thread.join();
        }
    }
    JoinAll(JoinAll const&) = delete;
    JoinAll& operator=(JoinAll const&) = delete;

private:
    std::vector<std::thread>& threads_;
};

/**
 * @brief Runs `work` on `threads` threads, the calling one among them, and returns once every
 *        one has returned.
 * @details `work` takes its tasks from a shared queue until none is left, so fewer threads only
 * take longer: when the system refuses a thread (std::system_error), the threads already
 * started and the calling one share the tasks. The threads are joined however the calling
 * thread leaves, so none is ever destroyed joinable (which would end the program).
 */
template <typename Work>
void RunOnThreads(std::size_t threads, Work const& work)
{
    std::vector<std::thread> helpers;
    JoinAll const joined(helpers);
    try
    {
        helpers.reserve(threads > 1 ? threads - 1 : 0);
        for (std::size_t helper = 1; helper < threads; ++helper) helpers.emplace_back(std::cref(work));
    }
    catch (std::system_error const&)
    {
        // Fewer threads than asked: those started and this one do the work.
    }
    work();
}

/** @brief The suites of eval/, in file-name order, read with the episode metrics of the task. */
std::vector<eval::EvaluationSuite> ProjectSuites(schema::Project const& project, schema::TaskSchema const& task)
{
    std::vector<fs::path> files;
    if (fs::is_directory(project.Evaluations()))
    {
        for (fs::directory_entry const& entry : fs::directory_iterator(project.Evaluations()))
        {
            if (entry.path().extension() == ".json") files.push_back(entry.path());
        }
    }
    std::sort(files.begin(), files.end());
    std::vector<eval::EvaluationSuite> suites;
    for (fs::path const& file : files)
    {
        suites.push_back(eval::LoadEvaluationSuite(file, task.metrics));
        RequireNewSuiteName(files, suites);
    }
    return suites;
}

/** @brief Refuse a project that was never trained, with what to do about it. */
void RequireJournal(schema::Project const& project, std::string const& command)
{
    if (fs::is_regular_file(project.Journal())) return;
    throw std::runtime_error(command + ": " + project.root.string() + " has no training journal ("
        + project.Journal().string() + "): train it first");
}

/**
 * @brief Whether the run of a journal no longer trains: no program holds the writer lock of
 *        its folder, which a training keeps while it runs. Its report may then say that it
 *        ended short of its test.
 * @details A folder that never had a lock was never trained in from here, and nothing is
 *          created in it; the lock of one that had is taken and released at once.
 */
bool NoLongerTrains(fs::path const& journal)
{
    return editor::ReadTrainingLock(journal) != editor::TrainingLock::Held;
}

/** @brief Refuse a suite that neither project declares nor has evaluated: a mistyped name. */
void RequireSuite(schema::Project const& a, schema::Project const& b, std::string const& name)
{
    for (schema::Project const* const project : {&a, &b})
    {
        fs::path const report = eval::EvaluationReportPath(project->Checkpoints(), name);
        if ((!report.empty() && fs::exists(report)) || !fs::is_regular_file(project->Task())) return;
        std::vector<eval::EvaluationSuite> suites;
        try
        {
            suites = ProjectSuites(*project, schema::LoadTaskSchema(project->Task()));
        }
        catch (std::exception const&)
        {
            return; // An unreadable draft in eval/ does not prevent the comparison of two journals.
        }
        if (std::any_of(suites.begin(), suites.end(), [&](auto const& suite) { return suite.name == name; })) return;
        if (project == &b)
            throw std::runtime_error("compare: no evaluation suite named '" + name + "' in eval/" + AvailableSuites(suites));
    }
}

// ---------------------------------------------------------------------------------------------
// ppokit-run rewards

int Rewards(int argc, char** argv)
{
    fs::path project;
    fs::path journal;
    std::size_t last = 0;
    bool probe = false;
    for (int index = 2; index < argc; ++index)
    {
        std::string const argument = argv[index];
        if (argument == "--probe") probe = true;
        else if (argument == "--project") project = Value(argc, argv, index, argument);
        else if (argument == "--journal") journal = Value(argc, argv, index, argument);
        else if (argument == "--last") last = Count(Value(argc, argv, index, argument), argument, false);
        else throw ToolUsageError("unknown argument '" + argument + "'");
    }
    if (project.empty() == journal.empty())
    {
        throw ToolUsageError("rewards reads --project DIR or --journal FILE");
    }
    if (probe)
    {
        if (project.empty() || last != 0) throw ToolUsageError("rewards --probe takes --project DIR alone");
        std::string const probed = editor::RewardProbeJson(ProbeRewards(schema::LoadProject(project)));
        // A line of its own, whatever the game printed: the Studio reads it.
        std::cout << '\n' << probed << std::endl;
        return 0;
    }
    if (journal.empty())
    {
        schema::Project const loaded = schema::LoadProject(project);
        RequireJournal(loaded, "rewards");
        journal = loaded.Journal();
    }
    runtime::RunLog const log = runtime::LoadRunLog(journal);
    if (editor::IsImitationJournal(log))
    {
        std::cout << "This training copies a teacher: it plays nothing, so no reward was paid. Its tests say what the copy is "
                     "worth: ppokit-run eval.\n";
        return 0;
    }
    std::cout << editor::FormatRewardAnalysis(editor::AnalyzeRewards(log, last));
    return 0;
}

// ---------------------------------------------------------------------------------------------
// ppokit-run report

int Compare(int argc, char** argv)
{
    std::vector<fs::path> projects;
    std::string suite;
    bool html = false;
    for (int index = 2; index < argc; ++index)
    {
        std::string const argument = argv[index];
        if (argument == "--project") projects.emplace_back(Value(argc, argv, index, argument));
        else if (argument == "--suite" && suite.empty()) suite = Value(argc, argv, index, argument);
        else if (argument == "--html" && !html) html = true;
        else throw ToolUsageError("unexpected compare argument '" + argument + "'");
    }
    if (projects.size() != 2 || projects.front().empty() || projects.back().empty())
        throw ToolUsageError("compare requires --project A --project B");
    auto const a = schema::LoadProject(projects.front());
    auto const b = schema::LoadProject(projects.back());
    for (schema::Project const* const project : {&a, &b}) RequireJournal(*project, "compare");
    if (!suite.empty()) RequireSuite(a, b, suite);
    auto const reference = runtime::LoadRunLog(a.Journal());
    auto const log = runtime::LoadRunLog(b.Journal());
    auto const result = editor::CompareRuns(reference, log, a.Checkpoints(), b.Checkpoints(), suite);
    if (html)
    {
        editor::RunReportOptions options;
        options.projectName = b.name;
        options.comparison = &result;
        options.ended = NoLongerTrains(b.Journal());
        options.curriculumCompleted = editor::ResumeOfCurriculum(b).kind == editor::CurriculumResume::Kind::Completed;
        if (!log.updates.empty())
            options.xray = AssistantXray(b, log.updates.back().update, suite);
        std::cout << editor::RunReportHtml(log, options);
    }
    else
    {
        nlohmann::json curves = nlohmann::json::array();
        for (auto const& curve : result.curves)
            curves.push_back({{"metric", curve.a.name}, {"updates", curve.a.updates},
                {"a", curve.a.values}, {"b", curve.b.values}});
        nlohmann::json const document = {{"schema", "ppokit.compare/1"}, {"comparable", result.comparable},
            {"messages", result.messages}, {"curves", std::move(curves)}};
        std::cout << document.dump() << '\n';
    }
    return 0;
}

int Report(int argc, char** argv)
{
    fs::path project;
    fs::path journal;
    fs::path output;
    for (int index = 2; index < argc; ++index)
    {
        std::string const argument = argv[index];
        if (argument == "--project") project = Value(argc, argv, index, argument);
        else if (argument == "--journal") journal = Value(argc, argv, index, argument);
        else if (argument == "--output") output = Value(argc, argv, index, argument);
        else throw ToolUsageError("unknown argument '" + argument + "'");
    }
    if (project.empty() && journal.empty())
    {
        throw ToolUsageError("report reads --project DIR and/or --journal FILE");
    }
    editor::RunReportOptions options;
    std::optional<schema::Project> loaded;
    if (!project.empty())
    {
        loaded = schema::LoadProject(project);
        options.projectName = loaded->name;
        if (journal.empty())
        {
            RequireJournal(*loaded, "report");
            journal = loaded->Journal();
        }
    }
    if (output.empty())
    {
        output = journal.parent_path() / editor::RunReportFile;
    }
    auto const log = runtime::LoadRunLog(journal);
    options.ended = NoLongerTrains(journal);
    if (loaded && !log.updates.empty())
    {
        std::error_code error;
        if (fs::equivalent(journal, loaded->Journal(), error))
        {
            options.xray = AssistantXray(*loaded, log.updates.back().update, {});
            options.curriculumCompleted =
                editor::ResumeOfCurriculum(*loaded).kind == editor::CurriculumResume::Kind::Completed;
        }
    }
    editor::WriteRunReport(output, log, options);
    std::cout << output.string() << '\n';
    return 0;
}

// ---------------------------------------------------------------------------------------------
// Ranking of sweep and tune

/** @brief The suite and the metric that rank the runs of a sweep or the candidates of a search. */
struct TuneRanking final
{
    std::string suite;
    std::string metric;
    bool higherIsBetter = true;
    /** @brief Episodes of one evaluation on the suite: one of them is the step of a rate. */
    std::size_t episodes = 0;
};

/** @brief Whether a suite runs during training ("during_training"): a validation suite, which --until-passed can name. */
bool RunsDuringTraining(eval::EvaluationSuite const& suite) noexcept
{
    return suite.everyUpdates != 0;
}

/** @brief Whether a suite ranks the project's BEST ("best"). */
bool RanksBest(eval::EvaluationSuite const& suite) noexcept
{
    return !suite.best.empty();
}

/**
 * @brief The suite named `wanted`; without a name, the validation suite: the one that ranks
 *        the project's BEST, else the first that runs during training (the suite
 *        --until-passed names), else the first.
 * @details A suite played only on demand (a confirmation suite, "seeds never seen") is the
 * check made after the search, never what the search optimizes, unless it is the only one.
 */
eval::EvaluationSuite const& RankingSuite(std::vector<eval::EvaluationSuite> const& suites, std::string const& wanted)
{
    if (suites.empty())
    {
        throw std::runtime_error("tune ranks the candidates on an evaluation suite, and the project has none in eval/: "
                                 "add one (the Evaluation page of the Studio writes it)");
    }
    if (!wanted.empty())
    {
        for (eval::EvaluationSuite const& suite : suites)
        {
            if (suite.name == wanted) return suite;
        }
        throw std::runtime_error("no evaluation suite named '" + wanted + "' in eval/" + AvailableSuites(suites));
    }
    for (auto const chosen : {&RanksBest, &RunsDuringTraining})
    {
        auto const found = std::find_if(suites.begin(), suites.end(), chosen);
        if (found != suites.end()) return *found;
    }
    return suites.front();
}

/**
 * @brief The project's own goal: the first criterion of the suite's BEST ranking, else its
 *        first gate, else the mean return; `wanted` names another metric of the suite.
 * @details The direction of `wanted` is the one the suite gives that same metric: its BEST
 *          criterion ("prefer"), else its gate (">=" higher, "<=" lower), else higher is
 *          better. A criterion or a gate on another metric says nothing of it. Sweep and tune
 *          both rank through this function.
 */
TuneRanking ChooseRanking(eval::EvaluationSuite const& suite, std::string const& wanted,
    std::vector<std::string> const& metrics)
{
    TuneRanking ranking{suite.name, wanted, true, suite.Episodes()};
    if (wanted.empty())
    {
        if (!suite.best.empty()) return {suite.name, suite.best.front().metric, suite.best.front().higher, suite.Episodes()};
        if (!suite.gates.empty())
            return {suite.name, suite.gates.front().metric,
                suite.gates.front().comparison == eval::Comparison::GreaterOrEqual, suite.Episodes()};
        return {suite.name, "mean_return", true, suite.Episodes()};
    }
    if (std::find(metrics.begin(), metrics.end(), wanted) == metrics.end())
    {
        throw std::runtime_error("'" + wanted + "' is not a metric of the evaluations of this task (built-in: "
            "mean_return, success_rate, truncation_rate, mean_length; or one of the task, such as success.rate)");
    }
    auto const key = std::find_if(suite.best.begin(), suite.best.end(),
        [&](eval::RankKey const& candidate) { return candidate.metric == wanted; });
    if (key != suite.best.end())
    {
        ranking.higherIsBetter = key->higher;
        return ranking;
    }
    auto const gate = std::find_if(suite.gates.begin(), suite.gates.end(),
        [&](eval::Gate const& candidate) { return candidate.metric == wanted; });
    if (gate != suite.gates.end()) ranking.higherIsBetter = gate->comparison == eval::Comparison::GreaterOrEqual;
    return ranking;
}

// ---------------------------------------------------------------------------------------------
// ppokit-run sweep

/** @brief A named set of overrides: training.json "ppo" (or "dqn", "sac") values, or task.json reward weights. */
struct Variant final
{
    std::string name;
    Json values = Json::object();
};

/** @brief One configuration of a sweep, by the names of its settings and of its weights. */
struct SweepReference final
{
    std::string settings;
    std::string weights;
};

struct SweepSpec final
{
    fs::path output;
    std::uint64_t updates = 0;
    std::vector<std::uint64_t> seeds;
    /** @brief The section of training.json the settings go to (SettingsSection). */
    std::string section = "ppo";
    std::vector<Variant> settings;
    std::vector<Variant> weights;
    std::string suite;
    /** @brief "rank_by": a metric the suite reports (built-in or of the task) or editor::FirstPassUpdate; empty for the
               suite's own goal (ChooseRanking). */
    std::string rankBy;
    bool higherIsBetter = true;
    /** @brief True to rank by learning speed ("rank_by": editor::FirstPassUpdate): the runs evaluate during training. */
    bool RanksSpeed() const { return rankBy == editor::FirstPassUpdate; }
    std::size_t threads = 1;
    /** @brief "reference": the configuration the others are compared with, seed by seed; empty for a ranking alone. */
    std::optional<SweepReference> reference;
};

/** @brief The section of training.json that holds the settings and the seed of its algorithm. */
char const* SettingsSection(Json const& training)
{
    schema::TrainingPlan named;
    if (training.is_object() && training.contains("algorithm") && training.at("algorithm").is_string())
        named.algorithm = training.at("algorithm").get<std::string>();
    return named.Section();
}

bool IsName(std::string const& name)
{
    return !name.empty() && std::all_of(name.begin(), name.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-'
            || c == '.';
    });
}

std::vector<Variant> ReadVariants(Json const& root, char const* key, char const* values, fs::path const& source)
{
    std::vector<Variant> variants;
    if (!root.contains(key))
    {
        variants.push_back({"base", Json::object()});
        return variants;
    }
    Json const& list = root.at(key);
    if (!list.is_array() || list.empty())
    {
        throw std::runtime_error(source.string() + ": \"" + key + "\" is a non-empty array");
    }
    for (Json const& item : list)
    {
        if (!item.is_object() || !item.contains("name") || !item.at("name").is_string()
            || !IsName(item.at("name").get<std::string>()))
        {
            throw std::runtime_error(source.string() + ": every entry of \"" + key
                + "\" has a \"name\" made of letters, digits, '_', '-' and '.'");
        }
        for (auto const& entry : item.items())
        {
            if (entry.key() == "name" || entry.key() == values) continue;
            throw std::runtime_error(source.string() + ": unknown key '" + entry.key() + "' in \"" + key + "\"."
                + item.at("name").get<std::string>() + ": an entry has \"name\" and \"" + values + "\"");
        }
        Variant variant{item.at("name").get<std::string>(), item.value(values, Json::object())};
        if (!variant.values.is_object())
        {
            throw std::runtime_error(source.string() + ": \"" + key + "\"." + variant.name + "." + values
                + " is an object");
        }
        for (Variant const& other : variants)
        {
            if (other.name == variant.name)
            {
                throw std::runtime_error(source.string() + ": two entries of \"" + key + "\" are named '"
                    + variant.name + "'");
            }
        }
        variants.push_back(std::move(variant));
    }
    return variants;
}

/** @brief `path` made absolute and canonical, without a trailing separator. */
fs::path Canonical(fs::path const& path)
{
    fs::path result = fs::weakly_canonical(fs::absolute(path)).lexically_normal();
    return !result.has_filename() && result.has_parent_path() ? result.parent_path() : result;
}

/** @brief True when `path` is `folder` or lies below it. */
bool Within(fs::path const& path, fs::path const& folder)
{
    fs::path const inner = Canonical(path);
    fs::path const outer = Canonical(folder);
    auto const [end, unused] = std::mismatch(outer.begin(), outer.end(), inner.begin(), inner.end());
    (void)unused;
    return end == outer.end();
}

/** @brief True when `path` lies in one of `folders` (Within). */
bool WithinAny(fs::path const& path, std::vector<fs::path> const& folders)
{
    return std::any_of(folders.begin(), folders.end(), [&](fs::path const& folder) { return Within(path, folder); });
}

/**
 * @brief Copies the content of the folder `from` into the new folder `to` as regular files and
 *        folders: a symbolic link (or a junction) is copied as what it points to, never as a
 *        link, so that nothing written in the copy can reach the original.
 * @details A link to nothing is left out, with a note: an editor's lock file (`.#task.json`)
 * is one, and no run reads it (RequireNamedFiles refused the copy before if one did).
 * @param excluded Canonical folders left out, whatever path reaches them.
 * @param copying Canonical folders being copied, `from` last: a link to one of them, or to a
 *        folder above one, would copy it into itself.
 * @throws std::runtime_error for such a loop, or an entry that is neither a file nor a folder.
 */
void CopyResolved(fs::path const& from, fs::path const& to, std::vector<fs::path> const& excluded,
    std::vector<fs::path>& copying)
{
    fs::create_directory(to);
    for (fs::directory_entry const& entry : fs::directory_iterator(from))
    {
        fs::file_status const status = fs::status(entry.path());
        if (!fs::exists(status))
        {
            std::cout << "Note: " << entry.path().string() << " is a link to nothing; the copy leaves it out." << std::endl;
            continue;
        }
        fs::path const source = Canonical(entry.path());
        if (WithinAny(source, excluded)) continue;
        fs::path const target = to / entry.path().filename();
        if (fs::is_regular_file(status))
        {
            fs::copy_file(source, target);
        }
        else if (fs::is_directory(status))
        {
            auto const holds = [&](fs::path const& folder) { return Within(folder, source); };
            if (std::any_of(copying.begin(), copying.end(), holds))
            {
                throw std::runtime_error(entry.path().string() + " is a link back to a folder being copied (a loop): "
                    + "a copy of the project cannot hold it; remove the link or point it elsewhere");
            }
            copying.push_back(source);
            CopyResolved(source, target, excluded, copying);
            copying.pop_back();
        }
        else
        {
            throw std::runtime_error(entry.path().string() + " is neither a file nor a folder: a copy of the project cannot hold it");
        }
    }
}

/** @brief A file project.json names that the runs of a copy read, and the key that names it. */
struct NamedFile final
{
    std::string key;
    /** @brief The file, relative to the project and lexically normal. */
    fs::path path;
};

/**
 * @brief The files of the project that project.json names and its runs read: the environment
 *        and network libraries (each file schema::LocalLibraryFiles tries), the program's
 *        settings, the native learner's settings and the curriculum.
 * @details A path that climbs out of the project is not the copy's to hold: it is left out
 * here. The program itself is not listed: the runs of sweep, tune and bench train with
 * ppokit-run, never with it.
 */
std::vector<NamedFile> FilesNamedBy(schema::Project const& project)
{
    std::vector<NamedFile> named;
    auto const add = [&named](char const* key, fs::path const& relative) {
        fs::path const normal = relative.lexically_normal();
        if (normal.empty() || normal.is_absolute() || *normal.begin() == "..") return;
        named.push_back({key, normal});
    };
    for (auto const& [key, name] : {std::pair<char const*, std::string const*>{"libraries.environment",
                                        &project.environmentLibrary},
             {"libraries.network", &project.networkLibrary}})
    {
        for (fs::path const& file : schema::LocalLibraryFiles(project, *name)) add(key, file.lexically_relative(project.root));
    }
    add("settings", project.settings);
    add("learnerSettings", project.learnerSettings);
    add("externalCurriculum", project.externalCurriculum);
    return named;
}

/** @brief Whether `name` starts with `prefix`. */
bool StartsWith(std::string const& name, std::string_view prefix) noexcept
{
    return name.compare(0, prefix.size(), prefix) == 0;
}

/** @brief Whether a folder name is that of a build tree: `build`, `build-*`, `build_*` or `cmake-build-*`. */
bool IsBuildTreeName(std::string const& name) noexcept
{
    return name == "build" || StartsWith(name, "build-") || StartsWith(name, "build_") || StartsWith(name, "cmake-build-");
}

/**
 * @brief Whether an entry at the top of a project is a folder its copies leave out, unless
 *        project.json names a file in it: hidden (version control: .git, .svn, .hg; editors:
 *        .vs, .idea...) or a build tree (IsBuildTreeName). No run reads them otherwise, and a
 *        repository or a build tree can weigh gigabytes.
 */
bool LeftOutOfCopies(fs::directory_entry const& entry)
{
    std::error_code error;
    if (!entry.is_directory(error)) return false;
    std::string const name = entry.path().filename().string();
    return (!name.empty() && name.front() == '.') || IsBuildTreeName(name);
}

/**
 * @brief The folders a copy of `source` into `target` leaves out, canonical: its checkpoints,
 *        the copy itself, and the folders at its top LeftOutOfCopies names, but for those that
 *        hold a file of `named` (whatever path or link leads to it).
 */
std::vector<fs::path> LeftOut(schema::Project const& source, fs::path const& target, std::vector<NamedFile> const& named)
{
    std::vector<fs::path> needed;
    for (NamedFile const& file : named)
    {
        std::error_code missing;
        if (fs::exists(source.root / file.path, missing)) needed.push_back(Canonical(source.root / file.path));
    }
    std::vector<fs::path> excluded{Canonical(source.Checkpoints()), Canonical(target)};
    for (fs::directory_entry const& entry : fs::directory_iterator(source.root))
    {
        if (!LeftOutOfCopies(entry)) continue;
        fs::path const folder = Canonical(entry.path());
        auto const inside = [&folder](fs::path const& file) { return Within(file, folder); };
        if (std::none_of(needed.begin(), needed.end(), inside)) excluded.push_back(folder);
    }
    return excluded;
}

/** @brief The first link to nothing on the way from `root` to `root / relative`, that file included; empty when none. */
fs::path DanglingLinkOn(fs::path const& root, fs::path const& relative)
{
    fs::path walked = root;
    for (fs::path const& part : relative)
    {
        walked /= part;
        std::error_code error;
        if (fs::is_symlink(fs::symlink_status(walked, error)) && !fs::exists(walked, error)) return walked;
    }
    return {};
}

/**
 * @brief Refuses, before anything is copied, a copy that would lack a file project.json
 *        names: one reached through a link to nothing, or one in a folder the copy leaves out
 *        (`excluded`: the checkpoints folder).
 * @throws std::runtime_error naming the key of project.json.
 */
void RequireNamedFiles(fs::path const& root, std::vector<NamedFile> const& named, std::vector<fs::path> const& excluded)
{
    for (NamedFile const& file : named)
    {
        std::string const what = "project.json \"" + file.key + "\" names " + file.path.generic_string();
        fs::path const dangling = DanglingLinkOn(root, file.path);
        if (!dangling.empty())
        {
            throw std::runtime_error(what + ", but " + dangling.string() + " is a link to nothing: a copy of the "
                + "project cannot hold it; restore what it points to, or change the path");
        }
        std::error_code missing;
        if (fs::exists(root / file.path, missing) && WithinAny(root / file.path, excluded))
        {
            throw std::runtime_error(what + ", which lies in a folder every copy of the project leaves out (its "
                + "checkpoints): the runs could not read it; move it elsewhere in the project");
        }
    }
}

/**
 * @brief Refuses a throw-away copy of a project whose trainings or evaluations would write
 *        outside it: its checkpoints folder, training checkpoint, policies, journal and
 *        curriculum progress must all resolve inside the copy.
 * @details project.json names them relative to the project; one that climbs out with ".."
 * (or a root without drive on Windows) would write into whatever lies there from the copy,
 * the original project included.
 * @throws std::runtime_error naming the key of project.json.
 */
void RequireWritesInside(schema::Project const& copy)
{
    std::vector<std::pair<char const*, fs::path>> written{{"checkpoints.root", copy.Checkpoints()},
        {"checkpoints.training", copy.LatestCheckpoint()}, {"checkpoints.policy", copy.Policy()},
        {"checkpoints.training_policy", copy.TrainingPolicy()}, {"journal", copy.Journal()}};
    if (!copy.externalCurriculumProgress.empty())
    {
        written.emplace_back("externalCurriculumProgress", copy.root / copy.externalCurriculumProgress);
    }
    for (auto const& [key, path] : written)
    {
        if (!Within(path, copy.root))
        {
            throw std::runtime_error(std::string("project.json \"") + key + "\" leads outside the project ("
                + path.lexically_relative(copy.root).generic_string() + "): a copy of it would write outside "
                + "itself, into the original or the other runs; keep the files of a run inside the project folder");
        }
    }
}

/** @brief Folder of the base snapshot in the output of a sweep, as in the folder of a search. */
constexpr char const* BaseFolderName = editor::TuneBaseFolderName;

/** @brief Suffix of the snapshot being made beside its place: `base.partial`. */
constexpr char const* PartialSuffix = ".partial";

/** @brief The folder a snapshot is made in before it takes the place of `base`. */
fs::path PartialSnapshotOf(fs::path const& base)
{
    return base.string() + PartialSuffix;
}

/**
 * @brief The snapshot of a project that every run of a sweep or a search copies, so that the
 *        project edited or rebuilt while they run reaches none: made by CopyProject beside its
 *        place (PartialSnapshotOf), then put in place once whole by Place().
 * @details A `base` folder is thus always a complete snapshot, and a copy that is refused
 * (or a start that fails before Place) removes its partial folder when it goes: a refused
 * start leaves nothing of it.
 */
class StagedSnapshot final
{
public:
    /**
     * @brief Copies `project` into the partial folder of `base`, replacing one an interrupted
     *        start may have left.
     * @throws std::runtime_error when CopyProject refuses; nothing of the copy is left then.
     */
    StagedSnapshot(fs::path const& project, fs::path base) : base_(std::move(base)), partial_(PartialSnapshotOf(base_))
    {
        fs::remove_all(partial_);
        try
        {
            (void)CopyProject(project, partial_);
        }
        catch (...)
        {
            Discard();
            throw;
        }
    }
    ~StagedSnapshot()
    {
        if (!placed_) Discard();
    }
    StagedSnapshot(StagedSnapshot const&) = delete;
    StagedSnapshot& operator=(StagedSnapshot const&) = delete;

    /** @brief Puts the snapshot in place of `base`, replacing a former one. */
    void Place()
    {
        fs::remove_all(base_);
        fs::rename(partial_, base_);
        placed_ = true;
    }

private:
    void Discard() noexcept
    {
        std::error_code ignored;
        fs::remove_all(partial_, ignored);
    }

    fs::path base_;
    fs::path partial_;
    bool placed_ = false;
};

/**
 * @brief Holds the folder of a sweep or a search for this process (runtime::WriterLock): a
 *        second sweep or search on it is refused until this one ends.
 * @details The operating system releases the lock when the process ends, killed or crashed
 * included, so a lock never outlives its holder; the empty lock file stays in the folder.
 * @throws std::runtime_error in plain words: another process holds the folder, or the folder
 *         cannot be locked at all (the operating system's reason given).
 */
runtime::WriterLock HoldFolder(fs::path const& folder)
{
    try
    {
        // WriterLock locks the folder of the files it is given: the summary's.
        return runtime::WriterLock({folder / editor::TuneSummaryName});
    }
    catch (runtime::WriterLockHeld const&)
    {
        throw std::runtime_error("another search or sweep is running on " + folder.string()
            + ": this one was not started; wait for it to end, or stop it");
    }
    catch (std::system_error const& failure)
    {
        throw std::runtime_error("cannot lock " + folder.string() + " for this search or sweep (" + failure.what()
            + "): this one was not started; check that the folder can be written");
    }
}

/** @brief How the training of a copy ended, read once it has exited with code 0. */
struct TrainingEnd final
{
    /** @brief The update of its last published generation; 0 without one. */
    std::uint64_t reached = 0;
    /** @brief Whether the curriculum it ran completed: its last stage passed its promotion. */
    bool curriculumCompleted = false;
};

/** @brief Whether the curriculum a copy runs has completed, as its status file says (CurriculumStatus). */
bool CurriculumCompleted(schema::Project const& copy)
{
    if (!copy.RunsCommonCurriculum()) return false;
    std::ifstream in(copy.CurriculumStatus(), std::ios::binary);
    if (!in) return false;
    std::optional<editor::CurriculumProgress> const progress =
        editor::ReadCurriculumProgress(editor::SettingsJson::parse(in, nullptr, false));
    return progress && progress->completed;
}

/**
 * @brief How the training of a copy ended, from what ppokit-run writes for every learner: the
 *        update of the generation it published (checkpoints/generation.json, whatever format
 *        the network keeps its own checkpoints in) and the status of its curriculum.
 * @throws std::runtime_error when the generation cannot be read.
 */
TrainingEnd ReadTrainingEnd(schema::Project const& copy)
{
    TrainingEnd end;
    if (std::optional<runtime::PublishedGeneration> const generation = runtime::ReadPublicationManifest(copy))
    {
        end.reached = generation->update;
    }
    end.curriculumCompleted = CurriculumCompleted(copy);
    return end;
}

/**
 * @brief Whether a training that ended with exit code 0 stopped short of `budget` for another
 *        reason than a completed curriculum (a time limit): it is then not scored.
 */
bool StoppedShort(TrainingEnd const& end, std::uint64_t budget) noexcept
{
    return end.reached < budget && !end.curriculumCompleted;
}

/** @brief Why a training that stopped short of its budget (StoppedShort) is not scored. */
std::string StoppedEarly(std::uint64_t reached, std::uint64_t budget)
{
    return "stopped at update " + std::to_string(reached) + " of " + std::to_string(budget)
        + " (a time limit), so it counts as a failed seed";
}

/** @brief What a run whose curriculum completed before `budget` notes: it is scored there. */
std::string CompletedEarly(std::uint64_t reached, std::uint64_t budget)
{
    return "curriculum completed at update " + std::to_string(reached) + " of " + std::to_string(budget)
        + ", evaluated there";
}

/**
 * @brief The name `reference` gives to its settings or its weights: optional when the sweep
 *        has only one variant of them.
 */
std::string ReferenceName(Json const& reference, char const* key, std::vector<Variant> const& variants, fs::path const& source)
{
    if (!reference.contains(key))
    {
        if (variants.size() == 1) return variants.front().name;
        throw std::runtime_error(source.string() + ": \"reference\" names one of the \"" + key + "\" of the sweep");
    }
    std::string const name = reference.at(key).is_string() ? reference.at(key).get<std::string>() : std::string();
    if (std::none_of(variants.begin(), variants.end(), [&](Variant const& variant) { return variant.name == name; }))
    {
        throw std::runtime_error(source.string() + ": \"reference\".\"" + key + "\" is not one of the \"" + key
            + "\" of the sweep");
    }
    return name;
}

/**
 * @brief Reads "reference" once the variants and the seeds of `spec` are known.
 * @throws std::runtime_error when it names no configuration of the sweep, when there is
 *         nothing to compare with it, or when a seed is listed twice (it would count twice).
 */
SweepReference ReadReference(Json const& reference, SweepSpec const& spec, fs::path const& source)
{
    if (!reference.is_object())
    {
        throw std::runtime_error(source.string() + ": \"reference\" is an object: {\"settings\": NAME, \"weights\": NAME}");
    }
    for (auto const& item : reference.items())
    {
        if (item.key() != "settings" && item.key() != "weights")
        {
            throw std::runtime_error(source.string() + ": unknown key '" + item.key() + "' in \"reference\"");
        }
    }
    if (spec.settings.size() * spec.weights.size() < 2)
    {
        throw std::runtime_error(source.string() + ": \"reference\" needs another configuration to compare");
    }
    if (std::set<std::uint64_t>(spec.seeds.begin(), spec.seeds.end()).size() != spec.seeds.size())
    {
        throw std::runtime_error(source.string() + ": \"reference\" needs distinct \"seeds\"");
    }
    return {ReferenceName(reference, "settings", spec.settings, source),
        ReferenceName(reference, "weights", spec.weights, source)};
}

/** @brief The name of a run, and of its folder in the output. */
std::string RunName(Variant const& settings, Variant const& weights, std::uint64_t seed)
{
    return settings.name + "__" + weights.name + "__seed" + std::to_string(seed);
}

/**
 * @brief Refuses a sweep of which two runs would share a folder.
 * @throws std::runtime_error naming the seed listed twice, or the two configurations.
 */
void RequireOwnFolders(SweepSpec const& spec, fs::path const& source)
{
    std::set<std::uint64_t> seeds;
    for (std::uint64_t const seed : spec.seeds)
    {
        if (seeds.insert(seed).second) continue;
        throw std::runtime_error(source.string() + ": \"seeds\" lists " + std::to_string(seed)
            + " twice: list each seed once");
    }
    std::map<std::string, std::string> folders;
    for (Variant const& settings : spec.settings)
    {
        for (Variant const& weights : spec.weights)
        {
            std::string folder = RunName(settings, weights, spec.seeds.front());
#if defined(_WIN32)
            // Names that differ by their case alone are one folder.
            std::transform(folder.begin(), folder.end(), folder.begin(),
                [](char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c; });
#endif
            std::string const configuration = settings.name + " / " + weights.name;
            auto const [former, added] = folders.emplace(folder, configuration);
            if (added) continue;
            throw std::runtime_error(source.string() + ": the configurations " + former->second + " and " + configuration
                + " would share the folder " + RunName(settings, weights, spec.seeds.front()) + ": rename one of them");
        }
    }
}

SweepSpec ReadSweep(fs::path const& path, fs::path const& project)
{
    Json const root = ReadJson(path);
    if (!root.is_object() || root.value("schema", "") != "ppokit.sweep/1")
    {
        throw std::runtime_error(path.string() + ": expected \"schema\": \"ppokit.sweep/1\"");
    }
    for (auto const& item : root.items())
    {
        static char const* const known[] = {"schema", "output", "updates", "seeds", "settings", "weights", "suite",
            "rank_by", "threads", "reference"};
        if (std::find_if(std::begin(known), std::end(known), [&](char const* key) { return item.key() == key; })
            == std::end(known))
        {
            throw std::runtime_error(path.string() + ": unknown key '" + item.key() + "'");
        }
    }
    SweepSpec spec;
    // Beside the spec unless it says otherwise: the project folder itself is never written.
    fs::path const folder = fs::absolute(path).parent_path();
    spec.output = folder / root.value("output", path.stem().string() + ".sweep");
    // Its checkpoints folder is the exception: no copy of the project holds it, and `tune` writes there too.
    fs::path const checkpoints = schema::LoadProject(project).Checkpoints();
    bool const besideRuns = Within(spec.output, checkpoints) && !Within(checkpoints, spec.output)
        && !Within(spec.output, checkpoints / editor::TuneFolderName);
    if (Within(spec.output, project) && !besideRuns)
    {
        throw std::runtime_error(path.string() + ": the sweep output " + spec.output.string()
            + " is inside the project; put the spec or its \"output\" outside it, or in a new folder of its checkpoints");
    }
    if (!root.contains("updates") || !root.at("updates").is_number_unsigned() || root.at("updates").get<std::uint64_t>() == 0)
    {
        throw std::runtime_error(path.string() + ": \"updates\" is the positive budget of every run");
    }
    spec.updates = root.at("updates").get<std::uint64_t>();
    if (!root.contains("seeds") || !root.at("seeds").is_array() || root.at("seeds").empty())
    {
        throw std::runtime_error(path.string() + ": \"seeds\" lists at least one seed");
    }
    for (Json const& seed : root.at("seeds"))
    {
        if (!seed.is_number_unsigned() || seed.get<std::uint64_t>() > std::numeric_limits<std::uint32_t>::max())
        {
            throw std::runtime_error(path.string() + ": a seed is an integer from 0 to 4294967295");
        }
        spec.seeds.push_back(seed.get<std::uint64_t>());
    }
    fs::path const training = schema::LoadProject(project).Training();
    if (fs::exists(training)) spec.section = SettingsSection(ReadJson(training));
    spec.settings = ReadVariants(root, "settings", spec.section.c_str(), path);
    spec.weights = ReadVariants(root, "weights", "rewards", path);
    if (!root.contains("suite") || !root.at("suite").is_string())
    {
        throw std::runtime_error(path.string() + ": \"suite\" names the eval/ suite that ranks the runs");
    }
    spec.suite = root.at("suite").get<std::string>();
    spec.rankBy = root.value("rank_by", std::string());
    if (root.contains("threads"))
    {
        spec.threads = Count(root.at("threads").dump(), "threads", false);
    }
    if (root.contains("reference")) spec.reference = ReadReference(root.at("reference"), spec, path);
    RequireOwnFolders(spec, path);
    return spec;
}

/** @brief One training run of the sweep: a settings variant, a weight variant, a seed. */
struct SweepRun final
{
    Variant const* settings = nullptr;
    Variant const* weights = nullptr;
    std::uint64_t seed = 0;
    std::string name;
    fs::path folder;

    fs::path Project() const { return folder / "project"; }
    fs::path Result() const { return folder / "result.json"; }
    fs::path Log() const { return folder / "run.log"; }
};

/** @brief What a run was asked, kept in its result.json: a later --resume compares only like with like. */
Json RunRequest(SweepSpec const& spec, SweepRun const& run)
{
    Json request{{"updates", spec.updates}, {"suite", spec.suite}, {spec.section, run.settings->values},
        {"rewards", run.weights->values}};
    // Without its evaluations during training, a finished run cannot tell when it passed.
    if (spec.RanksSpeed()) request["evaluates_during_training"] = true;
    return request;
}

/**
 * @brief Makes the throw-away copy of the project a run of a sweep or a search trains:
 *        `run.Project()`, a copy of the base snapshot (CopyProject), with the run's overrides
 *        applied to its training.json and task.json.
 * @param base The base snapshot of the sweep or the search (StagedSnapshot).
 * @throws std::runtime_error when the project cannot be copied that way; the original is
 *         never written.
 */
void PrepareCopy(fs::path const& base, SweepRun const& run)
{
    fs::path const target = run.Project();
    fs::remove_all(target);
    schema::Project const copy = CopyProject(base, target);
    Json training = ReadJson(copy.Training());
    Json& settings = training[SettingsSection(training)];
    for (auto const& item : run.settings->values.items())
    {
        settings[item.key()] = item.value();
    }
    settings["seed"] = run.seed;
    WriteJson(copy.Training(), training, "training settings of a run");
    if (!run.weights->values.empty())
    {
        Json task = ReadJson(copy.Task());
        for (auto const& item : run.weights->values.items())
        {
            if (!task.contains("rewards") || !task.at("rewards").contains(item.key()) || !item.value().is_number())
            {
                throw std::runtime_error("sweep: weights '" + run.weights->name + "': '" + item.key()
                    + "' is not a reward channel of task.json, or its weight is not a number");
            }
            task["rewards"][item.key()]["weight"] = item.value();
        }
        WriteJson(copy.Task(), task, "task of a run");
    }
}

/**
 * @brief Whether the result of a sweep run is of a training that ended with exit code 0 before
 *        the `budget` and whose curriculum did not complete (a time limit): its "updates" fall
 *        short, and it has no "curriculum_completed".
 */
bool StoppedBeforeTheBudget(Json const& result, std::uint64_t budget)
{
    return result.value("train_exit", -1) == 0 && result.value("updates", std::uint64_t{0}) < budget
        && !result.value("curriculum_completed", false);
}

/** @brief File of a run's reward weights, beside its copy (`train --reward-weights`). */
constexpr char const* RunRewardWeightsFile = "reward_weights.json";

/**
 * @brief Gives a run of a weights variant its weights: written beside its copy and passed to
 *        `train --reward-weights`. The copy shares the environment library, whose weights
 *        are compiled from task.json: the copy's task.json alone would change nothing.
 */
void AddRewardWeights(SweepRun const& run, std::vector<std::string>& arguments)
{
    if (run.weights->values.empty()) return;
    fs::path const file = run.folder / RunRewardWeightsFile;
    WriteJson(file, run.weights->values, "reward weights of a run");
    arguments.insert(arguments.end(), {"--reward-weights", file.string()});
}

/** @brief Runs `program arguments` in `folder`, appending its output to `log`; its exit code. */
int RunLogged(fs::path const& program, std::vector<std::string> const& arguments, fs::path const& folder,
    fs::path const& log)
{
    editor::Process process;
    process.Start(program, arguments, folder);
    std::ofstream out(log, std::ios::binary | std::ios::app);
    out << "$ " << process.CommandLine() << '\n';
    while (process.Running())
    {
        for (std::string const& line : process.TakeLines()) out << line << '\n';
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    for (std::string const& line : process.TakeLines()) out << line << '\n';
    return process.ExitCode().value_or(-1);
}

/**
 * @brief Trains one run on its copy for the common budget, then evaluates its last policy on
 *        the suite (seeds disjoint from training: the suite's own), and records the figures.
 * @details For a training that ended with exit code 0, "updates" is the update it reached
 * (ReadTrainingEnd). One that ended before the budget because its curriculum completed is
 * evaluated there and marked "curriculum_completed"; one that ended before it otherwise (a
 * time limit) is not evaluated, and Summarize counts it as failed.
 * @param base The base snapshot of the sweep (StagedSnapshot).
 */
void Execute(fs::path const& self, fs::path const& base, SweepSpec const& spec, SweepRun const& run)
{
    fs::create_directories(run.folder);
    fs::remove(run.Log());
    PrepareCopy(base, run);
    auto const started = std::chrono::steady_clock::now();
    std::string const copy = run.Project().string();
    std::vector<std::string> arguments{"train", "--project", copy, "--fresh", "--updates", std::to_string(spec.updates),
        "--threads", std::to_string(spec.threads)};
    if (!spec.RanksSpeed()) arguments.insert(arguments.end(), {"--evaluate-every", "1000000000"});
    AddRewardWeights(run, arguments);
    int const trained = RunLogged(self, arguments, run.folder, run.Log());
    double const seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    Json result{{"run", run.name}, {"settings", run.settings->name}, {"weights", run.weights->name},
        {"seed", run.seed}, {"request", RunRequest(spec, run)}, {"train_exit", trained}, {"train_seconds", seconds}};
    schema::Project const copied = schema::LoadProject(run.Project());
    if (trained == 0)
    {
        TrainingEnd const end = ReadTrainingEnd(copied);
        result["updates"] = end.reached;
        if (end.curriculumCompleted && end.reached < spec.updates) result["curriculum_completed"] = true;
    }
    if (fs::exists(copied.Journal()))
    {
        runtime::RunLog const log = runtime::LoadRunLog(copied.Journal());
        std::uint64_t steps = 0;
        for (runtime::UpdateRecord const& update : log.updates) steps += update.rewards.steps;
        result["transitions"] = steps;
        if (spec.RanksSpeed() && trained == 0)
        {
            // Never passed: one update after the budget, worse than any run that passed.
            std::uint64_t first = spec.updates + 1;
            for (runtime::EvaluationRecord const& evaluation : log.evaluations)
                if (evaluation.suite == spec.suite && evaluation.passed) first = std::min(first, evaluation.update);
            result[editor::FirstPassUpdate] = first;
        }
        result["transitions_per_second"] = seconds > 0.0 ? static_cast<double>(steps) / seconds : 0.0;
    }
    bool const complete = trained == 0 && !StoppedBeforeTheBudget(result, spec.updates);
    int const evaluated = !complete
        ? -1
        : RunLogged(self, {"eval", "--project", copy, "--suite", spec.suite, "--model", "LATEST"}, run.folder, run.Log());
    result["eval_exit"] = evaluated;
    fs::path const report = copied.Checkpoints() / ("evaluation_" + spec.suite + ".json");
    if (complete && fs::exists(report))
    {
        Json const evaluation = ReadJson(report);
        result["metrics"] = evaluation.value("metrics", Json::object());
        result["aggregates"] = evaluation.value("aggregates", Json::object());
        result["passed"] = evaluation.value("passed", false);
    }
    WriteJson(run.Result(), result, "result of a run");
}

double Median(std::vector<double> values)
{
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    std::size_t const middle = values.size() / 2;
    return values.size() % 2 == 1 ? values[middle] : 0.5 * (values[middle - 1] + values[middle]);
}

/**
 * @brief The value of the ranking metric in a run's result: a built-in metric ("metrics") or
 *        one of the task ("aggregates", e.g. success.rate); nothing when the run has none.
 */
std::optional<double> RankedValue(Json const& result, std::string const& metric)
{
    if (metric == editor::FirstPassUpdate)
        return result.contains(metric) ? std::optional<double>(result.at(metric).get<double>()) : std::nullopt;
    for (char const* const section : {"metrics", "aggregates"})
    {
        Json const values = result.value(section, Json::object());
        if (values.contains(metric) && values.at(metric).is_number()) return values.at(metric).get<double>();
    }
    return std::nullopt;
}

/** @brief Whether a program of a run ended by itself: the rule the Studio reads the end of a program with. */
using editor::EndedByItself;

/** @brief Exit code of an evaluation whose gates did not pass: it ran and gave its scores. */
constexpr int GatesNotPassed = 3;

/**
 * @brief Whether a run says something of its settings: it trained and was evaluated as planned,
 *        or its training failed by itself (a divergence, at the first update included).
 * @details One stopped early (a time limit, a request to stop) had another budget. One refused
 *          at its start opened no journal, so its result has no "transitions".
 * @param result Its result.json; a run whose copy could not be made has none.
 * @param updates Budget of the runs.
 */
bool TriedItsSettings(Json const& result, std::uint64_t updates)
{
    int const trained = result.value("train_exit", 0);
    if (trained != 0) return EndedByItself(trained) && result.contains("transitions");
    int const evaluated = result.value("eval_exit", 0);
    return !StoppedBeforeTheBudget(result, updates) && (evaluated == 0 || evaluated == GatesNotPassed);
}

/** @brief Whether the finished run of `result` was asked the same as `run`, whatever the order of the keys. */
bool AskedTheSame(Json const& result, SweepSpec const& spec, SweepRun const& run)
{
    nlohmann::json asked = result.at("request");
    // A run that also evaluated during training trained the same way: it has its final score too.
    if (!spec.RanksSpeed() && asked.is_object()) asked.erase("evaluates_during_training");
    return asked == nlohmann::json(RunRequest(spec, run));
}

/**
 * @brief Refuses to publish or compare finished runs that another version of the spec asked for.
 * @throws std::runtime_error naming the first run made with other updates, suite or values.
 * @return How many finished runs do not record their request (written by an older version).
 */
std::size_t CheckFinishedRuns(SweepSpec const& spec, std::vector<SweepRun> const& runs)
{
    std::size_t unrecorded = 0;
    for (SweepRun const& run : runs)
    {
        if (!fs::exists(run.Result())) continue;
        Json const result = ReadJson(run.Result());
        if (!result.contains("request") && spec.RanksSpeed())
        {
            throw std::runtime_error("sweep: " + run.name + " was made by an older version, which does not say when the "
                "suite passed: choose another \"output\"");
        }
        if (!result.contains("request")) ++unrecorded;
        else if (!AskedTheSame(result, spec, run))
        {
            throw std::runtime_error("sweep: " + run.name
                + " was run with other \"updates\", \"suite\", \"rank_by\" or values: its result does not answer this sweep. Choose "
                  "another \"output\", or remove its result.json to run it again");
        }
    }
    return unrecorded;
}

/** @brief Whether two files say the same: the same JSON for JSON files, the same bytes for the others. */
bool SameContent(fs::path const& left, fs::path const& right)
{
    auto const bytes = [](fs::path const& path) {
        std::ifstream in(path, std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    };
    std::string const first = bytes(left);
    std::string const second = bytes(right);
    if (first == second) return true;
    if (left.extension() != ".json") return false;
    nlohmann::json const one = nlohmann::json::parse(first, nullptr, false);
    nlohmann::json const other = nlohmann::json::parse(second, nullptr, false);
    return !one.is_discarded() && !other.is_discarded() && one == other;
}

/**
 * @brief What changed in the project since the snapshot a resumed sweep keeps, for a note.
 * @param base The snapshot (StagedSnapshot).
 * @param suite The suite that ranks the runs.
 * @return Names of files and of the suite, separated by ", "; empty when nothing the runs read changed.
 * @throws std::runtime_error when the snapshot is of another project.
 */
std::string ChangedSince(fs::path const& base, fs::path const& project, std::string const& suite)
{
    schema::Project const kept = schema::LoadProject(base);
    schema::Project const current = schema::LoadProject(project);
    if (kept.name != current.name)
    {
        throw std::runtime_error("sweep: " + base.parent_path().string() + " holds the runs of the project '" + kept.name
            + "', not of '" + current.name + "': choose another \"output\"");
    }
    std::vector<fs::path> files{current.Task().lexically_relative(current.root),
        current.Network().lexically_relative(current.root), current.Training().lexically_relative(current.root)};
    for (NamedFile const& named : FilesNamedBy(current)) files.push_back(named.path);
    std::string changed;
    auto const add = [&changed](std::string const& what) { changed += (changed.empty() ? "" : ", ") + what; };
    for (fs::path const& file : files)
    {
        std::error_code missing;
        bool const now = fs::is_regular_file(current.root / file, missing);
        if (now != fs::is_regular_file(kept.root / file, missing)
            || (now && !SameContent(current.root / file, kept.root / file)))
            add(file.generic_string());
    }
    auto const identity = [&suite](schema::Project const& of) -> std::string {
        try
        {
            return eval::SuiteSha256(RankingSuite(ProjectSuites(of, schema::LoadTaskSchema(of.Task())), suite));
        }
        catch (std::exception const&)
        {
            return {}; // A suite that no longer reads has changed.
        }
    };
    if (identity(kept) != identity(current)) add("the suite '" + suite + "'");
    return changed;
}

/** @brief The figures of one configuration over the seeds of the sweep, in the order of the spec. */
struct ConfigurationScores final
{
    std::string settings;
    std::string weights;
    editor::TuneRungResult figures;
    /** @brief Seeds whose run says nothing of the settings (TriedItsSettings). */
    std::size_t untried = 0;
};

/**
 * @brief Every other configuration against the reference of the spec, over the same training
 *        seeds, in the order of the spec (editor::CompareSeeds, corrected for their number).
 */
Json CompareWithReference(SweepSpec const& spec, std::vector<ConfigurationScores> const& configurations)
{
    auto const isReference = [&](ConfigurationScores const& configuration) {
        return configuration.settings == spec.reference->settings && configuration.weights == spec.reference->weights;
    };
    ConfigurationScores const& reference = *std::find_if(configurations.begin(), configurations.end(), isReference);
    Json rows = Json::array();
    std::vector<editor::SeedComparison> comparisons;
    std::vector<std::size_t> comparedRows;
    for (ConfigurationScores const& configuration : configurations)
    {
        if (isReference(configuration)) continue;
        Json& row = rows.emplace_back(Json{{"settings", configuration.settings}, {"weights", configuration.weights}});
        if (std::size_t const untried = reference.untried + configuration.untried; untried != 0)
        {
            row["not_carried_out"] = untried;
            row["verdict"] = "not compared";
            continue;
        }
        std::vector<editor::SeedPair> pairs;
        for (std::size_t seed = 0; seed < spec.seeds.size(); ++seed)
        {
            // A run that never passed has no known time, only a worse one: a distance of one update from the
            // budget would make it the smallest loss.
            auto const known = [&spec](std::optional<double> score) {
                return spec.RanksSpeed() && score && *score > static_cast<double>(spec.updates) ? std::nullopt : score;
            };
            pairs.push_back({known(reference.figures.seeds.at(seed).score), known(configuration.figures.seeds.at(seed).score)});
        }
        comparedRows.push_back(rows.size() - 1);
        comparisons.push_back(editor::CompareSeeds(pairs, spec.higherIsBetter));
    }
    editor::AdjustForComparisons(comparisons);
    for (std::size_t index = 0; index < comparisons.size(); ++index)
    {
        editor::SeedComparison const& comparison = comparisons[index];
        rows[comparedRows[index]].update(Json{{"better", comparison.better}, {"worse", comparison.worse},
            {"equal", comparison.equal},
            {"median_difference", comparison.medianDifference ? Json(*comparison.medianDifference) : Json()},
            {"p_value", comparison.pValue}, {"adjusted_p_value", comparison.adjustedPValue},
            {"verdict", editor::SeedVerdict(comparison)}});
    }
    return Json{{"settings", reference.settings}, {"weights", reference.weights}, {"risk", editor::SeedComparisonRisk},
        {"seeds", spec.seeds.size()}, {"fewest_seeds", editor::FewestSeedsToConclude(comparisons.size())},
        {"comparisons", rows}};
}

/**
 * @brief The figures of each configuration (settings x weights) over its seeds, ranked as a
 *        search ranks its candidates (editor::RankTune): fewer failed seeds first (a run
 *        without result, whose result has no score, or whose training stopped before the
 *        budget without completing its curriculum: "stopped_early" counts those), then the
 *        better mean of the ranking metric over the evaluated seeds, then the higher mean
 *        return; still tied, the order of the spec (settings, then weights) stays. Runs whose
 *        curriculum completed before the budget are scored, and "curriculum_completed" counts them.
 */
Json Summarize(SweepSpec const& spec, std::vector<SweepRun> const& runs)
{
    Json configurations = Json::array();
    std::vector<editor::TuneRungResult> ranked;
    std::vector<ConfigurationScores> scored;
    for (Variant const& settings : spec.settings)
    {
        for (Variant const& weights : spec.weights)
        {
            std::vector<double> scores;
            double seconds = 0.0;
            double transitions = 0.0;
            std::size_t passed = 0;
            std::size_t stoppedEarly = 0;
            std::size_t completedEarly = 0;
            std::size_t untried = 0;
            std::size_t neverPassed = 0;
            std::size_t stoppedUnrecorded = 0;
            editor::TuneRungResult figures;
            Json seeds = Json::array();
            for (SweepRun const& run : runs)
            {
                if (run.settings != &settings || run.weights != &weights) continue;
                editor::TuneSeedScore& seed = figures.seeds.emplace_back();
                seed.seed = run.seed;
                if (!fs::exists(run.Result()))
                {
                    ++untried;
                    continue;
                }
                Json const result = ReadJson(run.Result());
                untried += TriedItsSettings(result, spec.updates) ? 0 : 1;
                seeds.push_back(run.seed);
                seconds += result.value("train_seconds", 0.0);
                transitions += result.value("transitions", 0.0);
                Json const metrics = result.value("metrics", Json::object());
                if (StoppedBeforeTheBudget(result, spec.updates))
                {
                    ++stoppedEarly;
                    stoppedUnrecorded += result.contains("request") ? 0 : 1;
                    continue;
                }
                completedEarly += result.value("curriculum_completed", false) ? 1 : 0;
                std::optional<double> const score = RankedValue(result, spec.rankBy);
                if (!score)
                {
                    continue;
                }
                seed.score = score;
                if (metrics.contains("mean_return") && metrics.at("mean_return").is_number())
                    seed.meanReturn = metrics.at("mean_return").get<double>();
                scores.push_back(*score);
                neverPassed += spec.RanksSpeed() && *score > static_cast<double>(spec.updates) ? 1 : 0;
                passed += result.value("passed", false) ? 1 : 0;
            }
            editor::SummarizeTuneRung(figures);
            double variance = 0.0;
            for (double const score : scores) variance += (score - figures.mean) * (score - figures.mean);
            double const deviation = scores.size() < 2 ? 0.0 : std::sqrt(variance / static_cast<double>(scores.size() - 1));
            configurations.push_back(Json{{"settings", settings.name}, {"weights", weights.name}, {"seeds", seeds},
                {"evaluated", figures.evaluated}, {"failed", editor::TuneFailedSeeds(figures)},
                {"stopped_early", stoppedEarly}, {"curriculum_completed", completedEarly}, {"mean", figures.mean},
                {"median", Median(scores)}, {"std", deviation},
                {"min", scores.empty() ? 0.0 : *std::min_element(scores.begin(), scores.end())},
                {"max", scores.empty() ? 0.0 : *std::max_element(scores.begin(), scores.end())},
                {"mean_return", figures.meanReturn},
                {"gates_passed", scores.empty() ? 0.0 : static_cast<double>(passed) / static_cast<double>(scores.size())},
                {"transitions", transitions}, {"train_seconds", seconds},
                {"transitions_per_second", seconds > 0.0 ? transitions / seconds : 0.0}});
            if (spec.RanksSpeed()) configurations.back()["never_passed"] = neverPassed;
            // Written only when there are some: these may have been asked for fewer updates.
            if (stoppedUnrecorded != 0) configurations.back()["stopped_early_unrecorded"] = stoppedUnrecorded;
            scored.push_back({settings.name, weights.name, figures, untried});
            ranked.push_back(std::move(figures));
        }
    }
    Json sorted = Json::array();
    for (std::size_t const position : editor::RankTune(ranked, spec.higherIsBetter))
    {
        sorted.push_back(configurations.at(position));
    }
    Json summary{{"schema", "ppokit.sweep-summary/1"}, {"suite", spec.suite}, {"rank_by", spec.rankBy},
        {"prefer", spec.higherIsBetter ? "higher" : "lower"}, {"updates", spec.updates}, {"configurations", sorted}};
    if (spec.reference) summary["reference"] = CompareWithReference(spec, scored);
    return summary;
}

/** @brief The comparisons of CompareWithReference as text. */
std::string FormatComparisons(Json const& reference, bool speed)
{
    std::ostringstream text;
    text << "Against " << reference.at("settings").get<std::string>() << " / " << reference.at("weights").get<std::string>()
         << ", training seed by training seed ("
         << (speed ? "a run that never passed or failed is worse than any that passed" : "a failed seed is worse than any score")
         << "):\n";
    std::size_t const fewest = reference.at("fewest_seeds").get<std::size_t>();
    std::size_t compared = 0;
    for (Json const& row : reference.at("comparisons"))
    {
        text << "  " << row.at("settings").get<std::string>() << " / " << row.at("weights").get<std::string>() << ": "
             << row.at("verdict").get<std::string>();
        if (row.contains("not_carried_out"))
        {
            text << ", " << row.at("not_carried_out") << " of its runs or of the reference's did not end as planned. See "
                 << "their run.log, remove the cause and their result.json, then use --resume\n";
            continue;
        }
        ++compared;
        text << " (better on " << row.at("better") << ", worse on " << row.at("worse") << ", equal on " << row.at("equal") << "; ";
        if (row.at("median_difference").is_number())
            text << "median difference " << editor::GeneralText(row.at("median_difference").get<double>(), 4) << "; ";
        text << "p " << editor::GeneralText(row.at("adjusted_p_value").get<double>(), 3) << ")";
        if (row.at("adjusted_p_value") >= reference.at("risk")
            && row.at("better").get<std::size_t>() + row.at("worse").get<std::size_t>() < fewest)
            text << ": it takes at least " << fewest << " seeds that differ";
        text << '\n';
    }
    if (compared != 0)
    {
        text << "  Two-sided exact signed-rank test" << (compared > 1 ? ", p corrected for the comparisons (Holm)" : "")
             << ", risk " << editor::GeneralText(100.0 * reference.at("risk").get<double>(), 3)
             << " %. \"no difference shown\" does not mean equal.\n";
    }
    return text.str();
}

std::string FormatSummary(Json const& summary)
{
    std::ostringstream text;
    text << "Ranked by " << summary.at("rank_by").get<std::string>() << " ("
         << summary.value("prefer", std::string("higher"))
         << " is better; fewer failed seeds first; ties: higher mean return) on suite '"
         << summary.at("suite").get<std::string>() << "' (mean over the evaluated seeds; no configuration is promoted):\n";
    char line[256];
    std::snprintf(line, sizeof(line), "  %-4s %-20s %-16s %5s %6s %9s %9s %9s %9s %9s %12s\n", "rank", "settings",
        "weights", "seeds", "failed", "mean", "median", "std", "min", "max", "steps/s");
    text << line;
    std::size_t rank = 1;
    for (Json const& configuration : summary.at("configurations"))
    {
        std::snprintf(line, sizeof(line), "  %-4zu %-20.20s %-16.16s %5zu %6zu %9.4g %9.4g %9.4g %9.4g %9.4g %12.4g\n",
            rank++, configuration.at("settings").get<std::string>().c_str(),
            configuration.at("weights").get<std::string>().c_str(), configuration.at("evaluated").get<std::size_t>(),
            configuration.at("failed").get<std::size_t>(), configuration.at("mean").get<double>(),
            configuration.at("median").get<double>(), configuration.at("std").get<double>(),
            configuration.at("min").get<double>(), configuration.at("max").get<double>(),
            configuration.at("transitions_per_second").get<double>());
        text << line;
    }
    std::uint64_t const budget = summary.at("updates").get<std::uint64_t>();
    for (Json const& configuration : summary.at("configurations"))
    {
        std::string const name = configuration.at("settings").get<std::string>() + " / "
            + configuration.at("weights").get<std::string>();
        std::size_t const stopped = configuration.value("stopped_early", std::size_t{0});
        std::size_t const completed = configuration.value("curriculum_completed", std::size_t{0});
        if (stopped != 0)
        {
            text << "  " << name << ": " << stopped << (stopped == 1 ? " run" : " runs") << " stopped before update "
                 << budget
                 << (configuration.contains("stopped_early_unrecorded")
                            ? " (a time limit, or fewer updates asked by an older version of the sweep)"
                            : " (a time limit)")
                 << ": counted as failed seeds, see their run.log\n";
        }
        if (completed != 0)
        {
            text << "  " << name << ": " << completed << (completed == 1 ? " run" : " runs")
                 << " completed the curriculum before update " << budget << ": evaluated where it ended\n";
        }
        if (std::size_t const never = configuration.value("never_passed", std::size_t{0}); never != 0)
        {
            text << "  " << name << ": " << never << (never == 1 ? " run" : " runs") << " never passed within " << budget
                 << " updates: counted as " << budget + 1 << '\n';
        }
    }
    if (summary.contains("reference")) text << FormatComparisons(summary.at("reference"), summary.at("rank_by") == editor::FirstPassUpdate);
    return text.str();
}

/**
 * @brief The ranking of a sweep: its suite must be in eval/, and "rank_by" a metric that suite
 *        reports; without "rank_by", the suite's own goal (its first "best" criterion, else
 *        its first gate, else mean_return), in the direction it prefers. editor::FirstPassUpdate
 *        ranks by learning speed: sooner is better.
 * @throws std::runtime_error for an unknown suite or metric, before anything runs.
 */
void ResolveRanking(fs::path const& project, SweepSpec& spec)
{
    schema::Project const source = schema::LoadProject(project);
    schema::TaskSchema const task = schema::LoadTaskSchema(source.Task());
    std::vector<eval::EvaluationSuite> const suites = ProjectSuites(source, task);
    if (suites.empty()) throw std::runtime_error("sweep: the project has no evaluation suite in eval/");
    eval::EvaluationSuite const suite = RankingSuite(suites, spec.suite);
    if (spec.RanksSpeed())
    {
        // Each stage plays the suite its own way: passing it on the first, easy one is no speed.
        if (source.RunsCommonCurriculum())
            throw std::runtime_error("sweep: \"rank_by\": \"" + spec.rankBy + "\" does not work with a curriculum yet: during "
                "training the suite is played at the current stage, so an easy stage would count as success. Pause it "
                "(\"curriculumEnabled\": false in project.json) or rank by a score");
        if (suite.everyUpdates > spec.updates)
            throw std::runtime_error("sweep: '" + suite.name + "' runs every " + std::to_string(suite.everyUpdates)
                + " updates during training, more than the " + std::to_string(spec.updates)
                + " \"updates\" of a run: \"" + spec.rankBy + "\" could not tell when it passes");
        if (suite.everyUpdates == 0)
            throw std::runtime_error("sweep: \"rank_by\": \"" + spec.rankBy + "\" needs a suite that runs during training. Add "
                "\"during_training\": { \"every_updates\": 10 } to '" + suite.name + "' in eval/, or choose another suite");
        if (suite.gates.empty())
            throw std::runtime_error("sweep: \"rank_by\": \"" + spec.rankBy + "\" needs a suite with \"gates\": without a "
                "condition, '" + suite.name + "' passes at its first evaluation");
        spec.higherIsBetter = false;
        return;
    }
    TuneRanking const ranking = ChooseRanking(suite, spec.rankBy, eval::MetricNames(task.metrics));
    spec.rankBy = ranking.metric;
    spec.higherIsBetter = ranking.higherIsBetter;
}

/**
 * @brief Whether the output of a sweep holds anything of a former one: entries other than the
 *        lock file (which stays once released) and the partial snapshot of a start that was
 *        refused or interrupted (`base` being its snapshot).
 */
bool HoldsRuns(fs::path const& output, fs::path const& base)
{
    std::error_code missing;
    if (!fs::is_directory(output, missing)) return false;
    fs::path const partial = PartialSnapshotOf(base).filename();
    for (fs::directory_entry const& entry : fs::directory_iterator(output))
    {
        fs::path const name = entry.path().filename();
        if (name != runtime::WriterLockFileName && name != partial) return true;
    }
    return false;
}

int Sweep(int argc, char** argv)
{
    fs::path project;
    fs::path specPath;
    std::size_t parallel = 1;
    bool resume = false;
    for (int index = 2; index < argc; ++index)
    {
        std::string const argument = argv[index];
        if (argument == "--project") project = Value(argc, argv, index, argument);
        else if (argument == "--spec") specPath = Value(argc, argv, index, argument);
        else if (argument == "--parallel") parallel = Count(Value(argc, argv, index, argument), argument, false);
        else if (argument == "--resume") resume = true;
        else throw ToolUsageError("unknown argument '" + argument + "'");
    }
    if (project.empty() || specPath.empty())
    {
        throw ToolUsageError("sweep requires --project DIR and --spec FILE");
    }
    project = fs::absolute(project);
    SweepSpec spec = ReadSweep(specPath, project);
    fs::path const self = SelfPath(argv[0]);
    fs::path const base = spec.output / BaseFolderName;
    // The runs copy the snapshot, not the project: a resumed sweep that times its runs asks the snapshot.
    bool const keepsSnapshot = resume && fs::is_directory(base);
    if (!keepsSnapshot) RequireBuilt(schema::LoadProject(project));
    try { ResolveRanking(keepsSnapshot && spec.RanksSpeed() ? base : project, spec); }
    catch (std::exception const& error)
    {
        if (!keepsSnapshot || !spec.RanksSpeed()) throw;
        throw std::runtime_error(std::string(error.what())
            + ". (The project may be right now, but this sweep keeps the copy it started from: choose another \"output\")");
    }
    if (!resume && HoldsRuns(spec.output, base))
    {
        throw std::runtime_error("sweep: " + spec.output.string()
            + " already holds runs: --resume completes them, or choose another \"output\"");
    }
    fs::create_directories(spec.output);
    runtime::WriterLock const held = HoldFolder(spec.output);
    // --resume keeps the snapshot the finished runs were copied from.
    if (!keepsSnapshot)
    {
        StagedSnapshot snapshot(project, base);
        snapshot.Place();
    }
    std::vector<SweepRun> runs;
    for (Variant const& settings : spec.settings)
    {
        for (Variant const& weights : spec.weights)
        {
            for (std::uint64_t const seed : spec.seeds)
            {
                SweepRun run;
                run.settings = &settings;
                run.weights = &weights;
                run.seed = seed;
                run.name = RunName(settings, weights, seed);
                run.folder = spec.output / run.name;
                runs.push_back(std::move(run));
            }
        }
    }
    std::size_t const unrecorded = CheckFinishedRuns(spec, runs);
    std::string const changed = keepsSnapshot ? ChangedSince(base, project, spec.suite) : std::string();
    std::vector<SweepRun const*> pending;
    for (SweepRun const& run : runs)
    {
        // A finished run keeps its result: --resume only runs the others again, from the start.
        if (!fs::exists(run.Result())) pending.push_back(&run);
    }
    std::cout << "Sweep: " << runs.size() << " runs (" << spec.settings.size() << " settings x " << spec.weights.size()
              << " weight sets x " << spec.seeds.size() << " seeds), " << pending.size() << " to run, " << parallel
              << " at once, " << spec.updates << " updates each, into " << spec.output.string() << ".\n";
    if (spec.reference)
    {
        std::size_t const fewest = editor::FewestSeedsToConclude(spec.settings.size() * spec.weights.size() - 1);
        if (spec.seeds.size() < fewest)
        {
            std::cout << "  " << spec.seeds.size() << (spec.seeds.size() == 1 ? " seed" : " seeds")
                      << " cannot show a difference: list at least " << fewest << ".\n";
        }
    }
    if (unrecorded != 0)
    {
        std::cout << "  " << unrecorded << (unrecorded == 1 ? " finished run does" : " finished runs do")
                  << " not record what they were asked (an older version made them) and are used as they are: check that "
                     "\"updates\", \"suite\" and the values have not changed since.\n";
    }
    if (!changed.empty())
    {
        std::cout << "  The project changed since this sweep started (" << changed << "): every run, new ones included, "
                     "uses the copy made then. Choose another \"output\" to sweep the project as it is now.\n";
    }
    std::size_t next = 0;
    std::vector<std::string> failures;
    std::mutex lock;
    RunOnThreads(std::min(parallel, pending.size()), [&] {
        for (;;)
        {
            SweepRun const* run = nullptr;
            {
                std::lock_guard<std::mutex> guard(lock);
                if (next == pending.size()) return;
                run = pending[next++];
                std::cout << "  start " << run->name << std::endl;
            }
            try
            {
                Execute(self, base, spec, *run);
                std::lock_guard<std::mutex> guard(lock);
                std::cout << "  done  " << run->name << std::endl;
            }
            catch (std::exception const& error)
            {
                std::lock_guard<std::mutex> guard(lock);
                failures.push_back(run->name + ": " + error.what());
                std::cout << "  failed " << run->name << ": " << error.what() << std::endl;
            }
        }
    });
    Json const summary = Summarize(spec, runs);
    WriteJson(spec.output / "summary.json", summary, "sweep summary");
    std::string const text = FormatSummary(summary);
    WriteText(spec.output / "summary.txt", text, "sweep summary");
    std::cout << text << std::flush;
    Json const& configurations = summary.at("configurations");
    if (std::all_of(configurations.begin(), configurations.end(),
            [](Json const& configuration) { return configuration.at("evaluated").get<std::size_t>() == 0; }))
    {
        throw std::runtime_error("sweep: no run was evaluated, so nothing is ranked: read the run.log files in "
            + spec.output.string() + ", correct the project or the settings, then start again in another output folder");
    }
    return failures.empty() ? 0 : 1;
}

// ---------------------------------------------------------------------------------------------
// ppokit-run tune

/** @brief Folder of the runs of a search, in checkpoints/tune. */
constexpr char const* TuneRunsFolder = "runs";
/** @brief Threads of each training of a search: one, so that a run is the same whatever runs beside it. */
constexpr char const* TuneTrainThreads = "1";
/** @brief `--evaluate-every` of the trainings of a sweep and of a search: no campaign during training. */
constexpr char const* NoTrainingCampaign = "1000000000";
constexpr std::uint64_t LargestSeed = std::numeric_limits<std::uint32_t>::max();

struct TuneOptions final
{
    fs::path project;
    std::uint64_t budget = editor::DefaultTuneBudgetUpdates;
    std::size_t parallel = 1;
    std::size_t seeds = editor::DefaultTuneSeeds;
    std::string suite;
    std::string rankBy;
    bool apply = false;
    /** @brief Whether an option of a search was given: --apply takes none. */
    bool searchOption = false;
};

TuneOptions ReadTuneOptions(int argc, char** argv)
{
    TuneOptions options;
    for (int index = 2; index < argc; ++index)
    {
        std::string const argument = argv[index];
        if (argument == "--project")
        {
            options.project = Value(argc, argv, index, argument);
            continue;
        }
        if (argument == "--apply")
        {
            options.apply = true;
            continue;
        }
        options.searchOption = true;
        if (argument == "--budget-updates") options.budget = Count(Value(argc, argv, index, argument), argument, false);
        else if (argument == "--parallel") options.parallel = Count(Value(argc, argv, index, argument), argument, false);
        else if (argument == "--seeds") options.seeds = Count(Value(argc, argv, index, argument), argument, false);
        else if (argument == "--suite") options.suite = Value(argc, argv, index, argument);
        else if (argument == "--rank-by") options.rankBy = Value(argc, argv, index, argument);
        else throw ToolUsageError("unknown argument '" + argument + "'");
    }
    if (options.project.empty())
    {
        throw ToolUsageError("tune requires --project DIR");
    }
    if (options.apply && options.searchOption)
    {
        throw ToolUsageError("tune --apply writes the winner of the last search: it takes --project DIR alone");
    }
    if (options.seeds < editor::MinimumTuneSeeds)
    {
        throw ToolUsageError("tune --seeds is at least " + std::to_string(editor::MinimumTuneSeeds)
            + ": with one seed per candidate the noise of the seeds cannot be measured, so no candidate could ever "
              "replace the current settings");
    }
    return options;
}

/** @brief The seeds of a search: the seed of training.json and the ones that follow it. */
std::vector<std::uint64_t> TuneSeeds(Json const& training, std::size_t count)
{
    std::uint64_t first = 1;
    if (training.contains("ppo") && training.at("ppo").contains("seed") && training.at("ppo").at("seed").is_number_unsigned())
    {
        first = training.at("ppo").at("seed").get<std::uint64_t>();
    }
    std::vector<std::uint64_t> seeds;
    for (std::size_t index = 0; index < count; ++index)
    {
        seeds.push_back((first + index) % (LargestSeed + 1));
    }
    return seeds;
}

/**
 * @brief Refuses a program of a run that the system ended (editor::EndedByItself): that says
 *        nothing of the settings the run tries.
 * @param what What the program did, for the message ("training", "evaluation").
 * @throws std::runtime_error naming it and its exit code.
 */
void RequireEndedByItself(int exitCode, char const* what)
{
    if (EndedByItself(exitCode)) return;
    throw std::runtime_error(std::string("its ") + what + " was ended by the system (exit code " + std::to_string(exitCode)
        + ": a signal, such as a kill for lack of memory, or a crash)");
}

/**
 * @brief Trains one run of a search up to `updates` (from scratch at the first rung, resumed
 *        afterwards), evaluates its last policy on the suite and returns what it scored.
 * @details A training that ended with an error it reported (exit code 1 to 128: a divergence, say), or whose
 * evaluation reported nothing, is the candidate's failed seed: its score stays empty. So is
 * one that ended before `updates` with exit code 0 without completing its curriculum (a time
 * limit), which is not evaluated and whose `stoppedAt` says where it stopped. One whose
 * curriculum completed before `updates` is evaluated there, `curriculumCompletedAt` noting
 * it.
 * @param base The base snapshot of the search, which the first rung copies (PrepareCopy).
 * @throws std::runtime_error when the run cannot be carried out for a reason outside its
 *         training (its copy, a file of the search, a program ended by the system): that is
 *         no result of its settings.
 */
editor::TuneSeedScore ExecuteTuneRun(fs::path const& self, fs::path const& base, SweepRun const& run, bool first,
    std::uint64_t updates, TuneRanking const& ranking)
{
    editor::TuneSeedScore score;
    score.seed = run.seed;
    if (first)
    {
        fs::create_directories(run.folder);
        fs::remove(run.Log());
        PrepareCopy(base, run);
    }
    std::string const copy = run.Project().string();
    int const trained = RunLogged(self,
        {"train", "--project", copy, first ? "--fresh" : "--resume", "--until-update", std::to_string(updates),
            "--threads", TuneTrainThreads, "--evaluate-every", NoTrainingCampaign},
        run.folder, run.Log());
    RequireEndedByItself(trained, "training");
    if (trained != 0)
    {
        return score;
    }
    schema::Project const copied = schema::LoadProject(run.Project());
    TrainingEnd const end = ReadTrainingEnd(copied);
    if (StoppedShort(end, updates))
    {
        score.stoppedAt = end.reached;
        return score;
    }
    if (end.reached < updates) score.curriculumCompletedAt = end.reached;
    fs::path const report = copied.Checkpoints() / ("evaluation_" + ranking.suite + ".json");
    fs::remove(report);
    int const evaluated = RunLogged(self, {"eval", "--project", copy, "--suite", ranking.suite, "--model", "LATEST"},
        run.folder, run.Log());
    RequireEndedByItself(evaluated, "evaluation");
    if (!fs::exists(report))
    {
        return score;
    }
    Json const document = ReadJson(report);
    Json const metrics = document.value("metrics", Json::object());
    // The metrics of every task ("mean_return", "success_rate") and those the task declares.
    Json const aggregates = document.value("aggregates", Json::object());
    if (metrics.contains(ranking.metric) && metrics.at(ranking.metric).is_number())
    {
        score.score = metrics.at(ranking.metric).get<double>();
    }
    else if (aggregates.contains(ranking.metric) && aggregates.at(ranking.metric).is_number())
    {
        score.score = aggregates.at(ranking.metric).get<double>();
    }
    if (metrics.contains("mean_return") && metrics.at("mean_return").is_number())
    {
        score.meanReturn = metrics.at("mean_return").get<double>();
    }
    return score;
}

bool IsScored(editor::TuneSeedScore const& score) noexcept
{
    return score.score.has_value();
}

/** @brief The runs of one rung, shared between the workers that execute them. */
class TuneRung final
{
public:
    TuneRung(fs::path self, fs::path base, std::vector<SweepRun const*> runs, bool first, std::uint64_t updates,
        TuneRanking ranking)
        : self_(std::move(self)), base_(std::move(base)), runs_(std::move(runs)), first_(first),
          updates_(updates), ranking_(std::move(ranking)), scores_(runs_.size())
    {
    }

    /**
     * @brief Executes every run, at most `parallel` at once, until one cannot be carried out
     *        (NotCarriedOut); returns their scores in the order of the runs.
     */
    std::vector<editor::TuneSeedScore> const& Run(std::size_t parallel)
    {
        RunOnThreads(std::min(parallel, runs_.size()), [this] { Work(); });
        return scores_;
    }

    /**
     * @brief The first run that could not be carried out (ExecuteTuneRun threw), and why;
     *        nothing when every run was. The runs not started by then were left alone.
     */
    std::optional<std::string> const& NotCarriedOut() const noexcept { return notCarriedOut_; }

private:
    /** @brief Takes the next run until none is left, or one could not be carried out. */
    void Work()
    {
        for (;;)
        {
            std::size_t index = 0;
            {
                std::lock_guard<std::mutex> guard(lock_);
                if (next_ == runs_.size() || notCarriedOut_) return;
                index = next_++;
            }
            SweepRun const& run = *runs_[index];
            editor::TuneSeedScore score;
            score.seed = run.seed;
            std::string note;
            try
            {
                score = ExecuteTuneRun(self_, base_, run, first_, updates_, ranking_);
                if (score.stoppedAt) note = StoppedEarly(*score.stoppedAt, updates_);
                if (score.curriculumCompletedAt) note = CompletedEarly(*score.curriculumCompletedAt, updates_);
            }
            catch (std::exception const& error)
            {
                note = std::string("not carried out: ") + error.what();
                std::lock_guard<std::mutex> guard(lock_);
                if (!notCarriedOut_)
                {
                    notCarriedOut_ = run.name + " could not be carried out: " + error.what() + " (see " + run.Log().string() + ")";
                }
            }
            std::lock_guard<std::mutex> guard(lock_);
            scores_[index] = score;
            std::cout << editor::TuneRunLine(++done_, runs_.size(), run.settings->name, score.seed, score.score)
                      << (note.empty() ? "" : " (" + note + ")") << std::endl;
        }
    }

    fs::path self_;
    fs::path base_;
    std::vector<SweepRun const*> runs_;
    bool first_;
    std::uint64_t updates_;
    TuneRanking ranking_;
    std::vector<editor::TuneSeedScore> scores_;
    std::mutex lock_;
    std::size_t next_ = 0;
    std::size_t done_ = 0;
    std::optional<std::string> notCarriedOut_;
};

/** @brief A search in progress: its document, the variant and the runs of each candidate. */
struct TuneSearch final
{
    editor::TuneDocument document;
    /** @brief Per candidate, in the order of the search space: its overrides and its runs, one per seed. */
    std::vector<Variant> variants;
    std::vector<std::vector<SweepRun>> runs;
    Variant weights{"base", Json::object()};
    /** @brief Positions, in `variants`, of the candidates still in the search. */
    std::vector<std::size_t> active;
};

/** @brief Position in the document of the candidate at position `candidate` of the search space. */
editor::TuneEntry& EntryOf(TuneSearch& search, std::size_t candidate)
{
    for (editor::TuneEntry& entry : search.document.candidates)
    {
        if (entry.candidate.name == search.variants[candidate].name) return entry;
    }
    throw std::logic_error("tune: candidate without entry");
}

void PrepareSearch(TuneSearch& search, std::vector<editor::TuneCandidate> const& candidates, fs::path const& folder)
{
    search.variants.reserve(candidates.size());
    for (editor::TuneCandidate const& candidate : candidates)
    {
        search.variants.push_back({candidate.name, Json::parse(editor::TuneSettingsJson(candidate))});
        search.document.candidates.push_back({candidate, {}, 0});
    }
    for (std::size_t index = 0; index < candidates.size(); ++index)
    {
        std::vector<SweepRun> runs;
        for (std::uint64_t const seed : search.document.seeds)
        {
            SweepRun run;
            run.settings = &search.variants[index];
            run.weights = &search.weights;
            run.seed = seed;
            run.name = candidates[index].name + "__seed" + std::to_string(seed);
            run.folder = folder / TuneRunsFolder / run.name;
            runs.push_back(std::move(run));
        }
        search.runs.push_back(std::move(runs));
        search.active.push_back(index);
    }
}

/** @brief Whether the candidate at `candidate` of the search space is the current settings. */
bool IsBaseline(TuneSearch const& search, std::size_t candidate)
{
    return search.variants[candidate].name == editor::TuneBaselineName;
}

/**
 * @brief Ranks the rung that just ran and chooses who continues: the best third, and the
 *        current settings, which every rung keeps for the comparison at the same budget.
 */
void CloseRung(TuneSearch& search, std::size_t rung, std::vector<editor::TuneSeedScore> const& scores)
{
    bool const last = rung + 1 == search.document.rungUpdates.size();
    std::size_t const seeds = search.document.seeds.size();
    std::vector<editor::TuneRungResult> results(search.active.size());
    for (std::size_t position = 0; position < search.active.size(); ++position)
    {
        results[position].rung = rung + 1;
        results[position].updates = search.document.rungUpdates[rung];
        results[position].seeds.assign(scores.begin() + static_cast<std::ptrdiff_t>(position * seeds),
            scores.begin() + static_cast<std::ptrdiff_t>((position + 1) * seeds));
        editor::SummarizeTuneRung(results[position]);
    }
    std::vector<std::size_t> const order = editor::RankTune(results, search.document.higherIsBetter);
    std::size_t const kept = editor::TuneKept(search.active.size());
    std::vector<std::size_t> survivors;
    for (std::size_t place = 0; place < order.size(); ++place)
    {
        std::size_t const position = order[place];
        results[position].rank = place + 1;
        results[position].kept = !last && (place < kept || IsBaseline(search, search.active[position]));
    }
    for (std::size_t position = 0; position < search.active.size(); ++position)
    {
        EntryOf(search, search.active[position]).rungs.push_back(results[position]);
        if (results[position].kept) survivors.push_back(search.active[position]);
    }
    search.active = std::move(survivors);
    search.document.rungsDone = rung + 1;
    search.document.complete = last;
    editor::RankTuneDocument(search.document);
}

std::string ActiveNames(TuneSearch const& search)
{
    std::string names;
    for (std::size_t const candidate : search.active)
    {
        names += (names.empty() ? "" : ", ") + search.variants[candidate].name;
    }
    return names;
}

/**
 * @brief Runs and ranks one rung.
 * @param base The base snapshot of the search, which the first rung copies.
 * @return Empty when at least one run was scored; else the log of a run, which says why none was.
 * @throws std::runtime_error, the rung left unranked, when a run could not be carried out
 *         (TuneRung::NotCarriedOut): a failure outside the training is no result of the
 *         candidate's settings, so it must not rank them.
 */
fs::path RunRung(TuneSearch& search, std::size_t rung, fs::path const& self, fs::path const& base,
    TuneRanking const& ranking, std::size_t parallel)
{
    std::vector<SweepRun const*> runs;
    for (std::size_t const candidate : search.active)
    {
        for (SweepRun const& run : search.runs[candidate]) runs.push_back(&run);
    }
    std::uint64_t const updates = search.document.rungUpdates[rung];
    std::cout << editor::TuneRungLine(rung + 1, search.document.rungUpdates.size(), search.active.size(), runs.size(), updates)
              << std::endl;
    TuneRung work(self, base, runs, rung == 0, updates, ranking);
    std::vector<editor::TuneSeedScore> const& scores = work.Run(parallel);
    if (work.NotCarriedOut())
    {
        throw std::runtime_error("tune: the run " + *work.NotCarriedOut() + ". That is no result of its settings, "
            + "so the search stops here, rung " + std::to_string(rung + 1) + " unranked: remove the cause (a smaller "
            + "--parallel when memory ran out) and run tune again");
    }
    CloseRung(search, rung, scores);
    if (std::none_of(scores.begin(), scores.end(), IsScored))
    {
        return runs.front()->Log();
    }
    if (!search.document.complete)
    {
        std::cout << "  continue: " << ActiveNames(search) << std::endl;
    }
    return {};
}

/** @brief The libraries and programs the PPOStudio build registered, where a project's libraries may be found. */
std::vector<fs::path> KnownPrograms()
{
    return schema::ReadProgramRegistry(PPOKIT_PROGRAM_REGISTRY);
}

int ApplyTune(schema::Project const& project)
{
    editor::TuneApplied const applied = editor::ApplyTuneWinner(project, KnownPrograms());
    std::cout << "Applied the settings of '" << applied.winner << "' to " << project.Training().string()
              << " (the former file is kept as " << applied.backup.filename().string() << "):\n";
    for (std::string const& line : editor::DescribeTuneChanges(applied.changes))
    {
        std::cout << "  " << line << '\n';
    }
    return 0;
}

void PrintTuneResult(editor::TuneDocument const& document, fs::path const& project)
{
    std::cout << editor::FormatTuneLeaderboard(document) << editor::DescribeTuneOutcome(document) << '\n';
    if (!editor::TuneWinnerDiffers(document))
    {
        return;
    }
    for (std::string const& line : editor::DescribeTuneChanges(editor::TuneWinner(document)->candidate.changes))
    {
        std::cout << "  " << line << '\n';
    }
    std::cout << "Nothing was changed. To write these settings into training.json: ppokit-run tune --project "
              << QuotedPath(project) << " --apply\n";
}

/**
 * @brief Rewrites the summary of a search after a rung: the Studio follows it, `tune --apply`
 *        reads it.
 * @details The search itself is in memory: a summary that cannot be written now is reported
 * and the search goes on, since the next rung writes it whole again.
 * @return Whether the summary was written.
 */
bool UpdateTuneSummary(fs::path const& summary, editor::TuneDocument const& document)
{
    try
    {
        WriteText(summary, editor::TuneSummaryText(document), "tune summary");
        return true;
    }
    catch (std::exception const& failure)
    {
        std::cerr << "The summary of the search could not be written (" << failure.what()
                  << "); the search goes on and writes it again after the next rung." << std::endl;
        return false;
    }
}

/** @brief What a search is about, read from a project: its ranking, its candidates and its seeds. */
struct TuneSubject final
{
    TuneRanking ranking;
    std::vector<editor::TuneCandidate> candidates;
    std::vector<std::uint64_t> seeds;
};

/**
 * @brief Reads what a search of `project` is about (the suite and metric that rank, the
 *        candidates around its training.json, the seeds).
 * @throws std::runtime_error for a project without suite, an unknown suite or metric, or a
 *         training.json that is not valid.
 */
TuneSubject ReadTuneSubject(schema::Project const& project, TuneOptions const& options)
{
    schema::TrainingPlan const plan = schema::LoadTrainingPlan(project.Training());
    if (plan.Replays() || plan.Imitates())
    {
        throw std::runtime_error(std::string("tune tries settings of PPO and MAPPO, and this project trains with ")
            + (plan.Dqn() ? "DQN" : plan.Sac() ? "SAC" : "imitation") + ": compare its settings with ppokit-run sweep");
    }
    schema::TaskSchema const task = schema::LoadTaskSchema(project.Task());
    std::vector<eval::EvaluationSuite> const suites = ProjectSuites(project, task);
    TuneSubject subject;
    subject.ranking = ChooseRanking(RankingSuite(suites, options.suite), options.rankBy, eval::MetricNames(task.metrics));
    std::ifstream trainingFile(project.Training(), std::ios::binary);
    std::string const trainingText((std::istreambuf_iterator<char>(trainingFile)), std::istreambuf_iterator<char>());
    subject.candidates = editor::DefaultTuneCandidates(trainingText, project.Training().filename().string());
    subject.seeds = TuneSeeds(ReadJson(project.Training()), options.seeds);
    return subject;
}

/**
 * @brief Removes what a former search left in its folder (runs, snapshot, summary); the lock
 *        file and `staged`, the snapshot of the new search, stay.
 */
void ClearSearchFolder(fs::path const& folder, fs::path const& staged)
{
    std::vector<fs::path> former;
    for (fs::directory_entry const& entry : fs::directory_iterator(folder))
    {
        fs::path const name = entry.path().filename();
        if (name != runtime::WriterLockFileName && name != staged.filename()) former.push_back(entry.path());
    }
    for (fs::path const& path : former) fs::remove_all(path);
}

int Tune(int argc, char** argv)
{
    TuneOptions const options = ReadTuneOptions(argc, argv);
    fs::path const folder = fs::absolute(options.project).lexically_normal();
    schema::Project const project = schema::LoadProject(folder);
    if (!project.learnerSettings.empty() || !fs::exists(project.Training()))
    {
        throw std::runtime_error("tune searches around the training.json of a project trained by ppokit-run: "
            + project.Training().string() + (project.learnerSettings.empty() ? " does not exist" : " is not what this project trains with"));
    }
    if (options.apply)
    {
        return ApplyTune(project);
    }
    // Refused before anything is touched: a search that cannot start leaves the former one.
    RequireBuilt(project);
    (void)ReadTuneSubject(project, options);
    fs::path const tuneFolder = editor::TuneFolder(project.Checkpoints());
    fs::create_directories(tuneFolder);
    runtime::WriterLock const held = HoldFolder(tuneFolder);
    // The project is copied once, beside the former search, which a refused copy leaves whole.
    // Only then does the search start over: the runs, the snapshot and the summary of the
    // former one go, and the copy takes the place of the snapshot. The search reads and
    // trains that snapshot only.
    fs::path const baseFolder = tuneFolder / editor::TuneBaseFolderName;
    StagedSnapshot snapshot(folder, baseFolder);
    ClearSearchFolder(tuneFolder, PartialSnapshotOf(baseFolder));
    snapshot.Place();
    schema::Project const base = schema::LoadProject(baseFolder);
    TuneSubject const subject = ReadTuneSubject(base, options);
    TuneRanking const& ranking = subject.ranking;
    std::vector<editor::TuneCandidate> const& candidates = subject.candidates;

    TuneSearch search;
    search.document.present = true;
    search.document.suite = ranking.suite;
    search.document.rankBy = ranking.metric;
    search.document.higherIsBetter = ranking.higherIsBetter;
    search.document.resolution = editor::TuneMetricResolution(ranking.metric, ranking.episodes);
    search.document.budgetUpdates = options.budget;
    search.document.seeds = subject.seeds;
    search.document.rungUpdates = editor::TuneRungUpdates(options.budget);
    PrepareSearch(search, candidates, tuneFolder);
    search.document.inputs = editor::TuneInputsOf(base, search.document, KnownPrograms());

    std::string rungs;
    for (std::uint64_t const updates : search.document.rungUpdates) rungs += (rungs.empty() ? "" : ", ") + std::to_string(updates);
    std::cout << "Tune: " << candidates.size() << " candidates x " << options.seeds << (options.seeds == 1 ? " seed" : " seeds")
              << " around " << project.Training().filename().string() << ", successive halving over "
              << search.document.rungUpdates.size() << " rungs (to updates " << rungs << "; the best third continues, resumed), ranked by "
              << ranking.metric << " (" << (ranking.higherIsBetter ? "higher" : "lower") << " is better) on suite '"
              << ranking.suite << "', " << options.parallel << " at once, into " << tuneFolder.string() << ".\n";
    fs::path const self = SelfPath(argv[0]);
    fs::path const summary = editor::TuneSummaryPath(project.Checkpoints());
    WriteText(summary, editor::TuneSummaryText(search.document), "tune summary");
    bool written = true;
    for (std::size_t rung = 0; rung < search.document.rungUpdates.size(); ++rung)
    {
        fs::path const unscored = RunRung(search, rung, self, baseFolder, ranking, options.parallel);
        written = UpdateTuneSummary(summary, search.document);
        if (!unscored.empty())
        {
            throw std::runtime_error("tune: no run of rung " + std::to_string(rung + 1)
                + " could be trained and evaluated: see why in " + unscored.string());
        }
    }
    if (!written)
    {
        throw std::runtime_error("tune: the search ended, but its summary could not be written to " + summary.string()
            + " (see above): tune --apply and the Studio read it");
    }
    PrintTuneResult(search.document, folder);
    return editor::TuneWinner(search.document) != nullptr ? 0 : 1;
}

// ---------------------------------------------------------------------------------------------
// ppokit-run export

/** @brief The roles `export --model` accepts: the BEST of the project, or the policy of its last save. */
constexpr char const* BestRole = "BEST";
constexpr char const* LatestRole = "LATEST";

/** @brief The names of the suites of eval/, in file-name order (the order ppokit-run reads them in). */
std::vector<std::string> SuiteNames(schema::Project const& project)
{
    std::vector<fs::path> files;
    if (fs::is_directory(project.Evaluations()))
    {
        for (fs::directory_entry const& entry : fs::directory_iterator(project.Evaluations()))
        {
            if (entry.path().extension() == ".json") files.push_back(entry.path());
        }
    }
    std::sort(files.begin(), files.end());
    std::vector<std::string> names;
    for (fs::path const& file : files)
    {
        Json const suite = ReadJson(file);
        if (suite.is_object() && suite.contains("suite") && suite.at("suite").is_string())
        {
            names.push_back(suite.at("suite").get<std::string>());
        }
    }
    return names;
}

struct SelectedPolicy final
{
    fs::path file;
    std::string digest; // empty for an explicit snapshot or legacy LATEST with no manifest
};

/** @brief Both exports use the first suite with a BEST in file-name order, then LATEST. */
SelectedPolicy ExportedPolicy(schema::Project const& project, std::string const& model, fs::path const& policy)
{
    if (!policy.empty()) return {project.root / policy, {}};
    if (model != LatestRole)
    {
        for (auto const& suite : SuiteNames(project))
        {
            if (auto const best = eval::ReadBest(project.Checkpoints(), suite))
                return {best->policy, best->sha256};
        }
        if (model == BestRole)
            throw std::runtime_error("no BEST policy yet in " + (project.Checkpoints() / "best").string()
                + ": evaluate a training first, or export --model LATEST");
    }
    return {project.TrainingPolicy(), {}};
}

/** @brief Refuse an unpublished LATEST and retain its digest for the snapshot actually exported. */
void RequirePublishedPolicy(schema::Project const& project, SelectedPolicy& policy)
{
    fs::path const latest = project.TrainingPolicy();
    if (!fs::is_regular_file(latest) || !fs::equivalent(policy.file, latest)) return;
    runtime::ReadPublished(project, TrainingOutputs(project), [&project, &latest, &policy] {
        auto const generation = runtime::ReadPublicationManifest(project);
        if (!generation) return;
        if (artifacts::Sha256OfFile(latest) != generation->policyDigest)
            throw std::runtime_error("generation digest mismatch for " + latest.string());
        policy.digest = generation->policyDigest;
    });
}

char UpperLetter(char letter) noexcept
{
    return letter >= 'a' && letter <= 'z' ? static_cast<char>(letter - 'a' + 'A') : letter;
}

std::string UpperCase(std::string text)
{
    std::transform(text.begin(), text.end(), text.begin(), UpperLetter);
    return text;
}

/** @brief The start of the mark every generated companion of a header carries: such a file may be written again. */
constexpr char ExportMark[] = "Generated by PPOStudio (ppokit-run export)";

/** @brief A companion of the exported header must not replace a file that the user wrote under its name. */
void RequireOwnExport(fs::path const& path)
{
    std::ifstream in(path, std::ios::binary);
    std::string const text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (fs::exists(path) && text.find(ExportMark) == std::string::npos)
    {
        throw std::runtime_error("export also writes " + path.string() + ", but a file that it did not write is there: "
            "move it, or choose another --output");
    }
}

int ExchangePolicy(int argc, char** argv)
{
    std::string const command = argv[1];
    bool const importing = command == "import-onnx";
    bool const c99 = command == "export";
    fs::path folder;
    fs::path output;
    fs::path input;
    fs::path policy;
    std::string model;
    std::string prefix;
    std::set<std::string> seen;
    for (int index = 2; index < argc; ++index)
    {
        std::string const argument = argv[index];
        if (!c99 && !seen.insert(argument).second) throw ToolUsageError("repeated argument " + argument);
        auto const value = [&] { return Value(argc, argv, index, argument); };
        if (argument == "--project") folder = fs::u8path(value());
        else if (argument == "--output") output = fs::u8path(value());
        else if (importing && argument == "--input") input = fs::u8path(value());
        else if (!importing && argument == "--policy") policy = fs::u8path(value());
        else if (!importing && argument == "--model") model = value();
        else if (c99 && argument == "--name") prefix = value();
        else throw ToolUsageError("unknown argument '" + argument + "'");
    }
    if (folder.empty() || output.empty() || (importing && input.empty()))
    {
        if (importing) throw ToolUsageError("import-onnx requires --project DIR --input FILE.onnx --output FILE.ppokit");
        if (!c99) throw ToolUsageError("export-onnx requires --project DIR --output FILE.onnx");
        throw ToolUsageError("export requires --project DIR and --output FILE.h");
    }
    if (!c99)
    {
        std::string const suffix = importing ? ".ppokit" : ".onnx";
        if (!output.has_extension()) output += suffix;
        if (UpperCase(output.extension().u8string()) != UpperCase(suffix))
            throw ToolUsageError("choose a new " + suffix + " file for --output");
        if ((seen.count("--model") && model.empty()) || (seen.count("--policy") && policy.empty()))
            throw ToolUsageError("choose --model LATEST, --model BEST or --policy FILE");
    }
    if (!model.empty() && !policy.empty()) throw ToolUsageError(command + " takes --model or --policy, not both");
    if (!model.empty() && model != BestRole && model != LatestRole)
        throw ToolUsageError(command + " --model is BEST or LATEST");
    schema::Project const project = schema::LoadProject(folder);
    // Component libraries of network.json (the Visualiseurs) may be registered by the build.
    component::SetKnownModules(KnownPrograms());
    schema::TaskSchema const task = schema::LoadTaskSchema(project.Task());
    schema::BlockGraphSchema const graphs = [&project, &task] {
        try
        {
            return schema::LoadBlockGraph(project.Network(), task);
        }
        catch (std::exception const&)
        {
            // A library the network names is missing because the project is not built: said as by the other commands.
            RequireBuilt(project);
            throw;
        }
    }();
    PolicyExportSetup setup;
    setup.task = &task;
    setup.graphs = &graphs;
    if (fs::exists(project.Training()))
    {
        schema::TrainingPlan const plan = schema::LoadTrainingPlan(project.Training());
        setup.settings = plan.Settings();
        setup.sequenceLength = plan.SequenceLength();
    }
    if (!c99) editor::RequireOnnxDestination(project, output);
    if (importing)
    {
        auto const report = onnx::Import(setup, input, output);
        std::cout << report << "\nSaved " << output.u8string() << ".\n";
        return 0;
    }
    auto selected = ExportedPolicy(project, model, policy);
    setup.policyFile = selected.file;
    if (!fs::is_regular_file(setup.policyFile))
    {
        throw std::runtime_error("no policy at " + setup.policyFile.string() + ": train the project first");
    }
    RequirePublishedPolicy(project, selected);
    if (!c99)
    {
        auto const report = onnx::Export(setup, output, selected.digest);
        std::cout << report << "\nSaved " << output.u8string() << " (" << task.observation.size
                  << " observations, " << task.actionSize << (task.actionSize == 1 ? " action" : " actions") << ").\n";
        return 0;
    }
    setup.prefix = prefix.empty() ? std::string(DefaultPolicyExportPrefix) : prefix;
    fs::path const stem = output.parent_path() / output.stem();
    fs::path test = stem;
    test += "_test.c";
    fs::path report = stem;
    report += "_report.md";
    RequireOwnExport(test);
    RequireOwnExport(report);
    PolicyExportFiles const files = ExportPolicy(setup, output.filename().string());
    WriteText(output, files.header, "exported policy");
    WriteText(test, files.test, "test of the exported policy");
    WriteText(report, files.report, "report of the exported policy");
    std::string const guard = UpperCase(setup.prefix);
    std::cout << "Exported " << setup.policyFile.string() << " (task '" << task.name << "', " << task.observation.size
              << " observations, " << task.actionSize << " actions) to " << output.string() << ".\n"
              << "Use it: #define " << guard << "_IMPLEMENTATION in one source file, include the header, then "
              << setup.prefix << "_reset(&state) and " << setup.prefix << "_act(&state, observation, action).\n"
              << "Memory: " << files.cost.constantBytes << " bytes of constants, " << files.cost.stateBytes
              << " per agent, " << files.cost.stackBytes << " of arrays on the stack. Details: " << report.string() << ".\n"
              << "Check it on the machine that will run it: " << test.string() << ".\n";
    if (files.testDecisions == 0)
    {
        std::cout << "Warning: this test replays no decision of the agent, only refusals; the report says why.\n";
    }
    return 0;
}

/** @brief Strict, non-repeating key/value options for read-only decision analysis. */
std::map<std::string, std::string> XrayOptions(int argc, char** argv, std::initializer_list<char const*> required,
    char const* optional = nullptr)
{
    std::string const command = argv[1];
    std::map<std::string, std::string> values;
    for (int i = 2; i < argc; ++i)
    {
        std::string const name = argv[i];
        if (!values.emplace(name, Value(argc, argv, i, name)).second)
            throw ToolUsageError("duplicate " + command + " argument: " + name);
    }
    for (auto const* name : required)
    {
        if (!values.count(name) || values.at(name).empty())
            throw ToolUsageError(command + " requires " + name);
    }
    if (values.size() != required.size() + (optional ? values.count(optional) : 0))
        throw ToolUsageError("unknown " + command + " argument");
    return values;
}

int XrayAuditCommand(int argc, char** argv)
{
    // A flag has no value: take it out before the pairs are read.
    std::vector<char*> arguments(argv, argv + argc);
    arguments.erase(std::remove(arguments.begin() + 2, arguments.end(), std::string("--require-critic-values")),
        arguments.end());
    auto const flags = static_cast<std::size_t>(argc) - arguments.size();
    if (flags > 1) throw ToolUsageError("duplicate xray-audit argument: --require-critic-values");
    bool const requireCriticValues = flags == 1;
    auto const values = XrayOptions(static_cast<int>(arguments.size()), arguments.data(),
        {"--project", "--policy", "--xray-file"}, "--expected-episodes");
    std::size_t expected = 0;
    if (values.count("--expected-episodes"))
    {
        auto const& text = values.at("--expected-episodes");
        auto const end = text.data() + text.size();
        auto const parsed = std::from_chars(text.data(), end, expected);
        if (parsed.ec != std::errc{} || parsed.ptr != end || expected == 0)
            throw ToolUsageError("xray-audit requires a positive --expected-episodes count");
    }
    auto const project = schema::LoadProject(values.at("--project"));
    auto const result = AuditProjectDecisions(project, values.at("--policy"), values.at("--xray-file"));
    if (expected && expected != result.episodes)
        throw std::runtime_error("X-ray episode count mismatch: expected " + std::to_string(expected)
            + ", recorded " + std::to_string(result.episodes));
    if (requireCriticValues && !result.criticValuesChecked)
        throw std::runtime_error(result.agentDecisions.empty()
            ? "xray-audit: --require-critic-values needs a team recording"
            : "xray-audit: critic values not checked: the recording has none, or no training checkpoint matches the policy");
    Json output{{"policy_sha256", result.policySha256}, {"xray_sha256", result.xraySha256},
        {"task_contract", result.taskContract}, {"update", result.update}, {"records", result.records},
        {"episodes", result.episodes}, {"decisions", result.decisions}};
    if (result.agentDecisions.empty())
        output["action_counts"] = result.actionCounts;
    else
    {
        output["agent_decisions"] = result.agentDecisions;
        output["critic_values_checked"] = result.criticValuesChecked;
    }
    std::cout << output.dump() << '\n';
    return 0;
}

/** @brief Read one X-ray decision and compare it with a bounded change of one input. */
int XrayShift(int argc, char** argv)
{
    auto const values = XrayOptions(argc, argv,
        {"--project", "--policy", "--xray-file", "--record", "--coordinate", "--delta", "--lower", "--upper"});

    auto const number = [&](char const* name, auto& result) {
        auto const& text = values.at(name);
        auto const end = text.data() + text.size();
        auto const parsed = std::from_chars(text.data(), end, result);
        if (parsed.ec != std::errc{} || parsed.ptr != end || !std::isfinite(result))
            throw ToolUsageError(std::string("invalid xray-shift value for ") + name);
    };
    std::size_t record, coordinate;
    float delta, lower, upper;
    number("--record", record);
    number("--coordinate", coordinate);
    number("--delta", delta);
    number("--lower", lower);
    number("--upper", upper);

    auto const project = schema::LoadProject(values.at("--project"));
    view::XrayReader reader(project.root / values.at("--xray-file"));
    RequireShiftHeader(reader.Header());
    view::XrayRecord decision;
    reader.Read(record, decision);
    auto const result = MeasureProjectShift(project, values.at("--policy"), reader.Header(), decision,
        coordinate, delta, lower, upper);
    Json const output{
        {"policy_sha256", result.policySha256}, {"record", record}, {"episode", result.episode}, {"step", result.step},
        {"coordinate", coordinate}, {"delta", delta}, {"lower", lower}, {"upper", upper},
        {"original", {{"input", result.before}, {"action", result.originalAction},
                         {"probabilities", result.originalProbabilities}}},
        {"shifted", {{"input", result.after}, {"action", result.shiftedAction},
                        {"probabilities", result.shiftedProbabilities}}}};
    std::cout << output.dump() << '\n';
    return 0;
}

/** @brief Run the same supervised check as Studio. Only its child loads the game. */
int Check(int argc, char** argv)
{
    bool const worker = argc == 5 && std::string_view(argv[4]) == "--worker";
    if ((!worker && argc != 4) || std::string_view(argv[2]) != "--project" || !*argv[3])
        throw ToolUsageError("check takes --project DIR");
    fs::path const project = fs::u8path(argv[3]);
    if (worker)
    {
        fs::path const folder = fs::current_path();
        if (!fs::equivalent(folder.parent_path(), fs::temp_directory_path())
            || !StartsWith(folder.filename().string(), "ppokit.check.") || !fs::is_empty(folder))
            throw ToolUsageError("check takes --project DIR");
        editor::EnvironmentReport report;
        try
        {
            RequireBuilt(schema::LoadProject(project));
            report = CheckEnvironment(CopyProject(project, folder / "game"), folder / editor::EnvironmentCheck::PlayingMarker);
        }
        catch (std::exception const& error)
        {
            report.findings.push_back({true, "Game", "Check the environment. " + std::string(error.what())});
        }
        WriteText(folder / "result.json", editor::EnvironmentReportText(report), "environment check");
        return 0;
    }
    StopSignals const signals;
    editor::EnvironmentCheck check;
    check.Start(SelfPath(argv[0]), project);
    while (check.Running())
    {
        if (StopSignals::Requested())
        {
            check.Stop();
            std::cout << "Check stopped.\n";
            return 130;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        check.Poll();
    }
    auto const& report = *check.Report();
    bool problem = false;
    for (auto const& issue : report.findings)
    {
        std::cout << (issue.problem ? "Problem: " : "Check: ") << issue.signal << "  " << issue.advice << '\n';
        problem |= issue.problem;
    }
    if (report.insufficient) std::cout << "Not enough play to tell\n";
    else if (report.findings.empty()) std::cout << "No problem found\n";
    return problem ? 1 : 0;
}

/** @brief `ppokit-run demonstrations --project DIR` (demonstration_tools.hpp). */
int Demonstrations(int argc, char** argv)
{
    fs::path project;
    for (int index = 2; index < argc; ++index)
    {
        std::string const argument = argv[index];
        if (argument == "--project") project = Value(argc, argv, index, argument);
        else throw ToolUsageError("unknown argument '" + argument + "'");
    }
    if (project.empty()) throw ToolUsageError("demonstrations takes --project DIR");
    return CheckDemonstrations(schema::LoadProject(project));
}

} // namespace

schema::Project CopyProject(fs::path const& project, fs::path const& target)
{
    schema::Project const source = schema::LoadProject(project);
    std::vector<NamedFile> const named = FilesNamedBy(source);
    std::vector<fs::path> const excluded = LeftOut(source, target, named);
    RequireNamedFiles(source.root, named, excluded);
    fs::create_directories(target);
    std::vector<fs::path> copying{Canonical(source.root)};
    CopyResolved(copying.front(), target, excluded, copying);
    schema::Project copy = schema::LoadProject(source.manifestName.empty() ? target : target / source.manifestName);
    RequireWritesInside(copy);
    // A copy leaves the .venv of the project out: its game still runs with that Python.
    if (environment::IsPythonGame(source.environmentLibrary))
    {
        std::filesystem::path const python = environment::FindPython(source.root);
        if (!python.empty()) environment::UsePython(python);
    }
    return copy;
}

void RequireBuilt(schema::Project const& project)
{
    std::string const& library = project.environmentLibrary;
    if (library.empty() || !schema::FindLibrary(project, library, KnownPrograms()).empty()) return;
    std::error_code error;
    ProjectBuild const build = HowToBuild(fs::absolute(project.root, error), InstalledPrefix());
    if (build.lines.empty() && build.hint.empty()) return;
    std::string how = build.hint;
    if (how.empty())
    {
        how = "Build it:\n" + build.Text("  ");
        how.pop_back();
    }
    throw std::runtime_error("the project '" + project.name + "' is not built yet: its library " + library
        + " is not beside project.json.\n" + how);
}

ToolUsageError::ToolUsageError(std::string const& message) : std::runtime_error(message) {}

bool IsTool(int argc, char** argv)
{
    if (argc < 2) return false;
    std::string const command = argv[1];
    return command == "check" || command == "compare" || command == "rewards" || command == "report" || command == "sweep" || command == "export"
        || command == "export-onnx" || command == "import-onnx"
        || command == "tune" || command == "xray-shift" || command == "xray-audit" || command == "demonstrations";
}

int RunTool(int argc, char** argv)
{
    std::string const command = argv[1];
    if (command == "check") return Check(argc, argv);
    if (command == "rewards") return Rewards(argc, argv);
    if (command == "compare") return Compare(argc, argv);
    if (command == "report") return Report(argc, argv);
    if (command == "export" || command == "export-onnx" || command == "import-onnx") return ExchangePolicy(argc, argv);
    if (command == "xray-audit") return XrayAuditCommand(argc, argv);
    if (command == "xray-shift") return XrayShift(argc, argv);
    if (command == "tune") return Tune(argc, argv);
    if (command == "demonstrations") return Demonstrations(argc, argv);
    return Sweep(argc, argv);
}

void PrintToolUsage(std::ostream& stream)
{
    stream << "ppokit-run check --project DIR\n"
              "ppokit-run rewards --project DIR | --journal FILE [--last N]\n"
              "ppokit-run rewards --project DIR --probe\n"
              "ppokit-run xray-audit --project DIR --policy FILE --xray-file FILE [--expected-episodes N]\n"
              "                       [--require-critic-values]\n"
              "ppokit-run xray-shift --project DIR --policy FILE --xray-file FILE --record I --coordinate J\n"
              "                      --delta D --lower L --upper U\n"
              "ppokit-run compare --project A --project B [--suite NAME] [--html]\n"
              "ppokit-run report (--project DIR [--journal FILE] | --journal FILE) [--output FILE.html]\n"
              "ppokit-run sweep --project DIR --spec FILE [--parallel N] [--resume]\n"
              "ppokit-run export --project DIR --output FILE.h [--model BEST|LATEST | --policy FILE] [--name PREFIX]\n"
              "ppokit-run export-onnx --project DIR --output FILE.onnx [--model BEST|LATEST | --policy FILE]\n"
              "ppokit-run import-onnx --project DIR --input FILE.onnx --output FILE.ppokit\n"
              "ppokit-run tune --project DIR [--budget-updates N] [--parallel P] [--seeds S] [--suite NAME] [--rank-by METRIC]\n"
              "ppokit-run tune --project DIR --apply\n"
              "ppokit-run demonstrations --project DIR\n";
}

} // namespace ppokit::tools
