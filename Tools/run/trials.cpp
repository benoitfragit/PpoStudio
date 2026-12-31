// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "trials.hpp"

#include "project_copy.hpp"
#include "ppokit/editor/curriculum_document.hpp"
#include "ppokit/editor/process.hpp"
#include "ppokit/editor/program_failure.hpp"
#include "ppokit/editor/settings_layout.hpp"
#include "ppokit/runtime/curriculum.hpp"
#include "ppokit/runtime/publication.hpp"
#include "ppokit/runtime/run_log.hpp"
#include "ppokit/schema/train_schema.hpp"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace ppokit::tools {

namespace fs = std::filesystem;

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

char const* SettingsSection(Json const& training)
{
    schema::TrainingPlan named;
    if (training.is_object() && training.contains("algorithm") && training.at("algorithm").is_string())
        named.algorithm = training.at("algorithm").get<std::string>();
    return named.Section();
}

Json WithSettings(Json training, Variant const& settings)
{
    Json& section = training[SettingsSection(training)];
    for (auto const& item : settings.values.items()) section[item.key()] = item.value();
    return training;
}

Json WithWeights(Json task, Variant const& weights)
{
    for (auto const& item : weights.values.items())
    {
        if (!task.contains("rewards") || !task.at("rewards").contains(item.key()) || !item.value().is_number())
        {
            throw std::runtime_error("sweep: weights '" + weights.name + "': '" + item.key()
                + "' is not a reward channel of task.json, or its weight is not a number");
        }
        task["rewards"][item.key()]["weight"] = item.value();
    }
    return task;
}

bool EvaluatesDuringTraining(TrialRules const& rules, schema::Project const& project)
{
    if (rules.RanksSpeed()) return true;
    if (!project.RunsCommonCurriculum()) return false;
    runtime::OrchestrationPlan const plan = runtime::LoadOrchestrationPlan(project.root / project.externalCurriculum);
    // Nothing comes after the last stage (a plan has one at least): passing it would only end the run before its budget.
    return std::any_of(plan.stages.begin(), std::prev(plan.stages.end()), [](runtime::OrchestrationStage const& stage) {
        return stage.autoAdvance && stage.promotion.source == runtime::PromotionSource::Evaluation;
    });
}

Json RunRequest(TrialRules const& spec, SweepRun const& run, bool evaluates)
{
    Json request{{"updates", spec.updates}, {"suite", spec.suite}, {spec.section, run.settings->values},
        {"rewards", run.weights->values}};
    // Without its evaluations during training, a finished run cannot tell when it passed, or trained other stages.
    if (evaluates) request[EvaluatesKey] = true;
    return request;
}

bool StoppedBeforeTheBudget(Json const& result, std::uint64_t budget)
{
    return result.value("train_exit", -1) == 0 && result.value("updates", std::uint64_t{0}) < budget
        && !result.value("curriculum_completed", false);
}

namespace {

/** @brief `--evaluate-every` of the trainings that play no campaign before their end (EvaluatesDuringTraining). */
constexpr char const* NoTrainingCampaign = "1000000000";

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

/**
 * @brief Makes the throw-away copy of the project a run of a sweep or a search trains:
 *        `run.Copy()`, a copy of the base snapshot (CopyProject), with the run's overrides
 *        applied to its training.json and task.json.
 * @param base The project in the base snapshot of the sweep or the search (StagedSnapshot, ProjectIn).
 * @throws std::runtime_error when the project cannot be copied that way; the original is
 *         never written.
 */
void PrepareCopy(fs::path const& base, SweepRun const& run)
{
    fs::path const target = run.Copy();
    fs::remove_all(target);
    schema::Project const copy = CopyProject(base, target).loaded;
    Json training = WithSettings(ReadJson(copy.Training()), *run.settings);
    training[SettingsSection(training)]["seed"] = run.seed;
    WriteJson(copy.Training(), training, "training settings of a run");
    if (!run.weights->values.empty()) WriteJson(copy.Task(), WithWeights(ReadJson(copy.Task()), *run.weights), "task of a run");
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

std::size_t TrainingThreads(TrialProgram const& program, TrialRules const& rules)
{
    return program.threads ? std::min(*program.threads, rules.threads) : rules.threads;
}

std::vector<std::string> EvaluationArguments(TrialProgram const& program, std::string const& copy, std::string const& suite)
{
    std::vector<std::string> arguments{"eval", "--project", copy, "--suite", suite, "--model", "LATEST"};
    if (program.threads) arguments.insert(arguments.end(), {"--threads", std::to_string(*program.threads)});
    return arguments;
}

/** @brief Runs `program arguments` in `folder`, appending its output to `log`; its exit code. */
int RunLogged(TrialProgram const& program, std::vector<std::string> const& arguments, fs::path const& folder,
    fs::path const& log)
{
    editor::Process process;
    process.Start(program.self, arguments, folder);
    std::ofstream out(log, std::ios::binary | std::ios::app);
    out << "$ " << process.CommandLine() << '\n';
    while (process.Running())
    {
        for (std::string const& line : process.TakeLines()) out << line << '\n';
        if (program.stopping != nullptr && program.stopping->load())
        {
            process.Kill();
            throw std::runtime_error("the trial was stopped");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    for (std::string const& line : process.TakeLines()) out << line << '\n';
    return process.ExitCode().value_or(-1);
}

/**
 * @brief Refuses a program of a run that the system ended (editor::EndedByItself): that says
 *        nothing of the settings the run tries.
 * @param what What the program did, for the message ("training", "evaluation").
 * @throws std::runtime_error naming it and its exit code.
 */
void RequireEndedByItself(int exitCode, char const* what)
{
    if (editor::EndedByItself(exitCode)) return;
    throw std::runtime_error(std::string("its ") + what + " was ended by the system (exit code " + std::to_string(exitCode)
        + ": a signal, such as a kill for lack of memory, or a crash)");
}

/**
 * @brief Trains one run on its copy for the common budget, then evaluates its last policy on
 *        the suite (seeds disjoint from training: the suite's own), and records the figures.
 * @details For a training that ended with exit code 0, "updates" is the update it reached
 * (ReadTrainingEnd). One that ended before the budget because its curriculum completed is
 * evaluated there and marked "curriculum_completed"; one that ended before it otherwise (a
 * time limit) is not evaluated, and Summarize counts it as failed.
 * @param base The project in the base snapshot of the sweep (StagedSnapshot, ProjectIn).
 * @throws std::runtime_error when the run could not be carried out (its copy, a program ended by
 *         the system): it leaves no result, so --resume plays it again.
 */
void Execute(TrialProgram const& program, fs::path const& base, TrialRules const& spec, SweepRun const& run)
{
    fs::create_directories(run.folder);
    fs::remove(run.Log());
    PrepareCopy(base, run);
    auto const started = std::chrono::steady_clock::now();
    std::string const copy = ProjectIn(run.Copy(), base).string();
    schema::Project const copied = schema::LoadProject(copy);
    bool const evaluates = EvaluatesDuringTraining(spec, copied);
    std::vector<std::string> arguments{"train", "--project", copy, "--fresh", "--updates", std::to_string(spec.updates),
        "--threads", std::to_string(TrainingThreads(program, spec))};
    if (!evaluates) arguments.insert(arguments.end(), {"--evaluate-every", NoTrainingCampaign});
    AddRewardWeights(run, arguments);
    int const trained = RunLogged(program, arguments, run.folder, run.Log());
    RequireEndedByItself(trained, "training");
    double const seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    Json result{{"run", run.name}, {"settings", run.settings->name}, {"weights", run.weights->name},
        {"seed", run.seed}, {"request", RunRequest(spec, run, evaluates)}, {"train_exit", trained}, {"train_seconds", seconds}};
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
    int evaluated = -1;
    if (complete)
    {
        evaluated = RunLogged(program, EvaluationArguments(program, copy, spec.suite), run.folder, run.Log());
        RequireEndedByItself(evaluated, "evaluation");
    }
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

/**
 * @brief Trains one run of a search up to the updates of the rules (from scratch at the first rung, resumed
 *        afterwards), evaluates its last policy on the suite and returns what it scored.
 * @details A training that ended with an error it reported (exit code 1 to 128: a divergence, say), or whose
 * evaluation reported nothing, is the candidate's failed seed: its score stays empty. So is
 * one that ended before them with exit code 0 without completing its curriculum (a time
 * limit), which is not evaluated and whose `stoppedAt` says where it stopped. One whose
 * curriculum completed before them is evaluated there, `curriculumCompletedAt` noting
 * it.
 * @param base The project in the base snapshot of the search, which the first rung copies (PrepareCopy).
 * @throws std::runtime_error when the run cannot be carried out for a reason outside its
 *         training (its copy, a file of the search, a program ended by the system): that is
 *         no result of its settings.
 */
editor::TuneSeedScore ExecuteTuneRun(TrialProgram const& program, fs::path const& base, SweepRun const& run, bool first,
    TrialRules const& rules)
{
    editor::TuneSeedScore score;
    score.seed = run.seed;
    if (first)
    {
        fs::create_directories(run.folder);
        fs::remove(run.Log());
        PrepareCopy(base, run);
    }
    std::string const copy = ProjectIn(run.Copy(), base).string();
    schema::Project const copied = schema::LoadProject(copy);
    std::vector<std::string> arguments{"train", "--project", copy, first ? "--fresh" : "--resume", "--until-update",
        std::to_string(rules.updates), "--threads", std::to_string(TrainingThreads(program, rules))};
    if (!EvaluatesDuringTraining(rules, copied)) arguments.insert(arguments.end(), {"--evaluate-every", NoTrainingCampaign});
    int const trained = RunLogged(program, arguments, run.folder, run.Log());
    RequireEndedByItself(trained, "training");
    if (trained != 0)
    {
        return score;
    }
    TrainingEnd const end = ReadTrainingEnd(copied);
    if (StoppedShort(end, rules.updates))
    {
        score.stoppedAt = end.reached;
        return score;
    }
    if (end.reached < rules.updates) score.curriculumCompletedAt = end.reached;
    fs::path const report = copied.Checkpoints() / ("evaluation_" + rules.suite + ".json");
    fs::remove(report);
    int const evaluated = RunLogged(program, EvaluationArguments(program, copy, rules.suite), run.folder, run.Log());
    RequireEndedByItself(evaluated, "evaluation");
    if (!fs::exists(report))
    {
        return score;
    }
    Json const document = ReadJson(report);
    Json const metrics = document.value("metrics", Json::object());
    // The metrics of every task ("mean_return", "success_rate") and those the task declares.
    Json const aggregates = document.value("aggregates", Json::object());
    if (metrics.contains(rules.rankBy) && metrics.at(rules.rankBy).is_number())
    {
        score.score = metrics.at(rules.rankBy).get<double>();
    }
    else if (aggregates.contains(rules.rankBy) && aggregates.at(rules.rankBy).is_number())
    {
        score.score = aggregates.at(rules.rankBy).get<double>();
    }
    if (metrics.contains("mean_return") && metrics.at("mean_return").is_number())
    {
        score.meanReturn = metrics.at("mean_return").get<double>();
    }
    return score;
}

} // namespace

editor::TuneSeedScore ExecuteTrial(TrialProgram const& program, fs::path const& base, TrialOrder const& order, fs::path const& folder)
{
    SweepRun run;
    run.settings = &order.settings;
    run.weights = &order.weights;
    run.seed = order.seed;
    run.name = order.name;
    run.folder = folder;
    if (order.kind != TrialKind::Sweep) return ExecuteTuneRun(program, base, run, order.kind == TrialKind::FirstRung, order.rules);
    Execute(program, base, order.rules, run);
    editor::TuneSeedScore score;
    score.seed = order.seed;
    return score;
}

} // namespace ppokit::tools
