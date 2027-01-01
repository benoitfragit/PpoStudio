// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Chooses, checks and places the curriculum of a training.
 */
#include "training_curriculum.hpp"

#include "collection_training.hpp"
#include "ppokit_run_tools.hpp"
#include "project_setup.hpp"
#include "ppokit/editor/curriculum_document.hpp"
#include "ppokit/editor/run_training_state.hpp"
#include "ppokit/eval/evaluation.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ppokit::tools {

namespace fs = std::filesystem;

namespace {

/**
 * @brief The curriculum progress a standard run must carry: the one of the resumed generation.
 * @param state State of the resumed generation.
 * @param update Update of that generation.
 * @return Nothing when the generation holds no curriculum progress.
 */
std::optional<PausedCurriculum> CurriculumToCarry(TrainingStateEnvelope const& state, std::uint64_t update)
{
    if (!state.curriculum) return std::nullopt;
    // Already paused: the pause started with the first standard run, not with this one.
    return PausedCurriculum{*state.curriculum, state.curriculumPausedSince.value_or(update)};
}

/**
 * @brief Restores the curriculum progress of the resumed generation.
 * @param curriculum Engine of the plan that runs now.
 * @param state State of the resumed generation.
 * @param startUpdate Update the training resumes from.
 * @param restartChanged --restart-curriculum: a plan that changed since the checkpoint starts
 *        again instead of being refused.
 * @param changed Receives, when the plan changed and starts again, the start of the sentence
 *        that says so ("The curriculum changed since the checkpoint (...)"); the caller ends
 *        it with the stage it starts again at.
 * @return False when the generation holds no progress that applies to this plan: the caller
 *         then starts the plan (at the stage reached when `changed` is set, as for a first
 *         run otherwise).
 * @throws std::runtime_error when an in-flight state belongs to another plan (a changed plan
 *         is refused on resume, unless `restartChanged`); it names the option that keeps the agent.
 */
bool RestoreCurriculumProgress(runtime::CurriculumEngine& curriculum, TrainingStateEnvelope const& state,
    std::uint64_t startUpdate, bool restartChanged, std::string& changed)
{
    if (!state.curriculum) return false;
    if (!state.curriculumPausedSince)
    {
        try
        {
            curriculum.RestoreJson(*state.curriculum);
        }
        catch (std::invalid_argument const& error)
        {
            if (!restartChanged)
                throw std::runtime_error(std::string(error.what())
                    + ". Run again with --restart-curriculum to keep the trained agent.");
            changed = std::string("The curriculum changed since the checkpoint (") + error.what() + ")";
            return false;
        }
        return true;
    }
    // The curriculum was switched off for a while. Its plan may have been edited meanwhile:
    // the saved progress then describes stages that no longer exist as they were.
    try
    {
        curriculum.RestoreJson(*state.curriculum);
    }
    catch (std::invalid_argument const& error)
    {
        changed = std::string("The curriculum changed while it was switched off (") + error.what() + ")";
        return false;
    }
    if (startUpdate < *state.curriculumPausedSince)
        throw std::runtime_error("published curriculum pause is later than the resumed update");
    std::uint64_t const without = startUpdate - *state.curriculumPausedSince;
    curriculum.SkipUpdates(without);
    std::cout << "Curriculum switched on again: "
              << (curriculum.Completed() ? std::string("all its stages are passed")
                      : "it continues at stage '" + curriculum.StageName() + "'")
              << " (" << without << " updates were trained without it).\n";
    return true;
}

/**
 * @brief Refuses a curriculum that waits for an evaluation suite the project does not have, or for a
 *        metric that its evaluations or its episodes do not measure: its stage would never be passed.
 */
void RequireStagePromotions(runtime::OrchestrationPlan const& plan, RunSetup const& setup)
{
    std::vector<std::string> const measured = eval::MetricNames(setup.task.metrics);
    for (runtime::OrchestrationStage const& stage : plan.stages)
    {
        runtime::PromotionCriterion const& promotion = stage.promotion;
        if (promotion.source == runtime::PromotionSource::Episode)
            (void)PromotionFlag(setup.task, stage.name, promotion.metric);
        if (promotion.source != runtime::PromotionSource::Evaluation) continue;
        if (!promotion.suite.empty() && FindSuite(setup.suites, promotion.suite) == nullptr)
        {
            throw std::runtime_error("PPOKit curriculum: stage '" + stage.name + "' waits for the evaluation suite '" + promotion.suite
                + "', which " + setup.project.Evaluations().string() + " does not have" + tools::AvailableSuites(setup.suites));
        }
        // Without a metric, the stage is passed with the gates of the suite.
        if (promotion.metric.empty() || std::find(measured.begin(), measured.end(), promotion.metric) != measured.end()) continue;
        std::string names;
        for (std::string const& name : measured) names += (names.empty() ? "" : ", ") + name;
        throw std::runtime_error("PPOKit curriculum: stage '" + stage.name + "': unknown metric '" + promotion.metric
            + "' (available: " + names + ")");
    }
}

/**
 * @brief Refuses a training that could never pass one of its stages: the evaluation suite it waits for does not run during
 *        training.
 * @details Two trainings may stay at such a stage, and one line says why: the practice of the last stage, and a training told
 * how many updates to make or how long to last. --until-curriculum asks for every stage to be passed. The stages before the
 * current one, those after it in a run of one stage, and those that never advance by themselves wait for nothing.
 */
void RequireStageEvaluations(runtime::OrchestrationPlan const& plan, runtime::CurriculumEngine const& curriculum,
    RunSetup const& setup, Options const& options)
{
    if (curriculum.Completed()) return;
    std::size_t const end = options.oneCurriculumStage ? curriculum.Stage() + 1 : plan.stages.size();
    for (std::size_t index = curriculum.Stage(); index < end; ++index)
    {
        runtime::OrchestrationStage const& stage = plan.stages[index];
        std::string const& name = stage.promotion.suite;
        if (stage.promotion.source != runtime::PromotionSource::Evaluation || !stage.autoAdvance
            || std::any_of(setup.suites.begin(), setup.suites.end(), [&name](eval::EvaluationSuite const& suite) {
                   return suite.everyUpdates != 0 && (name.empty() || suite.name == name);
               }))
            continue;
        std::string const reason = "stage '" + stage.name + "' waits for "
            + (name.empty() ? "an evaluation, and no suite of " + setup.project.Evaluations().string() + " runs during training: give one"
                            : "the evaluation suite '" + name + "', which does not run during training: give it")
            + " \"during_training\": {\"every_updates\": N}";
        bool const practice = index + 1 == plan.stages.size() || options.updates || options.untilUpdate || options.maxSeconds > 0.0;
        if (options.untilCurriculum || !practice) throw std::runtime_error("PPOKit curriculum: " + reason);
        std::cout << "Curriculum: " << reason << ".\n";
        return;
    }
}

/** @brief The curriculum file a training runs: that of --curriculum, else the project's when it is switched on; empty for none. */
fs::path CurriculumFile(RunSetup const& setup, Options const& options)
{
    fs::path file = options.curriculum;
    if (!file.empty() && file.is_relative()) file = setup.project.root / file;
    if (!options.noCurriculum && file.empty() && setup.project.RunsCommonCurriculum())
        file = setup.project.root / setup.project.externalCurriculum;
    return file;
}

/**
 * @brief The curriculum progress that a training carries while no curriculum runs, and what there is to say of it.
 * @details Whatever switched it off (project.json, --no-curriculum, a run without the --curriculum FILE of the
 * former ones), a resumed generation's progress is carried unchanged; only a run that does not resume (--fresh)
 * forgets it.
 */
std::optional<PausedCurriculum> PauseCurriculum(RunSetup const& setup, Options const& options, TrainingStart const& start)
{
    std::optional<PausedCurriculum> paused;
    if (start.state) paused = CurriculumToCarry(*start.state, start.update);
    // A curriculum that never ran and is switched off in project.json, as in every new
    // project, has nothing to say: the line is for a choice of this run, or a progress to keep.
    if (!setup.project.externalCurriculum.empty())
    {
        if (options.noCurriculum || paused)
            std::cout << "Curriculum switched off "
                      << (options.noCurriculum ? "by --no-curriculum" : "in " + setup.project.Manifest().filename().string())
                      << ": standard training (its stages are kept).\n";
    }
    else if (paused)
        std::cout << "No curriculum runs: standard training.\n";
    if (paused)
        std::cout << "Its progress up to update " << paused->since << " is kept for when it is switched on again.\n";
    return paused;
}

/** @brief Puts a curriculum where the training goes on with it: at the progress of the checkpoint, or at the start of a stage. */
void PlaceCurriculum(runtime::CurriculumEngine& curriculum, runtime::OrchestrationPlan const& plan, Options const& options,
    TrainingStart const& start)
{
    std::string changed;
    if (start.state && RestoreCurriculumProgress(curriculum, *start.state, start.update, options.restartCurriculum, changed))
    {
        if (!options.curriculumStage.empty() && curriculum.StageName() != options.curriculumStage)
            throw UsageError("--curriculum-stage '" + options.curriculumStage
                + "' differs from resumed stage '" + curriculum.StageName() + "'");
        return;
    }
    // The stage named; else, for a plan that changed, the stage the training had
    // reached (the rule the Studio announces, editor::ResumeOfCurriculumState);
    // else the first one: a new run, or a checkpoint that predates the common state
    // envelope, which is a baseline and not an in-flight common curriculum.
    std::optional<std::size_t> stage = 0;
    if (!options.curriculumStage.empty()) stage = curriculum.StageIndex(options.curriculumStage);
    else if (!changed.empty()) stage = editor::ResumeOfCurriculumState(plan, *start.state->curriculum).index;
    if (!stage) throw UsageError("unknown --curriculum-stage '" + options.curriculumStage + "'");
    curriculum.Restore(*stage, 0, 0, start.update, start.update);
    if (!changed.empty())
        std::cout << changed << ": the trained agent is kept and the curriculum starts again at stage '"
                  << curriculum.StageName() << "'.\n";
}

} // namespace

runtime::OrchestrationPlan SelectedCurriculumPlan(runtime::OrchestrationPlan plan, Options const& options)
{
    if (!options.curriculumLastStage.empty())
    {
        auto const last = std::find_if(plan.stages.begin(), plan.stages.end(), [&](auto const& stage) {
            return stage.name == options.curriculumLastStage;
        });
        if (last == plan.stages.end())
            throw UsageError("unknown --curriculum-last-stage '" + options.curriculumLastStage + "'");
        plan.stages.erase(last + 1, plan.stages.end());
    }
    for (runtime::OrchestrationStage& stage : plan.stages)
    {
        if (options.curriculumThreshold && stage.promotion.source == runtime::PromotionSource::Evaluation)
            stage.promotion.threshold = *options.curriculumThreshold;
        if (options.curriculumHostileZones || !options.curriculumObjectiveLayout.empty())
        {
            nlohmann::json payload = nlohmann::json::parse(stage.payload);
            if (options.curriculumHostileZones) payload["hostileZones"] = *options.curriculumHostileZones;
            if (!options.curriculumObjectiveLayout.empty())
                payload["objectiveLayout"] = options.curriculumObjectiveLayout;
            stage.payload = payload.dump();
        }
    }
    return plan;
}

StartedCurriculum StartCurriculum(RunSetup const& setup, Options const& options, TrainingStart const& start)
{
    StartedCurriculum started;
    started.file = CurriculumFile(setup, options);
    if (started.file.empty()) started.paused = PauseCurriculum(setup, options, start);
    else
    {
        runtime::OrchestrationPlan const plan = SelectedCurriculumPlan(runtime::LoadOrchestrationPlan(started.file), options);
        RequireStagePromotions(plan, setup);
        started.engine.emplace(plan);
        PlaceCurriculum(*started.engine, plan, options, start);
        RequireStageEvaluations(plan, *started.engine, setup, options);
    }
    // --restart-curriculum is no such choice: it only says what a curriculum that runs does, and the Studio adds it by itself.
    if (std::string const option = CurriculumOption(options); !started.engine && !option.empty())
        throw UsageError(option + " requires a curriculum that is declared and switched on, or --curriculum FILE");
    return started;
}

} // namespace ppokit::tools
