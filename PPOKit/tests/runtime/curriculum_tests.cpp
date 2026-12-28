// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/curriculum_tests.cpp
 * @brief The curriculum engine (promotion by episodes, evaluations and updates, rehearsal,
 *        persistence, pauses, validation of rehearsal weights), the scenario parameters of task.json and the generated typed Scenario.
 */
#include "ppokit/runtime/curriculum.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "ppokit/schema/train_schema.hpp"
#include "sample_task_layout.hpp"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using ppokit::schema::ParseTrainingPlan;
using ppokit::schema::SchemaError;
using ppokit::schema::TaskSchema;

int failures = 0;

void Check(bool condition, char const* description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

TaskSchema SampleTask()
{
    return ppokit::schema::LoadTaskSchema(PPOKIT_SAMPLE_TASK);
}

/** @brief Whether parsing `text` as a train.json fails with a message containing `expected`. */
void ExpectError(std::string const& text, std::string const& expected, char const* description)
{
    try
    {
        ParseTrainingPlan(text, "train.json");
    }
    catch (SchemaError const& error)
    {
        bool const matches = std::string(error.what()).find(expected) != std::string::npos;
        if (!matches)
        {
            std::cerr << "  message was: " << error.what() << '\n';
        }
        Check(matches, description);
        return;
    }
    Check(false, description);
}

/** @brief task.json declares the scenario parameters; train.json declares no curriculum. */
void ValidatesFiles()
{
    auto const task = SampleTask();
    Check(task.scenario.size() == 4 && task.scenario[1].values.size() == 2, "scenario parameters read in order");
    Check(task.scenario[1].defaultValue == 1.0, "enum default stored as its index");
    ExpectError(R"({"schema": "ppokit.train/1", "curriculum": {"stages": [{"name": "s", "sample": {}}]}})",
        "train.json: curriculum: a curriculum is not declared in this file: its stages go in the curriculum file "
        "of the project (project.json \"externalCurriculum\": \"curriculum.json\")",
        "a train.json with stages is refused, with where they go");
    Check(ParseTrainingPlan(R"({"schema": "ppokit.train/1", "probes": {"every": 5}})", "train.json").probeEvery == 5,
        "a train.json without stages is read");
}

void CommonEngineDecisions()
{
    using namespace ppokit::runtime;
    OrchestrationPlan plan;
    plan.id = "deterministic";
    plan.primaryUpdates = 3;
    plan.priorUpdates = 1;
    OrchestrationStage first;
    first.name = "warmup";
    first.payload = R"({"difficulty":0})";
    first.promotion.source = PromotionSource::Updates;
    first.promotion.updates = 4;
    plan.stages.push_back(first);
    OrchestrationStage gate;
    gate.name = "gate";
    gate.payload = R"({"difficulty":1})";
    gate.promotion.source = PromotionSource::Evaluation;
    gate.promotion.suite = "validation";
    gate.promotion.metric = "success.rate";
    gate.promotion.threshold = 0.75;
    plan.stages.push_back(gate);

    CurriculumEngine uninterrupted(plan);
    Check(!uninterrupted.RecordUpdate(3).changed, "update stage remains before its exact quota");
    auto const promoted = uninterrupted.RecordUpdate(4);
    Check(promoted.changed && uninterrupted.StageName() == "gate", "update quota promotes through the common engine");
    Check(uninterrupted.ActiveStage() == 1, "a new phase begins on its primary stage");
    uninterrupted.RecordUpdate(7);
    Check(uninterrupted.ActiveStage() == 0, "deterministic quota rehearsal selects a prior stage");
    std::string const state = uninterrupted.StateJson();
    CurriculumEngine resumed(plan);
    resumed.RestoreJson(state);
    Check(resumed.Stage() == uninterrupted.Stage() && resumed.ActiveStage() == uninterrupted.ActiveStage()
            && resumed.StageStartUpdate() == uninterrupted.StageStartUpdate(),
        "resume restores stage, update frontier and rehearsal exactly");
    auto const kept = resumed.RecordEvaluation("validation", {{"success.rate", 0.70}}, false);
    Check(!kept.changed && kept.reason.find("Maintained") != std::string::npos,
        "frozen evaluation below threshold keeps the stage with a reason");
    auto const completed = resumed.RecordEvaluation("validation", {{"success.rate", 0.75}}, true);
    Check(completed.completed && resumed.Completed(), "frozen evaluation at threshold completes the final stage");
    Check(resumed.StatusJson().find("last_evaluation") != std::string::npos,
        "Studio status contains criteria, evaluation and decision reason");

    OrchestrationPlan episodePlan;
    episodePlan.id = "episodes";
    OrchestrationStage episode;
    episode.name = "landing";
    episode.promotion.source = PromotionSource::Episode;
    episode.promotion.window = 4;
    episode.promotion.threshold = 0.75;
    episodePlan.stages = {episode, OrchestrationStage{"full", "{}", episode.promotion}};
    CurriculumEngine episodes(episodePlan);
    episodes.RecordEpisode(true, true);
    episodes.RecordEpisode(false, false);
    episodes.RecordEpisode(true, false);
    episodes.RecordEpisode(true, true);
    std::string const interrupted = episodes.StateJson();
    CurriculumEngine continued(episodePlan);
    continued.RestoreJson(interrupted);
    Check(continued.WindowEpisodes() == 3 && continued.WindowSuccesses() == 2,
        "ignored episodes and an interrupted window resume exactly");
    Check(continued.RecordEpisode(true, true).changed, "the resumed episode window makes the same promotion decision");

    CurriculumEngine failedWindow(episodePlan);
    failedWindow.RecordEpisode(true, false);
    failedWindow.RecordEpisode(true, false);
    failedWindow.RecordEpisode(true, true);
    auto const maintained = failedWindow.RecordEpisode(true, true);
    Check(!maintained.changed && maintained.reason.find("2/4") != std::string::npos,
        "a failed complete window keeps its decision counters in the reason");

    OrchestrationPlan manualPlan = episodePlan;
    manualPlan.stages.front().autoAdvance = false;
    CurriculumEngine manual(manualPlan);
    for (int episodeIndex = 0; episodeIndex < 4; ++episodeIndex) manual.RecordEpisode(true, true);
    Check(manual.Stage() == 0 && manual.LastReason().find("disabled") != std::string::npos,
        "a stage with automatic promotion disabled remains selected");

    OrchestrationPlan weightedPlan;
    weightedPlan.id = "weighted-rehearsal";
    weightedPlan.blockUpdates = 1;
    OrchestrationStage prior;
    prior.name = "prior";
    prior.promotion.source = PromotionSource::Evaluation;
    OrchestrationStage current = prior;
    current.name = "current";
    current.rehearsalWeights = {1, 2};
    weightedPlan.stages = {prior, current};
    CurriculumEngine weighted(weightedPlan);
    weighted.Restore(1, 0, 0, 0, 0);
    Check(weighted.ActiveStageName() == "current", "weighted rehearsal begins on the primary stage");
    weighted.RecordUpdate(1);
    Check(weighted.ActiveStageName() == "prior", "smooth weighted rehearsal selects the configured prior share");
    weighted.RecordUpdate(2);
    Check(weighted.ActiveStageName() == "current", "smooth weighted rehearsal returns to the primary share");

    bool incompatiblePlanRejected = false;
    try
    {
        OrchestrationPlan altered = weightedPlan;
        altered.blockUpdates = 2;
        CurriculumEngine incompatible(altered);
        incompatible.RestoreJson(weighted.StateJson());
    }
    catch (std::invalid_argument const&)
    {
        incompatiblePlanRejected = true;
    }
    Check(incompatiblePlanRejected, "resume rejects a changed rehearsal schedule");

    bool preciseThresholdRejected = false;
    try
    {
        OrchestrationPlan precise = weightedPlan;
        precise.stages[1].promotion.threshold = 0.12345671;
        precise.stages[1].maximumSeconds = 12.5;
        CurriculumEngine saved(precise);
        saved.Restore(1, 0, 0, 0, 0);
        Check(saved.MaximumSeconds() == 12.5, "the engine exposes the current stage time budget");
        precise.stages[1].promotion.threshold = 0.12345672;
        CurriculumEngine changed(precise);
        changed.RestoreJson(saved.StateJson());
    }
    catch (std::invalid_argument const&)
    {
        preciseThresholdRejected = true;
    }
    Check(preciseThresholdRejected, "resume distinguishes close floating-point plan values");

    bool inconsistentActiveStageRejected = false;
    try
    {
        std::string corrupted = weighted.StateJson();
        std::string const expected = "\"active_stage\":\"current\"";
        std::size_t const active = corrupted.find(expected);
        if (active == std::string::npos) throw std::runtime_error("test state has no active stage");
        corrupted.replace(active, expected.size(), "\"active_stage\":\"prior\"");
        CurriculumEngine inconsistent(weightedPlan);
        inconsistent.RestoreJson(corrupted);
    }
    catch (std::invalid_argument const&)
    {
        inconsistentActiveStageRejected = true;
    }
    Check(inconsistentActiveStageRejected, "resume rejects an inconsistent active rehearsal stage");

    bool completedWindowRejected = false;
    try
    {
        CurriculumEngine invalidWindow(episodePlan);
        invalidWindow.Restore(0, 4, 3);
    }
    catch (std::invalid_argument const&)
    {
        completedWindowRejected = true;
    }
    Check(completedWindowRejected, "resume rejects an episode window that already crossed its decision boundary");
}

using Scenario = ppokit::tests::sample::TaskLayout::Scenario;
static_assert(Scenario::Count == 4);
static_assert(static_cast<std::size_t>(Scenario::Start::Airborne) == 1);

/**
 * @brief Updates trained while the curriculum was switched off count for no stage: the update
 *        budget and the rehearsal schedule continue where they stopped.
 */
void PausedUpdatesCountForNoStage()
{
    using namespace ppokit::runtime;
    OrchestrationPlan plan;
    plan.id = "paused";
    plan.primaryUpdates = 3;
    plan.priorUpdates = 1;
    for (char const* name : {"first", "second"})
    {
        OrchestrationStage stage;
        stage.name = name;
        stage.promotion.source = PromotionSource::Updates;
        stage.promotion.updates = 10;
        plan.stages.push_back(stage);
    }
    CurriculumEngine paused(plan);
    paused.Restore(1, 0, 0, 20, 22);
    CurriculumEngine continuous(plan);
    continuous.Restore(1, 0, 0, 20, 22);
    // 50 updates of standard training, then the curriculum is switched on again.
    CurriculumEngine resumed(plan);
    resumed.RestoreJson(paused.StateJson());
    resumed.SkipUpdates(50);
    Check(resumed.StageName() == "second" && resumed.StageStartUpdate() == 70 && resumed.ActiveStage() == paused.ActiveStage(),
        "a pause keeps the stage and its rehearsal, and moves its start by the updates trained without it");
    bool same = true;
    for (std::uint64_t update = 23; update <= 29; ++update)
    {
        auto const expected = continuous.RecordUpdate(update);
        auto const actual = resumed.RecordUpdate(update + 50);
        same = same && expected.changed == actual.changed && continuous.ActiveStage() == resumed.ActiveStage()
            && continuous.Stage() == resumed.Stage();
    }
    Check(same && !resumed.Completed(), "after a pause the stage runs as if it had never stopped: same rehearsals, no early end");
    Check(continuous.RecordUpdate(30).completed && resumed.RecordUpdate(80).completed,
        "the update budget of the stage ends after as many curriculum updates, with or without a pause");
}

/**
 * @brief A plan whose stages pass every two updates, each rehearsing the first stage one block
 *        out of five: the shape of a curriculum whose stages pass faster than their cycle.
 */
ppokit::runtime::OrchestrationPlan FastStagesPlan(ppokit::runtime::RehearsalClock clock)
{
    using namespace ppokit::runtime;
    OrchestrationPlan plan;
    plan.id = "fast-stages";
    plan.blockUpdates = 1;
    plan.rehearsalClock = clock;
    for (std::size_t index = 0; index <= 25; ++index)
    {
        OrchestrationStage stage;
        stage.name = index == 0 ? std::string("patrol") : "combat-" + std::to_string(index);
        stage.promotion.source = PromotionSource::Updates;
        stage.promotion.updates = 2;
        if (index != 0)
        {
            stage.rehearsalWeights.assign(index + 1, 0);
            stage.rehearsalWeights.front() = 1;
            stage.rehearsalWeights.back() = 4;
        }
        plan.stages.push_back(stage);
    }
    plan.stages.back().autoAdvance = false;
    return plan;
}

/** @brief Number of updates in (from, to] whose block rehearses the first stage. */
std::size_t FirstStageBlocks(ppokit::runtime::CurriculumEngine& engine, std::uint64_t from, std::uint64_t to)
{
    std::size_t blocks = 0;
    for (std::uint64_t update = from + 1; update <= to; ++update)
    {
        engine.RecordUpdate(update);
        if (engine.ActiveStage() == 0) ++blocks;
    }
    return blocks;
}

/**
 * @brief The "run" rehearsal clock: the cycle goes on across promotions, pauses stay out of
 *        it, resume continues it exactly, and curriculum.json selects it.
 */
void RunClockKeepsRehearsalsAcrossPromotions()
{
    using namespace ppokit::runtime;
    CurriculumEngine stageClock(FastStagesPlan(RehearsalClock::Stage));
    stageClock.Restore(1, 0, 0, 0, 0);
    CurriculumEngine runClock(FastStagesPlan(RehearsalClock::Run));
    runClock.Restore(1, 0, 0, 0, 0);
    Check(FirstStageBlocks(stageClock, 0, 40) == 0,
        "stage clock: a stage promoted within two blocks never reaches a rehearsal late in its cycle");
    Check(FirstStageBlocks(runClock, 0, 40) == 8 && runClock.Stage() == 21,
        "run clock: the rehearsal keeps its share (8 of 40 blocks) while the stages pass at the same pace");
    Check(stageClock.StateJson().find("skipped_updates") == std::string::npos
            && runClock.StateJson().find("\"skipped_updates\":0") != std::string::npos,
        "only a run clock state carries the updates trained without the curriculum");

    bool otherClockRejected = false;
    try
    {
        CurriculumEngine other(FastStagesPlan(RehearsalClock::Stage));
        other.RestoreJson(runClock.StateJson());
    }
    catch (std::invalid_argument const&)
    {
        otherClockRejected = true;
    }
    Check(otherClockRejected, "resume rejects a state saved under the other rehearsal clock");

    CurriculumEngine continuous(FastStagesPlan(RehearsalClock::Run));
    continuous.Restore(1, 0, 0, 0, 0);
    CurriculumEngine interrupted(FastStagesPlan(RehearsalClock::Run));
    interrupted.Restore(1, 0, 0, 0, 0);
    FirstStageBlocks(continuous, 0, 23);
    FirstStageBlocks(interrupted, 0, 23);
    CurriculumEngine resumed(FastStagesPlan(RehearsalClock::Run));
    resumed.RestoreJson(interrupted.StateJson());
    bool sameAfterResume = true;
    for (std::uint64_t update = 24; update <= 40; ++update)
    {
        continuous.RecordUpdate(update);
        resumed.RecordUpdate(update);
        sameAfterResume = sameAfterResume && continuous.Stage() == resumed.Stage()
            && continuous.ActiveStage() == resumed.ActiveStage();
    }
    Check(sameAfterResume, "run clock: a resumed run continues the rehearsal cycle exactly");

    // 51 updates of standard training at update 23 (not a multiple of the 5-block cycle), then
    // the curriculum is switched on again.
    CurriculumEngine paused(FastStagesPlan(RehearsalClock::Run));
    paused.RestoreJson(interrupted.StateJson());
    paused.SkipUpdates(51);
    CurriculumEngine pausedResumed(FastStagesPlan(RehearsalClock::Run));
    pausedResumed.RestoreJson(paused.StateJson());
    Check(paused.ActiveStage() == interrupted.ActiveStage() && pausedResumed.ActiveStage() == interrupted.ActiveStage()
            && paused.StateJson().find("\"skipped_updates\":51") != std::string::npos,
        "run clock: a pause keeps the active rehearsal, and the saved state keeps the skipped updates");
    bool sameAfterPause = true;
    for (std::uint64_t update = 24; update <= 40; ++update)
    {
        interrupted.RecordUpdate(update);
        paused.RecordUpdate(update + 51);
        pausedResumed.RecordUpdate(update + 51);
        sameAfterPause = sameAfterPause && interrupted.Stage() == paused.Stage()
            && interrupted.ActiveStage() == paused.ActiveStage() && paused.ActiveStage() == pausedResumed.ActiveStage();
    }
    Check(sameAfterPause, "run clock: the updates trained without the curriculum do not move the rehearsal cycle");

    bool tooManySkippedRejected = false;
    try
    {
        CurriculumEngine invalid(FastStagesPlan(RehearsalClock::Run));
        invalid.Restore(1, 0, 0, 10, 20, false, 21);
    }
    catch (std::invalid_argument const&)
    {
        tooManySkippedRejected = true;
    }
    Check(tooManySkippedRejected, "resume rejects more skipped updates than trained updates");

    std::filesystem::path const file = std::filesystem::temp_directory_path() / "ppokit_rehearsal_clock.json";
    auto load = [&file](std::string const& clock) {
        {
            std::ofstream out(file, std::ios::trunc);
            out << R"({"schema": "ppokit.curriculum/1", "id": "clock", )" << clock
                << R"("stages": [{"name": "a", "promotion": {"source": "updates", "updates": 5}},
                    {"name": "b", "promotion": {"source": "updates", "updates": 5},
                     "rehearsal_weights": {"a": 1, "b": 3}}]})";
        }
        return LoadOrchestrationPlan(file);
    };
    auto refused = [&load](std::string const& clock) {
        try
        {
            load(clock);
        }
        catch (std::invalid_argument const&)
        {
            return true;
        }
        return false;
    };
    Check(load("").rehearsalClock == RehearsalClock::Stage
            && load(R"("rehearsal_clock": "stage", )").rehearsalClock == RehearsalClock::Stage
            && load(R"("rehearsal_clock": "run", )").rehearsalClock == RehearsalClock::Run,
        "curriculum.json: rehearsal_clock is 'stage' by default, or 'run'");
    Check(refused(R"("rehearsal_clock": "Run", )") && refused(R"("rehearsal_clock": 1, )"),
        "curriculum.json: any other rehearsal_clock is refused");
    std::filesystem::remove(file);
}

/**
 * @brief Three evaluation stages whose rehearsal ties make the first block of a promoted stage a
 *        rehearsal (a tie goes to the earliest stage), the last one completed by an update budget
 *        when `budget` is nonzero: the shapes of the Cloudbreak transitions 1v0->1v1 and 2v0->3v0.
 */
ppokit::runtime::OrchestrationPlan TiedRehearsalsPlan(ppokit::runtime::RehearsalClock clock, std::uint64_t budget)
{
    using namespace ppokit::runtime;
    OrchestrationPlan plan;
    plan.id = "tied-rehearsals";
    plan.blockUpdates = 3;
    plan.rehearsalClock = clock;
    for (char const* name : {"first", "second", "third"})
    {
        OrchestrationStage stage;
        stage.name = name;
        stage.promotion.source = PromotionSource::Evaluation;
        stage.promotion.suite = "validation";
        stage.promotion.metric = "success.rate";
        stage.promotion.threshold = 0.75;
        plan.stages.push_back(stage);
    }
    plan.stages[1].rehearsalWeights = {1, 1};
    plan.stages[2].rehearsalWeights = {2, 1, 2};
    if (budget != 0)
    {
        plan.stages[2].promotion = PromotionCriterion{};
        plan.stages[2].promotion.source = PromotionSource::Updates;
        plan.stages[2].promotion.updates = budget;
    }
    return plan;
}

/** @brief Whether a fresh engine of `plan` refuses `state` (RestoreJson). */
bool RefusesState(ppokit::runtime::OrchestrationPlan const& plan, std::string const& state)
{
    try
    {
        ppokit::runtime::CurriculumEngine engine(plan);
        engine.RestoreJson(state);
    }
    catch (std::invalid_argument const&)
    {
        return true;
    }
    return false;
}

/** @brief `state` with its "active_stage" replaced by `active`. */
std::string WithActiveStage(std::string state, std::string const& active)
{
    std::size_t const start = state.find("\"active_stage\":\"");
    if (start == std::string::npos) throw std::runtime_error("test state has no active stage");
    std::size_t const value = start + std::string("\"active_stage\":\"").size();
    state.replace(value, state.find('"', value) - value, active);
    return state;
}

/**
 * @brief PS01: every state the engine publishes resumes, right after a promotion and after the
 *        completion too, and a run resumed from any of them trains exactly as the run that went
 *        on, under both clocks. A completed curriculum keeps its final stage. States of
 *        PPOStudio 0.4.0 published at those two points still resume; other mismatches do not.
 */
void PromotionStatesResumeExactly()
{
    using namespace ppokit::runtime;
    std::vector<std::pair<std::string, double>> const passed{{"success.rate", 0.8}};
    std::vector<std::pair<std::string, double>> const failed{{"success.rate", 0.1}};
    for (RehearsalClock const clock : {RehearsalClock::Stage, RehearsalClock::Run})
    {
        for (std::uint64_t const budget : {std::uint64_t{0}, std::uint64_t{5}})
        {
            OrchestrationPlan const plan = TiedRehearsalsPlan(clock, budget);
            CurriculumEngine continuous(plan);
            bool everyStateResumes = true;
            bool sameRun = true;
            std::size_t promotions = 0;
            for (std::uint64_t update = 1; update <= 40 && !continuous.Completed(); ++update)
            {
                // Each event of the run that goes on is replayed by a run resumed just before it.
                for (int event = 0; event < 2; ++event)
                {
                    CurriculumEngine resumed(plan);
                    resumed.RestoreJson(continuous.StateJson());
                    auto play = [&](CurriculumEngine& engine) {
                        if (event == 0) return engine.RecordUpdate(update);
                        bool const good = update % 4 == 0;
                        return engine.RecordEvaluation("validation", good ? passed : failed, good);
                    };
                    CurriculumDecision const expected = play(continuous);
                    CurriculumDecision const actual = play(resumed);
                    promotions += expected.changed || expected.completed ? 1 : 0;
                    sameRun = sameRun && expected.changed == actual.changed && expected.completed == actual.completed
                        && continuous.StateJson() == resumed.StateJson();
                    everyStateResumes = everyStateResumes && !RefusesState(plan, continuous.StateJson());
                    if (continuous.Completed()) break;
                }
            }
            Check(continuous.Completed() && promotions == 3, "the scripted run completes its three stages");
            Check(everyStateResumes, "every state published by the engine, promotions and completion included, resumes");
            Check(sameRun, "a run resumed from any state trains the same stages as the run that went on");
            Check(continuous.ActiveStageName() == "third", "a completed curriculum keeps its final stage");
            continuous.RecordUpdate(41);
            Check(continuous.ActiveStageName() == "third", "the final stage stays active after the completion");
        }
    }

    // The schedule applies from the promotion: the tie of "second" gives its first block to "first".
    OrchestrationPlan const plan = TiedRehearsalsPlan(RehearsalClock::Stage, 0);
    CurriculumEngine promoted(plan);
    promoted.RecordUpdate(8);
    Check(promoted.RecordEvaluation("validation", passed, true).changed && promoted.StageName() == "second"
            && promoted.ActiveStageName() == "first",
        "a promotion selects the first block of the new stage's rehearsal schedule at once");
    std::string const atPromotion = promoted.StateJson();
    Check(!RefusesState(plan, atPromotion), "a state saved right after a promotion resumes");

    // PPOStudio 0.4.0 published the promoted stage as active until the next update.
    std::string const legacyPromotion = WithActiveStage(atPromotion, "second");
    Check(!RefusesState(plan, legacyPromotion), "a 0.4.0 state saved right after a promotion resumes");
    CurriculumEngine legacy(plan);
    legacy.RestoreJson(legacyPromotion);
    Check(legacy.ActiveStageName() == "first" && legacy.StateJson() == atPromotion,
        "a 0.4.0 state resumes on the active stage the schedule gives");
    Check(RefusesState(plan, WithActiveStage(atPromotion, "third")),
        "a saved active stage that is neither the scheduled one nor the promoted one is refused");
    // A refused state, whatever its fault, leaves the engine that runs as it was.
    CurriculumEngine running(plan);
    running.RecordUpdate(3);
    std::string const beforeRefusal = running.StateJson();
    auto const withText = [&atPromotion](std::string const& from, std::string const& to) {
        std::string state = atPromotion;
        return state.replace(state.find(from), from.size(), to);
    };
    for (std::string const& refused : {WithActiveStage(atPromotion, "third"), withText("\"reason\":", "\"reason\":7,\"was\":"),
             withText("\"last_update\":8", "\"last_update\":-8"), withText("\"last_update\":8", "\"last_update\":1e300")})
    {
        bool threw = false;
        try
        {
            running.RestoreJson(refused);
        }
        catch (std::exception const&)
        {
            threw = true;
        }
        Check(threw && running.StateJson() == beforeRefusal, "a refused state leaves the curriculum as it was");
    }
    Check(RefusesState(plan, withText("\"last_update\":8", "\"last_update\":-8")),
        "a negative count is refused as another plan is: --restart-curriculum starts again from it");
    bool refusedNumbers = false;
    try
    {
        running.Restore(0, 1, 2, 0, 5);
    }
    catch (std::invalid_argument const&)
    {
        refusedNumbers = true;
    }
    Check(refusedNumbers && running.StateJson() == beforeRefusal, "refused numbers leave the curriculum as it was");
    promoted.RecordUpdate(9);
    std::string const afterPromotion = promoted.StateJson();
    Check(promoted.ActiveStageName() == "first" && RefusesState(plan, WithActiveStage(afterPromotion, "second")),
        "after the first update of a stage, its own name in place of a rehearsal is refused");

    // A promotion by update budget selected its schedule before any publication, in 0.4.0 too:
    // its own name in place of the scheduled rehearsal is refused.
    OrchestrationPlan byBudget = plan;
    byBudget.stages[0].promotion = PromotionCriterion{};
    byBudget.stages[0].promotion.source = PromotionSource::Updates;
    byBudget.stages[0].promotion.updates = 2;
    CurriculumEngine budgeted(byBudget);
    Check(budgeted.RecordUpdate(2).changed && budgeted.StageName() == "second" && budgeted.ActiveStageName() == "first",
        "a promotion by update budget selects its first scheduled block");
    std::string const budgetPromotion = budgeted.StateJson();
    Check(!RefusesState(byBudget, budgetPromotion) && RefusesState(byBudget, WithActiveStage(budgetPromotion, "second")),
        "after a promotion by update budget, the promoted stage in place of its rehearsal is refused");

    // PPOStudio 0.4.0 went on rotating the rehearsals of a completed curriculum.
    // Weights {2, 1, 2} over blocks of 3 updates: block 3 (updates 9 to 11 of the stage) is "first".
    OrchestrationPlan const budgetPlan = TiedRehearsalsPlan(RehearsalClock::Stage, 9);
    CurriculumEngine completed(budgetPlan);
    completed.Restore(2, 0, 0, 10, 10);
    completed.RecordUpdate(19);
    Check(completed.Completed() && completed.ActiveStageName() == "third", "an update budget completes on the final stage");
    std::string const finished = completed.StateJson();
    Check(!RefusesState(budgetPlan, WithActiveStage(finished, "first")),
        "a 0.4.0 completed state saved on its scheduled rehearsal resumes");
    Check(RefusesState(budgetPlan, WithActiveStage(finished, "second")),
        "a completed state on a stage its schedule does not give is refused");
    // A completion by evaluation kept the final stage in 0.4.0: a rehearsal in its place is refused.
    OrchestrationPlan const evaluated = TiedRehearsalsPlan(RehearsalClock::Stage, 0);
    CurriculumEngine evaluatedEnd(evaluated);
    evaluatedEnd.Restore(2, 0, 0, 10, 19);
    Check(evaluatedEnd.ActiveStageName() == "first"
            && evaluatedEnd.RecordEvaluation("validation", passed, true).completed
            && evaluatedEnd.ActiveStageName() == "third",
        "an evaluation completes a curriculum on its final stage, from a rehearsal block");
    Check(RefusesState(evaluated, WithActiveStage(evaluatedEnd.StateJson(), "first")),
        "a completion by evaluation with its scheduled rehearsal in place of the final stage is refused");
}

/**
 * @brief PS02: an episode of a rehearsal block trains, but never enters the promotion window
 *        of the stage being learned.
 */
void RehearsalEpisodesDoNotPromote()
{
    using namespace ppokit::runtime;
    OrchestrationPlan plan;
    plan.id = "rehearsal-episodes";
    plan.blockUpdates = 1;
    for (char const* name : {"easy", "hard", "full"})
    {
        OrchestrationStage stage;
        stage.name = name;
        stage.promotion.source = PromotionSource::Episode;
        stage.promotion.window = 4;
        stage.promotion.threshold = 1.0;
        plan.stages.push_back(stage);
    }
    plan.stages[1].rehearsalWeights = {1, 1};
    CurriculumEngine engine(plan);
    engine.Restore(1, 0, 0, 0, 0);
    Check(engine.ActiveStageName() == "easy", "the first block of 'hard' rehearses 'easy'");
    bool promoted = false;
    for (int episode = 0; episode < 8; ++episode) promoted = promoted || engine.RecordEpisode(true, true).changed;
    Check(!promoted && engine.StageName() == "hard" && engine.WindowEpisodes() == 0,
        "successes played in a rehearsal block do not promote the stage being learned");
    CurriculumDecision const ignored = engine.RecordEpisode(0, true, true);
    Check(!ignored.changed && ignored.reason.find("rehearsal stage 'easy'") != std::string::npos
            && engine.LastReason().find("rehearsal") == std::string::npos,
        "a rehearsal episode is ignored with a reason, the status keeps the window's");
    for (int episode = 0; episode < 3; ++episode) engine.RecordEpisode(1, true, true);
    Check(engine.WindowEpisodes() == 3 && engine.RecordEpisode(1, true, true).changed && engine.StageName() == "full",
        "episodes played at the stage being learned fill its window and promote it");
    bool unknownRejected = false;
    try
    {
        engine.RecordEpisode(3, true, true);
    }
    catch (std::invalid_argument const&)
    {
        unknownRejected = true;
    }
    Check(unknownRejected, "an episode of a stage absent from the plan is refused");
}

/**
 * @brief PS04: every rehearsal weight of curriculum.json is checked before it is converted, and
 *        a refusal names the stage and the faulty value.
 */
void RehearsalWeightsAreValidated()
{
    using namespace ppokit::runtime;
    std::filesystem::path const file = std::filesystem::temp_directory_path() / "ppokit_rehearsal_weights.json";
    auto load = [&file](std::string const& weights) {
        {
            std::ofstream out(file, std::ios::trunc);
            out << R"({"schema": "ppokit.curriculum/1", "id": "weights", "block_updates": 10, "stages": [
                {"name": "a", "promotion": {"source": "updates", "updates": 5}},
                {"name": "b", "promotion": {"source": "updates", "updates": 5}},
                {"name": "c", "promotion": {"source": "updates", "updates": 5}, "rehearsal_weights": )"
                << weights << R"(},
                {"name": "d", "promotion": {"source": "updates", "updates": 5}}]})";
        }
        return LoadOrchestrationPlan(file);
    };
    auto refusal = [&load](std::string const& weights) {
        try
        {
            load(weights);
        }
        catch (std::invalid_argument const& error)
        {
            return std::string(error.what());
        }
        return std::string();
    };
    auto refusedWith = [&refusal](std::string const& weights, std::string const& expected) {
        std::string const message = refusal(weights);
        bool const matches = message.find("stage 'c'") != std::string::npos && message.find(expected) != std::string::npos;
        if (!matches) std::cerr << "  " << weights << " gave: '" << message << "'\n";
        return matches;
    };
    Check(load(R"({"a": 0, "c": 4294967295})").stages[2].rehearsalWeights == std::vector<std::uint32_t>{0, 0, 4294967295U},
        "rehearsal_weights: 0 and 4294967295 are kept, a stage left out rehearses 0 blocks");
    Check(refusedWith(R"({"a": -1, "c": 4})", "\"a\": -1"), "rehearsal_weights: a negative weight is refused");
    Check(refusedWith(R"({"a": 0.5, "c": 4})", "\"a\": 0.5"), "rehearsal_weights: a fractional weight is refused");
    Check(refusedWith(R"({"a": 2.0, "c": 4})", "\"a\": 2.0"), "rehearsal_weights: a weight written as a decimal is refused");
    Check(refusedWith(R"({"a": 4294967296, "c": 4})", "\"a\": 4294967296"),
        "rehearsal_weights: a weight beyond 4294967295 is refused");
    Check(refusedWith(R"({"a": "2", "c": 4})", "\"a\": \"2\"") && refusedWith(R"({"a": true, "c": 4})", "\"a\": true")
            && refusedWith(R"({"a": null, "c": 4})", "\"a\": null"),
        "rehearsal_weights: a string, a boolean or null is refused");
    Check(refusedWith(R"({"aa": 1, "c": 4})", "\"aa\": 1 names no stage"), "rehearsal_weights: an unknown stage is refused");
    Check(refusedWith(R"({"d": 1, "c": 4})", "\"d\": 1 names a later stage"), "rehearsal_weights: a later stage is refused");
    Check(refusedWith(R"({"a": 1, "c": 0})", "at least one block") && refusedWith(R"({"a": 1})", "at least one block")
            && refusedWith(R"({"a": 1, "c": -1})", "\"c\": -1") && refusedWith(R"({"a": 1, "c": 0.5})", "\"c\": 0.5"),
        "rehearsal_weights: the stage's own weight is a whole number of at least 1");
    Check(refusedWith("[1, 4]", "must be an object"), "rehearsal_weights: a list is refused");
    std::filesystem::remove(file);
}

/** @brief What refuses a curriculum file whose stages are `stages`, with `keys` before them; empty when it is read. */
std::string CurriculumRefusal(std::string const& stages, std::string const& keys = {})
{
    std::filesystem::path const file = std::filesystem::temp_directory_path() / "ppokit_curriculum_keys.json";
    std::ofstream(file, std::ios::trunc) << R"({"schema": "ppokit.curriculum/1", )" << keys << R"("stages": )" << stages << "}";
    std::string message;
    try
    {
        ppokit::runtime::LoadOrchestrationPlan(file);
    }
    catch (std::exception const& error)
    {
        message = error.what();
    }
    std::filesystem::remove(file);
    return message;
}

/**
 * @brief A misspelt key or a value of another kind in curriculum.json is refused by its name and
 *        its stage: it would silently leave the default rule, a promotion after one success.
 */
void StageRulesAreValidated()
{
    auto const stage = [](std::string const& promotion, std::string const& more = {}) {
        return R"([{"name": "easy", "promotion": {)" + promotion + "}" + more + "}]";
    };
    std::string const rule = R"("source": "episode", "metric": "success", "window": 50, "threshold": 0.8)";
    auto refusedWith = [](std::string const& message, std::string const& expected) {
        bool const matches = message.find(expected) != std::string::npos;
        if (!matches) std::cerr << "  expected '" << expected << "', got '" << message << "'\n";
        return matches;
    };
    Check(CurriculumRefusal(stage(rule, R"(, "payload": {"anything": [1, {"goes": -1.5}]}, "description": "why")"),
              R"("description": "for its readers", "_note": 1, "block_updates": 10, )").empty(),
        "curriculum.json: a free payload and descriptions are read");
    Check(CurriculumRefusal(stage(R"("source": "episode", "window": 50.0, "threshold": 1)")).empty(),
        "curriculum.json: 50.0 is a whole number");
    Check(refusedWith(CurriculumRefusal(stage(R"("source": "episode", "windw": 50)")), "stage 'easy'.promotion.windw: unknown key")
            && refusedWith(CurriculumRefusal(stage(R"("source": "episode", "treshold": 0.8)")), "stage 'easy'.promotion.treshold")
            && refusedWith(CurriculumRefusal(stage(rule, R"(, "autoadvance": false)")), "stage 'easy'.autoadvance: unknown key")
            && refusedWith(CurriculumRefusal(stage(rule), R"("rehearsal_every_block": 3, )"), "rehearsal_every_block: unknown key"),
        "curriculum.json: a misspelt key is refused with its stage");
    for (char const* const window : {"-1", "-50", "1.9", "true", "\"50\"", "null", "1e30"})
    {
        Check(refusedWith(CurriculumRefusal(stage(R"("source": "episode", "window": )" + std::string(window))),
                  "stage 'easy'.promotion.window: expected a whole number"), "curriculum.json: window is a whole number");
    }
    Check(refusedWith(CurriculumRefusal(stage(R"("source": "updates", "updates": -1)")), "stage 'easy'.promotion.updates")
            && refusedWith(CurriculumRefusal(stage(rule), R"("block_updates": -1, )"), "block_updates: expected a whole number")
            && refusedWith(CurriculumRefusal(stage(rule), R"("rehearsal_every_blocks": 0.5, )"), "rehearsal_every_blocks: ")
            && refusedWith(CurriculumRefusal(stage(R"("source": "evaluation", "threshold": -0.5)")), "stage 'easy'.promotion.threshold")
            && refusedWith(CurriculumRefusal(stage(R"("source": "evaluation", "threshold": "0.5")")), "stage 'easy'.promotion.threshold")
            && refusedWith(CurriculumRefusal(stage(rule, R"(, "auto_advance": 1)")), "stage 'easy'.auto_advance: expected true or false")
            && refusedWith(CurriculumRefusal(stage(rule, R"(, "max_seconds": -1)")), "stage 'easy'.max_seconds")
            && refusedWith(CurriculumRefusal(stage(R"("source": "evaluation", "suite": 3)")), "stage 'easy'.promotion.suite")
            && refusedWith(CurriculumRefusal(stage(R"("source": "episodes")")), "stage 'easy'.promotion.source: unknown promotion source")
            && refusedWith(CurriculumRefusal(stage(R"("window": 3)")), "stage 'easy'.promotion.source: missing required key"),
        "curriculum.json: a value of another kind is refused with its stage and its key");
    Check(refusedWith(CurriculumRefusal(R"([{"name": 3}])"), "stages[0].name") && refusedWith(CurriculumRefusal("{}"), "stages: ")
            && refusedWith(CurriculumRefusal(stage(rule + R"(, "threshold": 0.0)")), "stages[0].promotion.threshold: this key is written twice")
            && refusedWith(CurriculumRefusal(stage(R"("source": "episode", "threshold": 1e999)")),
                "stages[0].promotion.threshold: the number is too large"),
        "curriculum.json: a stage without name, a key written twice and a number too large are located");
}

/** @brief The historical quota files: negative quotas once gave a rehearsal cycle of 0 updates. */
void HistoricalQuotasAreValidated()
{
    using namespace ppokit::runtime;
    std::filesystem::path const file = std::filesystem::temp_directory_path() / "ppokit_quota_curriculum.json";
    auto load = [&file](std::string const& primary, std::string const& prior, std::string const& updates) {
        std::ofstream(file, std::ios::trunc) << R"({"formatVersion": 3, "description": "V3", "observationVersion": 10,
            "initialization": "scratch", "totalUpdates": 100, "rehearsal": {"primaryUpdates": )" << primary
            << R"(, "priorUpdates": )" << prior << R"(}, "stages": [
            {"id": "a", "blue": 1, "red": 0, "hostileZones": false, "updates": )" << updates << R"(},
            {"id": "b", "blue": 1, "red": 1, "hostileZones": false, "updates": 10}]})";
        return LoadOrchestrationPlan(file);
    };
    auto refused = [&load](std::string const& primary, std::string const& prior, std::string const& updates, char const* part) {
        try
        {
            load(primary, prior, updates);
        }
        catch (std::exception const& error)
        {
            return std::string(error.what()).find(part) != std::string::npos;
        }
        return false;
    };
    CurriculumEngine engine(load("27", "3", "1"));
    engine.RecordUpdate(1);
    Check(engine.StageName() == "b" && engine.StateJson().find("\"plan\":14269891239271500525,") != std::string::npos,
        "a quota file is read, with the fingerprint saved states hold");
    Check(refused("-1", "1", "1", "rehearsal.primaryUpdates") && refused("27", "3", "-1", "stage 'a'.updates")
            && refused("27.5", "3", "1", "rehearsal.primaryUpdates"),
        "a negative or fractional quota is refused with its key");
    Check(refused("18446744073709551615", "1", "1", "quotas are too large"), "a rehearsal cycle never overflows to 0");
    std::filesystem::remove(file);
}

void GeneratedScenarioIsTyped()
{
    std::vector<double> const values{12.5, 1.0, 1.0, 3.0};
    auto const scenario = Scenario::From(values);
    Check(scenario.windKt == 12.5 && scenario.start == Scenario::Start::Airborne && scenario.gusts
            && scenario.opponents == 3,
        "typed fields from scenario values");
    Check(std::string(Scenario::Names[0]) == "wind_kt", "parameter names");
}

} // namespace

int main()
{
    try
    {
        ValidatesFiles();
        CommonEngineDecisions();
        PausedUpdatesCountForNoStage();
        RunClockKeepsRehearsalsAcrossPromotions();
        PromotionStatesResumeExactly();
        RehearsalEpisodesDoNotPromote();
        RehearsalWeightsAreValidated();
        StageRulesAreValidated();
        HistoricalQuotasAreValidated();
        GeneratedScenarioIsTyped();
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
    if (failures != 0)
    {
        std::cerr << failures << " curriculum check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "PPOKit curriculum tests passed\n";
    return EXIT_SUCCESS;
}
