// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Curricula played by `ppokit-run`: stages, progress kept or restarted, rehearsals.
 */
#include "integration/ppokit_run/support.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>

#include <nlohmann/json.hpp>

#include "ppokit/artifacts/artifact.hpp"
#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/editor/program_failure.hpp"
#include "ppokit/runtime/run_log.hpp"

namespace run_tests {

/** @brief Equivalent decision observations must produce the same complete PPO update across rollout boundaries. */
void DecisionBootstrap(fs::path const& root)
{
    auto const immediate = MakeProject(root / "immediate-clock", 100.0);
    auto const deferred = MakeProject(root / "deferred-clock", 100.0);
    if (!std::ofstream(deferred / "defer-clock.fixture").put('1'))
        throw std::runtime_error("cannot enable the deferred clock fixture");
    for (auto const& project : {immediate, deferred})
    {
        auto const run = Run("train --fresh --updates 2 --project \"" + project.string() + "\"");
        Check(run.code == 0, "decision-clock training completed: " + run.output);
        if (run.code != 0) return;
    }
    auto const file = fs::path("checkpoints") / "latest.ppokit";
    auto expected = ppokit::artifacts::ReadArtifactHeader(immediate / file);
    auto const actual = ppokit::artifacts::ReadArtifactHeader(deferred / file);
    expected.created = actual.created; // Independent runs may publish in different UTC seconds.
    Check(expected.updates == 2 && ppokit::artifacts::HeaderLine(expected) == ppokit::artifacts::HeaderLine(actual)
            && CheckpointBody(immediate / file) == CheckpointBody(deferred / file),
        "PPO bootstraps on the same decision clock whether Step or BeginStep supplies it");
}

/** @brief An update-budget common curriculum ends training after that update's campaigns. */
void CurriculumEndsTraining(fs::path const& root)
{
    fs::path const project = MakeProject(root / "curriculum", 100.0);
    WriteSuite(project, "campaign", ">= 0", 3);
    WriteCurriculum(project, Json::array({{{"name", "bounded"}, {"payload", Json::object()},
        {"promotion", {{"source", "updates"}, {"updates", 3}}}}}));
    Outcome const finished = Run("train --updates 10 --fresh --project \"" + project.string() + "\"");
    Check(finished.code == 0 && Contains(finished.output, "curriculum ended the training at update 3")
            && Contains(finished.output, "evaluation 'campaign' at update 3") && !Contains(finished.output, "update 4/")
            && ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates == 3,
        "a curriculum that ends runs the update's campaigns, saves and stops: " + finished.output);
}

/**
 * @brief The same project trains with or without its curriculum: switched off, Train is a
 *        standard run that keeps the stages; evaluation, checkpoints and resume still work;
 *        switched on again, the same stages run.
 */
void CurriculumIsOptional(fs::path const& root)
{
    fs::path const project = MakeProject(root / "optional-curriculum", 100.0);
    WriteSuite(project, "campaign", ">= 0", 2);
    WriteCurriculum(project, Json::array({{{"name", "bounded"}, {"payload", Json::object()},
        {"promotion", {{"source", "updates"}, {"updates", 2}}}}}));
    Json const stages = ReadJson(project / "curriculum.json");

    SwitchCurriculum(project, false);
    Outcome const standard = Run("train --updates 4 --fresh --project \"" + project.string() + "\"");
    // As every new project: its stages never ran and nobody asked for them, so nothing is said of them.
    Check(standard.code == 0 && !Contains(standard.output, "Curriculum switched off")
            && !Contains(standard.output, "Curriculum ") && !Contains(standard.output, "curriculum ended the training")
            && Contains(standard.output, "evaluation 'campaign' at update 4")
            && ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates == 4,
        "switched off, training is a standard run with its evaluations and checkpoints: " + standard.output);
    Check(ReadJson(project / "curriculum.json") == stages && !fs::exists(project / "checkpoints" / "curriculum-status.json"),
        "a standard run keeps the stages and writes no curriculum progress");
    Outcome const resumed = Run("train --updates 2 --project \"" + project.string() + "\"");
    Check(resumed.code == 0 && Contains(resumed.output, "Resuming from")
            && ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates == 6,
        "a standard run resumes from its checkpoint: " + resumed.output);
    // The Studio adds this option by itself: it says what to do with a curriculum, not that one has to run.
    Outcome const restart = Run("train --updates 1 --restart-curriculum --project \"" + project.string() + "\"");
    Check(restart.code == 0 && ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates == 7,
        "--restart-curriculum changes nothing without a curriculum: " + restart.output);
    Outcome const untilCurriculum =
        Run("train --until-curriculum --fresh --project \"" + project.string() + "\"");
    Check(untilCurriculum.code != 0 && Contains(untilCurriculum.output, "switched on"),
        "--until-curriculum is refused while the curriculum is switched off: " + untilCurriculum.output);

    SwitchCurriculum(project, true);
    Outcome const staged = Run("train --updates 10 --fresh --project \"" + project.string() + "\"");
    Check(staged.code == 0 && Contains(staged.output, "curriculum ended the training at update 2")
            && !Contains(staged.output, "Curriculum switched off")
            && ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates == 2,
        "switched on again, the same stages run: " + staged.output);
}

/**
 * @brief Under a common curriculum the BEST follows the stage being learned: a promotion
 *        changes what a campaign plays, so a campaign of a later stage replaces the BEST of
 *        an earlier one whatever its metrics; within a stage the suite's criteria decide.
 */
void BestFollowsTheCurriculumStage(fs::path const& root)
{
    fs::path const project = MakeProject(root / "best-by-stage", 100.0);
    WriteSuite(project, "campaign", ">= 0", 1);
    WriteCurriculum(project, Json::array({
        {{"name", "first"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 3}}}},
        {{"name", "second"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 100}}}}}));
    std::string const at = " --project \"" + project.string() + "\"";
    fs::path const manifestPath = project / "checkpoints" / "best" / "campaign.json";

    Outcome const first = Run("train --updates 1 --fresh" + at);
    Json manifest = ReadJson(manifestPath);
    Check(first.code == 0 && manifest.at("update") == 1
            && manifest.at("report").at("curriculum") == Json{{"stage", 0}, {"name", "first"}},
        "the BEST records the curriculum stage its campaign was played at: " + first.output);

    // A report of the first stage that no campaign can equal on the suite's criteria.
    manifest["report"]["aggregates"]["reached.rate"] = 2.0;
    manifest["report"]["aggregates"]["distance.mean"] = -1.0;
    WriteJson(manifestPath, manifest);
    Outcome const same = Run("train --updates 1" + at);
    Check(same.code == 0 && PublishedCurriculum(project).at("stage") == "first" && ReadJson(manifestPath).at("update") == 1,
        "within a stage the criteria decide: the better report stays the BEST: " + same.output);

    Outcome const later = Run("train --updates 2" + at);
    Json const best = ReadJson(manifestPath);
    Check(later.code == 0 && PublishedCurriculum(project).at("stage") == "second"
            && best.at("update").get<std::uint64_t>() >= 3
            && best.at("report").at("curriculum") == Json{{"stage", 1}, {"name", "second"}},
        "a campaign of the next stage replaces the BEST of the stage before, whatever its metrics: " + later.output
            + best.dump());
    Check(ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "best" / "policy.ppokit").updates
            == best.at("update").get<std::uint64_t>(),
        "and the BEST files are those of that campaign");

    // The BEST of the stage left is kept whole, not overwritten.
    fs::path const kept = project / "checkpoints" / "best" / "stages" / "first";
    Check(fs::exists(kept / "campaign.json") && ReadJson(kept / "campaign.json") == manifest
            && ppokit::artifacts::ReadArtifactHeader(kept / "policy.ppokit").updates == 1
            && ppokit::artifacts::Sha256OfFile(kept / "policy.ppokit") == manifest.at("sha256")
            && ppokit::artifacts::Sha256OfFile(kept / "training.ppokit") == manifest.at("training_sha256"),
        "the BEST of the first stage is kept in best/stages/first: manifest, policy and training checkpoint");

    Outcome const fresh = Run("train --updates 1 --fresh" + at);
    bool archived = false;
    for (auto const& entry : fs::directory_iterator(project / "checkpoints" / "archive"))
    {
        archived = archived || fs::exists(entry.path() / "best" / "stages" / "first" / "campaign.json");
    }
    Check(fresh.code == 0 && !fs::exists(project / "checkpoints" / "best" / "stages") && archived
            && ReadJson(manifestPath).at("update") == 1,
        "a fresh run archives the stage BESTs with the BEST of the former run: " + fresh.output);
}

/**
 * @brief Switching the curriculum off and on again continues it where it stopped: the standard
 *        runs carry its progress, and their updates count for no stage. A plan edited meanwhile
 *        starts again instead of blocking the training.
 */
void CurriculumProgressSurvivesAPause(fs::path const& root)
{
    fs::path const project = MakeProject(root / "paused-curriculum", 100.0);
    WriteCurriculum(project, Json::array({
        {{"name", "first"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 2}}}},
        {{"name", "second"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 100}}}}}));
    std::string const at = " --project \"" + project.string() + "\"";

    Outcome const staged = Run("train --updates 3 --fresh" + at);
    Json const before = PublishedCurriculum(project);
    Check(staged.code == 0 && before.at("stage") == "second" && before.at("stage_start_update") == 2
            && !PublishedState(project).contains("curriculum_paused_since"),
        "the curriculum reaches its second stage at update 2: " + staged.output);
    {
        // The journal names the stage each update trained in: the promoting update is still "first".
        std::ifstream journal(project / "checkpoints" / "metrics.jsonl");
        std::map<std::uint64_t, std::string> stages;
        for (std::string line; std::getline(journal, line);)
        {
            Json const event = Json::parse(line);
            if (event.value("event", "") == "update") stages[event.at("update").get<std::uint64_t>()] = event.value("stage", "");
        }
        Check(stages[1] == "first" && stages[2] == "first" && stages[3] == "second",
            "the journal gives each update the stage it trained in");
    }

    SwitchCurriculum(project, false);
    Outcome const standard = Run("train --updates 4" + at);
    Check(standard.code == 0 && Contains(standard.output, "Curriculum switched off")
            && Contains(standard.output, "Its progress up to update 3 is kept")
            && ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates == 7,
        "switched off, the standard run says that it keeps the progress: " + standard.output);
    Check(PublishedCurriculum(project) == before && PublishedState(project).at("curriculum_paused_since") == 3,
        "the standard run publishes the curriculum progress unchanged, marked as paused since update 3");
    Outcome const again = Run("train --updates 1" + at);
    Check(again.code == 0 && PublishedCurriculum(project) == before
            && PublishedState(project).at("curriculum_paused_since") == 3,
        "a second standard run keeps the same progress and the same start of the pause: " + again.output);

    SwitchCurriculum(project, true);
    Outcome const resumed = Run("train --updates 2" + at);
    Json const after = PublishedCurriculum(project);
    Check(resumed.code == 0
            && Contains(resumed.output, "Curriculum switched on again: it continues at stage 'second' (5 updates")
            && Contains(resumed.output, "Curriculum stage 2/2 'second'"),
        "switched on again, the curriculum continues at its second stage: " + resumed.output);
    Check(after.at("stage") == "second" && after.at("stage_start_update") == 7 && after.at("last_update") == 10
            && !PublishedState(project).contains("curriculum_paused_since")
            && ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates == 10,
        "the five standard updates count for no stage, and the pause mark is gone: " + after.dump());

    // The plan is edited while the curriculum is off: its saved progress no longer applies.
    SwitchCurriculum(project, false);
    Outcome const pausedAgain = Run("train --updates 1" + at);
    WriteCurriculum(project, Json::array({
        {{"name", "easier"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 50}}}},
        {{"name", "second"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 100}}}}}));
    SwitchCurriculum(project, true);
    Outcome const edited = Run("train --updates 1" + at);
    Check(pausedAgain.code == 0 && edited.code == 0 && Contains(edited.output, "changed while it was switched off")
            && Contains(edited.output, "the trained agent is kept and the curriculum starts again at stage 'second'")
            && Contains(edited.output, "Curriculum stage 2/2 'second'")
            && PublishedCurriculum(project).at("stage") == "second"
            && PublishedCurriculum(project).at("stage_start_update") == 11
            && ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates == 12,
        "an edited plan starts again at the stage the training had reached, at the resumed update, without blocking: "
            + edited.output);

    // The same edit while the curriculum runs is still refused, as before.
    WriteCurriculum(project, Json::array({
        {{"name", "other"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 50}}}}}));
    Outcome const refused = Run("train --updates 1" + at);
    Check(refused.code == 1 && Contains(refused.output, "another curriculum plan")
            && Contains(refused.output, "Run again with --restart-curriculum to keep the trained agent.")
            && ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates == 12,
        "a plan changed while the curriculum runs is refused on resume, with the way out: " + refused.output);

    // --restart-curriculum: the learner is kept; the stage reached is gone, so the changed plan starts at its first stage.
    Outcome const restarted = Run("train --updates 1 --restart-curriculum" + at);
    Check(restarted.code == 0 && Contains(restarted.output, "Resuming from")
            && Contains(restarted.output, "The curriculum changed since the checkpoint")
            && Contains(restarted.output, "another curriculum plan")
            && Contains(restarted.output, "Curriculum stage 1/1 'other'")
            && PublishedCurriculum(project).at("stage") == "other"
            && PublishedCurriculum(project).at("stage_start_update") == 12
            && !PublishedState(project).contains("curriculum_paused_since")
            && ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates == 13,
        "--restart-curriculum resumes the learner and starts the changed plan again: " + restarted.output);
    Outcome const unchanged = Run("train --updates 1 --restart-curriculum" + at);
    Check(unchanged.code == 0 && !Contains(unchanged.output, "changed since the checkpoint")
            && PublishedCurriculum(project).at("stage_start_update") == 12
            && ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates == 14,
        "with an unchanged plan the option changes nothing: the curriculum continues: " + unchanged.output);
    // The stage to start again at can be named: the one the training had reached, as the Studio does.
    WriteCurriculum(project, Json::array({
        {{"name", "first"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 50}}}},
        {{"name", "other"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 60}}}}}));
    Outcome const named = Run("train --updates 1 --restart-curriculum --curriculum-stage other" + at);
    Check(named.code == 0 && Contains(named.output, "changed since the checkpoint")
            && Contains(named.output, "Curriculum stage 2/2 'other'")
            && PublishedCurriculum(project).at("stage") == "other"
            && PublishedCurriculum(project).at("stage_start_update") == 14
            && ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates == 15,
        "--restart-curriculum starts again at the stage --curriculum-stage names: " + named.output);
    Outcome const without = Run("train --updates 1 --restart-curriculum --no-curriculum" + at);
    Check(without.code == 2 && Contains(without.output, "--no-curriculum cannot be combined")
            && ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates == 15,
        "the option is refused with --no-curriculum, which runs no curriculum: " + without.output);
    Outcome const evaluated = Run("eval --restart-curriculum" + at);
    Check(evaluated.code == 2 && Contains(evaluated.output, "curriculum options apply only to train"),
        "the option applies to train only: " + evaluated.output);
}

/**
 * @brief --no-curriculum pauses the curriculum exactly as the project switch does: the
 *        command line, the Studio and the CI keep the same progress, a resumed run carries it
 *        however it was switched off, and only a run that does not resume forgets it.
 */
void NoCurriculumOptionKeepsTheProgress(fs::path const& root)
{
    fs::path const project = MakeProject(root / "no-curriculum-option", 100.0);
    Json const plan = Json::array({
        {{"name", "first"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 2}}}},
        {{"name", "second"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 100}}}}});
    WriteCurriculum(project, plan);
    std::string const at = " --project \"" + project.string() + "\"";
    auto const updates = [&project] {
        return ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates;
    };

    Outcome const staged = Run("train --updates 3 --fresh" + at);
    Json const before = PublishedCurriculum(project);
    Check(staged.code == 0 && before.at("stage") == "second" && before.at("stage_start_update") == 2,
        "the curriculum reaches its second stage at update 2: " + staged.output);

    Outcome const option = Run("train --updates 2 --no-curriculum" + at);
    Check(option.code == 0 && Contains(option.output, "Curriculum switched off by --no-curriculum")
            && Contains(option.output, "Its progress up to update 3 is kept") && updates() == 5,
        "--no-curriculum says that it keeps the progress: " + option.output);
    Check(PublishedCurriculum(project) == before && PublishedState(project).at("curriculum_paused_since") == 3,
        "--no-curriculum publishes the curriculum progress unchanged, paused since update 3");

    // Repeated, then through the other interface: one pause, started at update 3.
    Outcome const repeated = Run("train --updates 1 --no-curriculum" + at);
    SwitchCurriculum(project, false);
    Outcome const switched = Run("train --updates 2" + at);
    Check(repeated.code == 0 && switched.code == 0 && Contains(switched.output, "Curriculum switched off in project.json")
            && PublishedCurriculum(project) == before && PublishedState(project).at("curriculum_paused_since") == 3
            && updates() == 8,
        "the option and the project switch continue the same pause: " + switched.output);

    SwitchCurriculum(project, true);
    Outcome const resumed = Run("train --updates 2" + at);
    Json const after = PublishedCurriculum(project);
    Check(resumed.code == 0
            && Contains(resumed.output, "Curriculum switched on again: it continues at stage 'second' (5 updates")
            && after.at("stage") == "second" && after.at("stage_start_update") == 7 && after.at("last_update") == 10
            && !PublishedState(project).contains("curriculum_paused_since") && updates() == 10,
        "switched on again, the stage continues and the five updates without it count for no stage: " + after.dump());
    Json const status = ReadJson(project / "checkpoints" / "curriculum-status.json");
    Check(status.dump().find("second") != std::string::npos,
        "the curriculum status of the Studio is published again: " + status.dump());

    // A plan edited during a pause made on the command line starts again, as for the switch.
    Outcome const pausedAgain = Run("train --updates 1 --no-curriculum" + at);
    WriteCurriculum(project, Json::array({
        {{"name", "easier"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 50}}}},
        {{"name", "second"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 100}}}}}));
    Outcome const edited = Run("train --updates 1" + at);
    Check(pausedAgain.code == 0 && edited.code == 0 && Contains(edited.output, "changed while it was switched off")
            && PublishedCurriculum(project).at("stage") == "second"
            && PublishedCurriculum(project).at("stage_start_update") == 11 && updates() == 12,
        "a plan edited during the pause starts again at the stage the training had reached: " + edited.output);

    // A real reset is another matter: a run that does not resume carries nothing.
    Outcome const fresh = Run("train --updates 1 --fresh --no-curriculum" + at);
    Check(fresh.code == 0 && !PublishedState(project).contains("curriculum") && updates() == 1,
        "--fresh --no-curriculum starts over without any curriculum progress: " + fresh.output);
    Outcome const plain = Run("train --updates 1 --no-curriculum" + at);
    Check(plain.code == 0 && !PublishedState(project).contains("curriculum")
            && !Contains(plain.output, "Its progress"),
        "a generation without curriculum progress publishes none: " + plain.output);

    // A project without any curriculum: the same envelope as ever, nothing announced.
    fs::path const bare = MakeProject(root / "no-curriculum-at-all", 100.0);
    std::string const bareAt = " --project \"" + bare.string() + "\"";
    Outcome const first = Run("train --updates 1 --fresh" + bareAt);
    Outcome const second = Run("train --updates 1" + bareAt);
    Json const envelope = Json::parse(ReadJson(bare / "checkpoints" / "generation.json").at("state").get<std::string>());
    Check(first.code == 0 && second.code == 0 && !envelope.contains("curriculum")
            && !envelope.contains("curriculum_paused_since") && !Contains(second.output, "Curriculum"),
        "a project without curriculum publishes no curriculum state: " + second.output);
}

namespace {

/** @brief A stage of a test curriculum that is passed after `updates` updates. */
Json UpdateStage(std::string const& name, std::uint64_t updates)
{
    return {{"name", name}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", updates}}}};
}

} // namespace

/**
 * @brief A curriculum that changed starts again at the stage the training had reached, by its
 *        name, whether it ran or was switched off meanwhile; the refusal names the option that
 *        keeps the agent. The status the Studio reads follows the restart at once.
 */
void ChangedCurriculumRestartsAtTheStageReached(fs::path const& root)
{
    fs::path const project = MakeProject(root / "restart-at-stage", 100.0);
    WriteCurriculum(project, Json::array({UpdateStage("first", 2), UpdateStage("second", 100)}));
    std::string const at = " --project \"" + project.string() + "\"";
    auto const updates = [&project] {
        return ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates;
    };
    fs::path const statusFile = project / "checkpoints" / "curriculum-status.json";

    Outcome const staged = Run("train --updates 3 --fresh" + at);
    Check(staged.code == 0 && PublishedCurriculum(project).at("stage") == "second", "the second stage is reached: " + staged.output);

    // The rule of the stage reached changes: refused as before, and the refusal says how to go on.
    WriteCurriculum(project, Json::array({UpdateStage("first", 2), UpdateStage("second", 50)}));
    Outcome const refused = Run("train --updates 1" + at);
    Check(refused.code == 1 && Contains(refused.output, "saved state belongs to another curriculum plan")
            && Contains(refused.output, "Run again with --restart-curriculum to keep the trained agent.") && updates() == 3,
        "a changed plan is refused with exit code 1 and the option that keeps the agent: " + refused.output);
    // Killed before its first checkpoint, a restarted run would leave the old status: it is written when the run starts.
    Outcome const restarted = Run("train --updates 1 --save-every 100 --restart-curriculum" + at);
    Check(restarted.code == 0 && Contains(restarted.output, "The curriculum changed since the checkpoint")
            && Contains(restarted.output, "the trained agent is kept and the curriculum starts again at stage 'second'")
            && Contains(restarted.output, "Curriculum stage 2/2 'second'")
            && PublishedCurriculum(project).at("stage") == "second"
            && PublishedCurriculum(project).at("stage_start_update") == 3 && updates() == 4,
        "--restart-curriculum alone starts again at the stage the training had reached: " + restarted.output);

    // The same change while the curriculum is switched off: the stage reached is kept too.
    SwitchCurriculum(project, false);
    Outcome const standard = Run("train --updates 1" + at);
    WriteCurriculum(project, Json::array({UpdateStage("first", 2), UpdateStage("second", 60)}));
    SwitchCurriculum(project, true);
    Outcome const switchedOn = Run("train --updates 1" + at);
    Check(standard.code == 0 && switchedOn.code == 0 && Contains(switchedOn.output, "changed while it was switched off")
            && Contains(switchedOn.output, "starts again at stage 'second'")
            && Contains(switchedOn.output, "Curriculum stage 2/2 'second'")
            && PublishedCurriculum(project).at("stage") == "second"
            && PublishedCurriculum(project).at("stage_start_update") == 5 && updates() == 6,
        "a plan changed while it was switched off starts again at the stage reached, not at the first: " + switchedOn.output);

    // A stage named on the command line wins; a stage that no longer exists sends back to the first.
    WriteCurriculum(project, Json::array({UpdateStage("first", 2), UpdateStage("second", 70)}));
    Outcome const named = Run("train --updates 1 --restart-curriculum --curriculum-stage first" + at);
    Check(named.code == 0 && Contains(named.output, "starts again at stage 'first'")
            && PublishedCurriculum(project).at("stage") == "first",
        "--curriculum-stage still names the stage to start again at: " + named.output);
    WriteCurriculum(project, Json::array({UpdateStage("alpha", 50), UpdateStage("beta", 50)}));
    Outcome const renamed = Run("train --updates 1 --restart-curriculum" + at);
    Check(renamed.code == 0 && Contains(renamed.output, "starts again at stage 'alpha'")
            && Contains(renamed.output, "Curriculum stage 1/2 'alpha'") && PublishedCurriculum(project).at("stage") == "alpha",
        "without a stage of the name reached, the changed plan starts at its first stage: " + renamed.output);
    Json const status = ReadJson(statusFile);
    Check(status.at("stage") == "alpha" && status.at("index") == 0, "the status names the stage of the restart: " + status.dump());

    // A file that is not JSON: the refusal names the file, as for the other files of a project.
    std::string const kept = ReadText(project / "curriculum.json");
    std::ofstream(project / "curriculum.json") << "{ \"schema\": \"ppokit.curriculum/1\",\n  \"stages\": [ ,,, ]\n}\n";
    Outcome const broken = Run("train --updates 1" + at);
    auto const failure = ppokit::editor::ExplainFailure("Train", broken.code, Lines(broken.output), project);
    Check(broken.code == 1 && Contains(broken.output, "curriculum.json: invalid JSON: ")
            && failure.cause == ppokit::editor::FailureCause::UnreadableFile && failure.detail == "curriculum.json"
            && Contains(failure.text, "line 2") && !Contains(failure.text, "json.exception") && updates() == 8,
        "a curriculum file that is not JSON is refused with its name and the line: " + broken.output + " / " + failure.text);
    std::ofstream(project / "curriculum.json") << kept;
}

/**
 * @brief A completed curriculum trains nothing more and says so, also after a pause; a stage
 *        appended to it is the one that trains, not the stages already passed.
 */
void CompletedCurriculumSaysNothingIsLeft(fs::path const& root)
{
    fs::path const project = MakeProject(root / "completed-curriculum", 100.0);
    WriteCurriculum(project, Json::array({UpdateStage("first", 1), UpdateStage("second", 1)}));
    std::string const at = " --project \"" + project.string() + "\"";
    auto const updates = [&project] {
        return ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates;
    };
    Outcome const completed = Run("train --updates 5 --fresh" + at);
    Check(completed.code == 0 && Contains(completed.output, "curriculum ended the training at update 2") && updates() == 2
            && Contains(completed.output, "Done. "),
        "the curriculum completes at update 2: " + completed.output);

    Outcome const again = Run("train --updates 5" + at);
    Check(again.code == 0 && Contains(again.output, "The curriculum is completed: nothing is left to train.")
            && Contains(again.output, "change a stage of curriculum.json or train with --no-curriculum")
            && !Contains(again.output, "Training '") && !Contains(again.output, "Done.") && updates() == 2,
        "a Train on a completed curriculum says that nothing is left to train, with exit code 0 as before: " + again.output);
    Outcome const goal = Run("train --updates 5 --until-curriculum" + at);
    Check(goal.code == 0 && Contains(goal.output, "nothing is left to train") && updates() == 2,
        "--until-curriculum on a completed curriculum says the same: " + goal.output);

    // Switched off, trained further, switched on again: the curriculum is still completed.
    SwitchCurriculum(project, false);
    Outcome const standard = Run("train --updates 1" + at);
    SwitchCurriculum(project, true);
    Outcome const switchedOn = Run("train --updates 5" + at);
    Check(standard.code == 0 && switchedOn.code == 0 && Contains(switchedOn.output, "Curriculum switched on again")
            && Contains(switchedOn.output, "The curriculum is completed: nothing is left to train.")
            && !Contains(switchedOn.output, "Done.") && updates() == 3,
        "after a pause a completed curriculum does not end without a word: " + switchedOn.output);

    // A stage appended to a completed curriculum: the stages already passed are not trained again.
    WriteCurriculum(project, Json::array({UpdateStage("first", 1), UpdateStage("second", 1), UpdateStage("third", 2)}));
    Outcome const appended = Run("train --updates 10 --restart-curriculum" + at);
    Check(appended.code == 0 && Contains(appended.output, "starts again at stage 'third'")
            && Contains(appended.output, "Curriculum stage 3/3 'third'")
            && Contains(appended.output, "curriculum ended the training at update 5") && updates() == 5
            && Contains(appended.output, "Done. "),
        "a stage appended to a completed curriculum is the one that trains: " + appended.output);
    // The last stage itself changed: it is the one that trains again.
    WriteCurriculum(project, Json::array({UpdateStage("first", 1), UpdateStage("second", 1), UpdateStage("third", 3)}));
    Outcome const lastChanged = Run("train --updates 10 --restart-curriculum" + at);
    Check(lastChanged.code == 0 && Contains(lastChanged.output, "starts again at stage 'third'")
            && Contains(lastChanged.output, "curriculum ended the training at update 8") && updates() == 8,
        "a completed curriculum whose last stage changed trains that stage again: " + lastChanged.output);
}

/**
 * @brief A stage that waits for an evaluation suite that never runs during training is refused, before anything
 *        of the former run moves, when nothing else ends the training there; otherwise one line says it.
 */
void StageWaitingForAnEvaluationThatNeverRuns(fs::path const& root)
{
    fs::path const project = MakeProject(root / "silent-suite", 100.0);
    std::string const at = " --project \"" + project.string() + "\"";
    fs::path const checkpoints = project / "checkpoints";
    WriteSuite(project, "final", ">= 0", 1);
    Json suite = ReadJson(project / "eval" / "final.json");
    suite.erase("during_training");
    WriteJson(project / "eval" / "final.json", suite);
    auto const updates = [&checkpoints] { return ppokit::artifacts::ReadArtifactHeader(checkpoints / "latest.ppokit").updates; };
    Json evaluated{{"name", "evaluated"}, {"payload", Json::object()},
        {"promotion", {{"source", "evaluation"}, {"suite", "final"}, {"metric", "reached.rate"}, {"threshold", 0.0}}}};
    std::string const reason = "stage 'evaluated' waits for the evaluation suite 'final', which does not run during training: "
                               "give it \"during_training\": {\"every_updates\": N}";

    // Told how long to train, a training may stay at a stage: it says why.
    WriteCurriculum(project, Json::array({evaluated, UpdateStage("next", 2)}));
    Outcome const numbered = Run("train --fresh --updates 1" + at);
    Check(numbered.code == 0 && updates() == 1 && Contains(numbered.output, reason),
        "a training of a number of updates says that it cannot pass its stage: " + numbered.output);
    Outcome const timed = Run("train --resume --max-seconds 1" + at);
    Check(timed.code == 0 && updates() > 1 && Contains(timed.output, "Curriculum: " + reason),
        "and so does a training of a number of seconds: " + timed.output.substr(0, 800));
    std::map<std::string, std::string> const before = Fingerprint(checkpoints);
    // The time limit only ends the test, should the training start.
    for (std::string const arguments : {"--fresh", "--resume", "--fresh --until-curriculum --max-seconds 5",
             "--resume --until-curriculum --updates 1"})
    {
        Outcome const refused = Run("train " + arguments + at);
        Check(refused.code == 1 && Contains(refused.output, "PPOKit curriculum: " + reason)
                && Fingerprint(checkpoints) == before && Archives(project).empty(),
            "a stage that no evaluation can pass is refused, train " + arguments + ": " + refused.output);
    }
    // Without a suite named, any that runs during training would do.
    Json const named = evaluated;
    evaluated["promotion"].erase("suite");
    WriteCurriculum(project, Json::array({evaluated, UpdateStage("next", 2)}));
    Outcome const unnamed = Run("train --fresh" + at);
    Check(unnamed.code == 1 && Contains(unnamed.output, "stage 'evaluated' waits for an evaluation, and no suite of ")
            && Fingerprint(checkpoints) == before,
        "and so is a stage that names no suite when none runs: " + unnamed.output);
    evaluated = named;

    // The stages before the one that trains wait for nothing any more.
    WriteCurriculum(project, Json::array({evaluated, UpdateStage("next", 2)}));
    Outcome const later = Run("train --fresh --until-curriculum --curriculum-stage next" + at);
    Check(later.code == 0 && updates() == 2 && !Contains(later.output, reason),
        "a training that starts after that stage is not concerned: " + later.output);
    // Nor does a run of one stage wait for those after it.
    WriteCurriculum(project, Json::array({UpdateStage("first", 1), evaluated, UpdateStage("next", 2)}));
    Outcome const one = Run("train --fresh --one-curriculum-stage" + at);
    Check(one.code == 0 && updates() == 1 && !Contains(one.output, reason), "nor is a run of one stage before it: " + one.output);
    // The last stage may be practised without an end; a stage that never advances waits for nothing.
    WriteCurriculum(project, Json::array({UpdateStage("first", 1), evaluated}));
    Outcome const last = Run("train --fresh" + at);
    Check(last.code == 0 && updates() == 100 && Contains(last.output, reason), "the last stage is practised, and the line says it: "
            + last.output.substr(0, 800));
    Outcome const goal = Run("train --fresh --until-curriculum --max-seconds 5" + at);
    Check(goal.code == 1 && Contains(goal.output, reason), "unless the curriculum has to be completed: " + goal.output);
    evaluated["auto_advance"] = false;
    WriteCurriculum(project, Json::array({UpdateStage("first", 1), evaluated}));
    Outcome const kept = Run("train --fresh --updates 2" + at);
    Check(kept.code == 0 && updates() == 2 && !Contains(kept.output, reason),
        "a stage that is never passed by itself waits for nothing: " + kept.output);
}

/**
 * @brief A number of updates given with --until-curriculum ends the training too, whichever comes
 *        first; alone, --until-curriculum goes on until the last stage is passed.
 */
void UpdateLimitWithUntilCurriculum(fs::path const& root)
{
    fs::path const project = MakeProject(root / "limited-curriculum", 100.0);
    WriteCurriculum(project, Json::array({UpdateStage("first", 2), UpdateStage("second", 10)}));
    std::string const at = " --project \"" + project.string() + "\"";
    auto const updates = [&project] {
        return ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates;
    };
    Outcome const relative = Run("train --until-curriculum --updates 3 --fresh" + at);
    Check(relative.code == 0 && updates() == 3 && PublishedCurriculum(project).at("stage") == "second"
            && Contains(relative.output, "update 3/3") && !Contains(relative.output, "curriculum ended the training"),
        "--updates ends a training that goes on until its curriculum is completed: " + relative.output);
    // The run did what it was asked: no failure, but its last lines must not read as a completed curriculum.
    std::string const unfinished = "The curriculum is not completed: it is at stage 2/2 'second'.";
    Check(Contains(relative.output, unfinished), "such an end says where the curriculum is: " + relative.output);
    Outcome const absolute = Run("train --until-curriculum --until-update 5" + at);
    Check(absolute.code == 0 && updates() == 5 && Contains(absolute.output, "update 5/5"),
        "and so does --until-update: " + absolute.output);
    Outcome const completed = Run("train --until-curriculum --until-update 50" + at);
    Check(completed.code == 0 && updates() == 12 && Contains(completed.output, "curriculum ended the training at update 12")
            && !Contains(completed.output, "not completed"),
        "the curriculum still ends it when it is completed first: " + completed.output);
    WriteCurriculum(project, Json::array({UpdateStage("first", 2), UpdateStage("second", 1000000)}));
    Outcome const budget = Run("train --until-curriculum --max-seconds 1 --fresh" + at);
    Check(budget.code == 0 && Contains(budget.output, "Time budget of 1 s spent") && Contains(budget.output, unfinished),
        "a time budget that ends it is no completed curriculum either: " + budget.output);
    Outcome const plain = Run("train --updates 1" + at);
    Check(plain.code == 0 && !Contains(plain.output, "not completed"),
        "a training that was not asked to complete the curriculum says nothing of it: " + plain.output);
    // More than the 100 updates of a training that is told nothing.
    WriteCurriculum(project, Json::array({UpdateStage("first", 2), UpdateStage("second", 103)}));
    Outcome const alone = Run("train --until-curriculum --fresh" + at);
    Check(alone.code == 0 && updates() == 105 && Contains(alone.output, "update 104  episodes"),
        "alone, --until-curriculum has no last update: " + alone.output);
}

/**
 * @brief A run of one curriculum stage saves the update that passes the stage, whatever passes it and
 *        however far the next checkpoint is: the next run trains the next stage from there.
 */
void OneStageRunSavesTheStagePassed(fs::path const& root)
{
    // `reached` is a flag of task.json; with a threshold of 0 the first two episodes pass the stage.
    Json const byEpisodes{{"name", "first"}, {"payload", Json::object()},
        {"promotion", {{"source", "episode"}, {"metric", "reached"}, {"window", 2}, {"threshold", 0.0}}}};
    std::map<std::string, Json> const promotions{{"episodes", byEpisodes}, {"updates", UpdateStage("first", 3)}};
    for (auto const& [name, first] : promotions)
    {
        fs::path const project = MakeProject(root / ("one-stage-by-" + name), 100.0);
        WriteCurriculum(project, Json::array({first, UpdateStage("second", 100)}));
        std::string const at = " --project \"" + project.string() + "\"";
        fs::path const latest = project / "checkpoints" / "latest.ppokit";

        Outcome const passed = Run("train --updates 50 --save-every 1000 --fresh --one-curriculum-stage" + at);
        std::uint64_t const update = JournaledUpdates(project);
        Check(passed.code == 0 && update != 0 && update < 50
                && Contains(passed.output, "The selected curriculum stage passed at update " + std::to_string(update)),
            "a run of one stage ends at the update that passes it, by " + name + ": " + passed.output);
        bool const saved = fs::exists(latest);
        Check(saved && ppokit::artifacts::ReadArtifactHeader(latest).updates == update
                && PublishedCurriculum(project).at("stage") == "second",
            "the update that passes the stage is saved with the next stage, by " + name + ": " + passed.output);
        if (!saved) continue;
        Outcome const next = Run("train --resume --updates 1" + at);
        Check(next.code == 0 && Contains(next.output, "Curriculum stage 2/2 'second'")
                && ppokit::artifacts::ReadArtifactHeader(latest).updates == update + 1,
            "the next run trains the next stage, by " + name + ": " + next.output);
    }
}

/**
 * @brief A curriculum stage that changes the team between two rollouts, as the BlueDefense
 *        stages do: the environment starts a new episode and the team learner is told, whether
 *        the stage changes at an update (budget) or after an evaluation campaign (promotion).
 * @details The team_line environment refuses a step after a stage without a new episode, and
 * its learner refuses a decision that is not the one it observed unless the episode restarted:
 * either omission fails the run.
 */
void TeamCurriculumChangesTheTeam(fs::path const& root)
{
    // At an update: two agents, then one (the team shrinks), then three (it grows).
    fs::path const budgeted = MakeTeamProject(root / "team_budget_curriculum", 3);
    Json const budget{{"source", "updates"}, {"updates", 2}};
    WriteCurriculum(budgeted, Json::array({TeamStage("pair", 2, budget), TeamStage("solo", 1, budget),
        TeamStage("trio", 3, budget)}));
    Outcome const byBudget = Run("train --until-curriculum --fresh --project \"" + budgeted.string() + "\"");
    Check(byBudget.code == 0 && Contains(byBudget.output, "Active stage 'solo'")
            && Contains(byBudget.output, "Active stage 'trio'")
            && Contains(byBudget.output, "curriculum ended the training at update 6"),
        "a team trains across update-budget stages of other team sizes: " + byBudget.output);
    if (byBudget.code == 0)
    {
        // Episodes cut by a stage change count for none: every journaled episode is a whole one.
        ppokit::runtime::RunLog const log = ppokit::runtime::LoadRunLog(budgeted / "checkpoints" / "metrics.jsonl");
        Check(log.updates.size() == 6, "the journal has the six updates of the three stages");
    }

    // After a campaign: one agent, then three.
    fs::path const promoted = MakeTeamProject(root / "team_evaluation_curriculum", 3);
    Json const evaluation{{"source", "evaluation"}, {"suite", "line"}, {"threshold", 1.0}};
    WriteCurriculum(promoted, Json::array({TeamStage("solo", 1, evaluation), TeamStage("trio", 3, evaluation)}));
    std::string const at = " --project \"" + promoted.string() + "\"";
    Outcome const oneStage = Run("train --fresh --curriculum-stage solo --one-curriculum-stage" + at);
    Json const status = ReadJson(promoted / "checkpoints" / "curriculum-status.json");
    Check(oneStage.code == 0 && Contains(oneStage.output, "The selected curriculum stage passed at update 2")
            && status.at("stage") == "trio" && PublishedCurriculum(promoted).at("stage") == "trio",
        "a promotion by evaluation is published with its status: " + oneStage.output);
    Outcome const byEvaluation = Run("train --until-curriculum --fresh" + at);
    Check(byEvaluation.code == 0 && Contains(byEvaluation.output, "Promoted by independent evaluation")
            && Contains(byEvaluation.output, "update 4  episodes")
            && Contains(byEvaluation.output, "curriculum ended the training at update 4")
            && ReadJson(promoted / "checkpoints" / "curriculum-status.json").at("completed") == true,
        "a team goes on training after a promotion by evaluation changed its size: " + byEvaluation.output);
}

/**
 * @brief play and eval play the stage they are asked (--curriculum-stage NAME), whatever the
 *        stage the training run stands at; the other curriculum options stay training options.
 */
void PlayAndEvalAtAStage(fs::path const& root)
{
    fs::path const project = MakeTeamProject(root / "team_stage_selection", 3);
    Json const budget{{"source", "updates"}, {"updates", 1000}};
    // The last stage asks for more agents than the environment holds: it refuses it by name.
    WriteCurriculum(project, Json::array({TeamStage("solo", 1, budget), TeamStage("trio", 3, budget),
        TeamStage("crowd", 99, budget)}));
    std::string const at = " --project \"" + project.string() + "\"";
    Outcome const trained = Run("train --fresh --updates 2" + at);
    Check(trained.code == 0 && PublishedCurriculum(project).at("stage") == "solo",
        "the training run stands at its first stage: " + trained.output);
    Outcome const played = Run("play --episodes 1 --curriculum-stage trio" + at);
    Check(played.code == 0 && Contains(played.output, "Curriculum stage 'trio' selected")
            && Contains(played.output, "mean return over 1 episodes"),
        "play plays the stage it is asked: " + played.output);
    Outcome const evaluated = Run("eval --curriculum-stage trio" + at);
    Check((evaluated.code == 0 || evaluated.code == 3) && Contains(evaluated.output, "Curriculum stage 'trio' selected")
            && Contains(evaluated.output, "4 episodes"),
        "eval plays its campaign at the stage it is asked: " + evaluated.output);
    auto const reported = [&project] { return ReadJson(project / "checkpoints" / "evaluation_line.json"); };
    Json const stage = reported().value("curriculum", Json::object());
    Check(stage.value("name", "") == "trio" && stage.value("stage", 0) == 1,
        "the report says at which stage it was played");
    Outcome const unstaged = Run("eval" + at);
    Check(Contains(unstaged.output, "No curriculum stage applied") && !reported().contains("curriculum"),
        "and records none when none is applied: " + unstaged.output);
    Check(PublishedCurriculum(project).at("stage") == "solo", "playing a stage leaves the training run where it stands");
    Outcome const refused = Run("play --episodes 1 --curriculum-stage crowd" + at);
    Check(refused.code != 0 && Contains(refused.output, "crowd"),
        "the stage reaches the environment, which refuses a payload it cannot play: " + refused.output);
    Outcome const unknown = Run("eval --curriculum-stage nowhere" + at);
    Check(unknown.code == 2 && Contains(unknown.output, "unknown --curriculum-stage 'nowhere'"),
        "an unknown stage is refused by name: " + unknown.output);
    Outcome const trainingOption = Run("play --until-curriculum" + at);
    Check(trainingOption.code == 2 && Contains(trainingOption.output, "curriculum options apply only to train"),
        "the other curriculum options still apply only to train: " + trainingOption.output);
    // Without a curriculum the option has nothing to read.
    fs::path const plain = MakeTeamProject(root / "team_without_curriculum", 3);
    std::string const plainAt = " --project \"" + plain.string() + "\"";
    Check(Run("train --fresh --updates 2" + plainAt).code == 0, "a project without curriculum trains");
    Outcome const noCurriculum = Run("play --episodes 1 --curriculum-stage solo" + plainAt);
    Check(noCurriculum.code == 2 && Contains(noCurriculum.output, "needs a curriculum declared by project.json"),
        "without a declared curriculum the option is refused: " + noCurriculum.output);
}

/**
 * @brief The last evaluation completes the curriculum while training plays a rehearsal: the
 *        environments take the final stage before LATEST is published, and the BEST keeps the
 *        stage its campaign played, so that `eval --best` replays the score it recorded.
 *        The reach environment keeps its stage in its training state (stage-state.fixture),
 *        and its stage "near" ends every episode after 3 steps.
 */
void CompletionDuringARehearsal(fs::path const& root)
{
    fs::path const project = MakeProject(root / "completion-rehearsal", 100.0);
    if (!std::ofstream(project / "stage-state.fixture").put('1'))
        throw std::runtime_error("cannot enable the stage-state fixture");
    fs::create_directories(project / "eval");
    WriteJson(project / "eval" / "validation.json",
        Json{{"schema", "ppokit.eval/1"}, {"suite", "validation"}, {"seeds", {{"first", 1001}, {"count", 5}}},
            {"episodes", 4}, {"gates", {{"mean_length", ">= 0"}}}, {"during_training", {{"every_updates", 1}}},
            {"best", Json::array({{{"metric", "mean_length"}, {"prefer", "higher"}}})}});
    Json const evaluation{{"source", "evaluation"}, {"suite", "validation"}, {"metric", "mean_length"}, {"threshold", 0.0}};
    WriteJson(project / "curriculum.json",
        Json{{"schema", "ppokit.curriculum/1"}, {"id", "completion-rehearsal"}, {"block_updates", 10},
            {"stages", Json::array({{{"name", "near"}, {"promotion", evaluation}},
                           {{"name", "far"}, {"promotion", evaluation}, {"rehearsal_weights", {{"near", 1}, {"far", 1}}}}})}});
    Json manifest = ReadJson(project / "project.json");
    manifest["externalCurriculum"] = "curriculum.json";
    manifest["externalCurriculumProgress"] = "checkpoints/curriculum-status.json";
    WriteJson(project / "project.json", manifest);
    std::string const at = " --project \"" + project.string() + "\"";
    Outcome const trained = Run("train --updates 6 --fresh" + at);
    Check(trained.code == 0 && Contains(trained.output, "curriculum ended the training at update 2"),
        "the curriculum completes at the evaluation of update 2: " + trained.output);
    if (trained.code != 0) return;
    Json const state = PublishedState(project);
    Json const curriculum = Json::parse(state.at("curriculum").get<std::string>());
    Check(curriculum.at("completed") == true && curriculum.at("active_stage") == "far"
            && state.at("environment").get<std::string>().find(" far") != std::string::npos,
        "LATEST: the completed curriculum and the environment state name the same final stage: " + state.dump());

    Json const best = ReadJson(project / "checkpoints" / "best" / "validation.json");
    Check(best.contains("campaign_stage") && best.at("campaign_stage").at("name") == "far"
            && best.at("report").at("curriculum").at("name") == "far",
        "BEST: the manifest keeps the stage its campaign played: " + best.dump());
    if (!best.contains("campaign_stage")) return;
    double const recorded = best.at("report").at("metrics").at("mean_length").get<double>();
    fs::path const report = project / "checkpoints" / "evaluation_validation.json";
    Outcome const replayed = Run("eval --best --suite validation" + at);
    double const replayedLength = ReadJson(report).at("metrics").at("mean_length").get<double>();
    Check(replayed.code == 0 && replayedLength == recorded,
        "eval --best without an override replays the score its campaign recorded (" + std::to_string(replayedLength)
            + " vs " + std::to_string(recorded) + "): " + replayed.output);
    auto const previous = ppokit::artifacts::Sha256OfFile(report);
    fs::path const bestManifest = project / "checkpoints" / "best" / "validation.json";
    auto const bestDigest = ppokit::artifacts::Sha256OfFile(bestManifest);
    fs::path const separate = project / "stage check.json";
    std::string const output = " --report-file \"" + separate.string() + "\"";
    Outcome const checkStage = Run("eval --model LATEST --suite validation --curriculum-stage near" + output + at);
    Check((checkStage.code == 0 || checkStage.code == 3) && fs::is_regular_file(separate)
            && ReadJson(separate).at("curriculum").at("name") == "near"
            && ppokit::artifacts::Sha256OfFile(report) == previous
            && ppokit::artifacts::Sha256OfFile(bestManifest) == bestDigest,
        "an earlier stage has its own report, preserving evaluation and BEST: " + checkStage.output);
    Check(Run("eval" + output + at).code == 2 && Run("eval --suite validation --replay" + output + at).code == 2,
        "a separate report is for one suite without recording");
    Check(Run("eval --suite validation --report-file \"" + bestManifest.string() + "\"" + at).code == 2
            && ppokit::artifacts::Sha256OfFile(bestManifest) == bestDigest,
        "a separate report cannot replace an existing BEST manifest");
    Outcome const near = Run("eval --best --suite validation --curriculum-stage near" + at);
    Check(near.code == 0 && ReadJson(report).at("metrics").at("mean_length").get<double>() < recorded,
        "--curriculum-stage still overrides the BEST's stage (near ends its episodes early): " + near.output);
}

} // namespace run_tests
