// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief What a training leaves on disk: resume, fresh start, evaluations, failed updates, interrupted saves.
 */
#include "integration/ppokit_run/support.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <future>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "ppokit/artifacts/artifact.hpp"
#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/runtime/history.hpp"
#include "ppokit/runtime/run_log.hpp"
#include "ppokit/runtime/writer_lock.hpp"

namespace run_tests {

/**
 * @brief `--best` (or `--model BEST`) for a suite that keeps no BEST of its own loads the one
 *        BEST of the project and says whose it is; it is refused, with their names, when
 *        several suites have one, and "no BEST policy yet" is said only when there is none.
 */
void BestOfTheProjectForASuiteWithoutOne(fs::path const& root)
{
    fs::path const project = MakeProject(root / "best-of-the-project", 100.0);
    WriteSuite(project, "validation", ">= 0", 2);
    WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
    std::string const at = " --project \"" + project.string() + "\"";

    Outcome const none = Run("eval --best --suite smoke" + at);
    Check(none.code == 1 && Contains(none.output, "no BEST policy yet in ") && Contains(none.output, " for suite 'smoke'"),
        "before any BEST the refusal is the one the Studio knows: " + none.output);

    Outcome const trained = Run("train --updates 2 --fresh" + at);
    Check(trained.code == 0 && fs::exists(project / "checkpoints" / "best" / "validation.json"),
        "the training keeps the BEST of 'validation': " + trained.output);
    fs::path const report = project / "checkpoints" / "evaluation_smoke.json";
    for (char const* const selection : {"--best", "--model BEST"})
    {
        fs::remove(report);
        Outcome const evaluated = Run(std::string("eval ") + selection + " --suite smoke" + at);
        Check(evaluated.code == 0 && Contains(evaluated.output, "Model BEST of 'validation'  ")
                && Contains(evaluated.output, "BEST of 'validation': update 2.") && fs::exists(report)
                && ReadJson(report).at("policy_role") == "BEST" && ReadJson(report).at("update") == 2,
            std::string("eval ") + selection + " of a suite that keeps no BEST evaluates the BEST of the project and says whose: "
                + evaluated.output);
    }
    Outcome const both = Run("eval --best" + at);
    Check(both.code == 0 && Contains(both.output, "Model BEST  ") && Contains(both.output, "Model BEST of 'validation'  ")
            && fs::exists(project / "checkpoints" / "evaluation_validation.json"),
        "eval --best of every suite: its own BEST for the suite that keeps one, the same for the other: " + both.output);
    Outcome const played = Run("play --episodes 1 --best --suite smoke" + at);
    Check(played.code == 0 && Contains(played.output, "Model BEST of 'validation'  "),
        "play --best of such a suite plays the BEST of the project: " + played.output);

    // A second suite has a BEST (left by an earlier version of the project): nothing is guessed.
    WriteSuite(project, "other", ">= 0", 1000, {}, false);
    Json manifest = ReadJson(project / "checkpoints" / "best" / "validation.json");
    manifest["suite"] = "other";
    WriteJson(project / "checkpoints" / "best" / "other.json", manifest);
    Outcome const several = Run("eval --best --suite smoke" + at);
    Check(several.code == 1 && Contains(several.output, "suite 'smoke' keeps no BEST and several suites have one ('other', 'validation')")
            && !Contains(several.output, "no BEST policy yet"),
        "with several BESTs the refusal names the suites that have one: " + several.output);
    fs::remove(project / "checkpoints" / "best" / "other.json");
    fs::remove(project / "eval" / "other.json");

    // The suite that keeps the BEST has none yet: for it, there is really none.
    fs::path const unpromoted = MakeProject(root / "best-not-yet", 100.0);
    WriteSuite(unpromoted, "validation", ">= 2", 1);
    WriteSuite(unpromoted, "smoke", ">= 0", 1000, {}, false);
    std::string const there = " --project \"" + unpromoted.string() + "\"";
    Outcome const failedGate = Run("train --updates 1 --fresh" + there);
    Outcome const noBest = Run("eval --best --suite smoke" + there);
    Check(failedGate.code == 0 && noBest.code == 1 && Contains(noBest.output, "no BEST policy yet in ")
            && Contains(noBest.output, " for suite 'smoke'"),
        "no BEST policy yet is said when the project really has none: " + noBest.output);
}

/**
 * @brief A training that goes on with a BEST kept for another suite than the one that ranks it now is refused at
 *        its start, with the ways out: its first campaign that passes would end it.
 */
void BestOfAFormerSuiteIsSaidAtTheStart(fs::path const& root)
{
    fs::path const project = MakeProject(root / "renamed-suite", 100.0);
    std::string const at = " --project \"" + project.string() + "\"";
    fs::path const checkpoints = project / "checkpoints";
    auto const rename = [&project](std::string const& former, std::string const& next) {
        fs::remove(project / "eval" / (former + ".json"));
        WriteSuite(project, next, ">= 0", 1000);
    };
    auto const updates = [&checkpoints] { return ppokit::artifacts::ReadArtifactHeader(checkpoints / "latest.ppokit").updates; };
    WriteSuite(project, "validation", ">= 0", 1000);
    Outcome const former = Run("train --updates 1 --fresh" + at);
    Check(former.code == 0 && fs::exists(checkpoints / "best" / "validation.json"), "the former suite has a BEST: " + former.output);
    std::map<std::string, std::string> const before = Fingerprint(checkpoints);

    rename("validation", "final");
    Outcome const refused = Run("train --updates 2" + at);
    Check(refused.code == 1 && Contains(refused.output, "belong to suite 'validation', and 'final' ranks the BEST now")
            && Contains(refused.output, "give the suite its former name, or move that folder away")
            && Fingerprint(checkpoints) == before,
        "the suite that keeps the BEST is said before anything is trained: " + refused.output);
    // The ways out the message gives.
    rename("final", "validation");
    Outcome const renamed = Run("train --updates 1" + at);
    Check(renamed.code == 0 && updates() == 2, "the suite with its former name goes on: " + renamed.output);
    rename("validation", "final");
    fs::rename(checkpoints / "best", project / "former-best");
    Outcome const moved = Run("train --updates 1" + at);
    Check(moved.code == 0 && updates() == 3 && fs::exists(checkpoints / "best" / "final.json"),
        "once the former BEST is moved away the new suite keeps its own: " + moved.output);
    // A suite that ranks nothing leaves the BEST as it is; a run that starts again archives it.
    fs::remove(project / "eval" / "final.json");
    WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
    Outcome const unranked = Run("train --updates 1" + at);
    Check(unranked.code == 0 && updates() == 4 && fs::exists(checkpoints / "best" / "final.json"),
        "without a suite that ranks the BEST the training goes on: " + unranked.output);
    rename("smoke", "third");
    Outcome const fresh = Run("train --updates 1 --fresh" + at);
    Check(fresh.code == 0 && updates() == 1 && fs::exists(checkpoints / "best" / "third.json"),
        "a run that starts again archives the former BEST: " + fresh.output);
}

/**
 * @brief A fresh run that is refused leaves the former run where it was: checkpoint, policy,
 *        BEST, journal and manifest, byte for byte, and no archive. Only a fresh run that
 *        starts archives the former one.
 */
void RefusedFreshRunKeepsTheFormerRun(fs::path const& root)
{
    fs::path const project = MakeProject(root / "refused-fresh", 100.0);
    std::string const at = " --project \"" + project.string() + "\"";
    WriteSuite(project, "campaign", ">= 0", 2);
    Json const plan = Json::array({{{"name", "only"}, {"payload", Json::object()},
        {"promotion", {{"source", "updates"}, {"updates", 100}}}}});
    WriteCurriculum(project, plan);
    Outcome const former = Run("train --updates 2 --fresh" + at);
    fs::path const checkpoints = project / "checkpoints";
    Check(former.code == 0 && fs::exists(checkpoints / "latest.ppokit") && fs::exists(checkpoints / "policy.ppokit")
            && fs::exists(checkpoints / "best" / "campaign.json") && fs::exists(checkpoints / "metrics.jsonl")
            && fs::exists(checkpoints / "generation.json"),
        "the former run has a checkpoint, a policy, a BEST, a journal and a manifest: " + former.output);
    std::map<std::string, std::string> const before = Fingerprint(checkpoints);

    auto const refused = [&](std::string const& arguments, std::string const& expected, std::string const& what) {
        Outcome const outcome = Run("train --fresh --updates 1 " + arguments + at);
        Check(outcome.code != 0 && Contains(outcome.output, expected), what + " is refused: " + outcome.output);
        Check(Fingerprint(checkpoints) == before && Archives(project).empty()
                && !Contains(outcome.output, "The former run is archived"),
            what + ": the former run is where it was, byte for byte, and nothing is archived");
    };

    // The curriculum file cannot be read as a plan.
    WriteJson(project / "curriculum.json", Json{{"schema", "ppokit.curriculum/1"}, {"id", "broken"}});
    refused("", "stages", "a curriculum without stages");
    // A stage that no evaluation of the project could ever pass, or whose rule is misspelt.
    WriteCurriculum(project, Json::array({{{"name", "only"},
        {"promotion", {{"source", "evaluation"}, {"suite", "campain"}, {"threshold", 1.0}}}}}));
    refused("", "stage 'only' waits for the evaluation suite 'campain'", "an evaluation suite the project does not have");
    WriteCurriculum(project, Json::array({{{"name", "only"},
        {"promotion", {{"source", "evaluation"}, {"suite", "campaign"}, {"metric", "reached.rat"}, {"threshold", 1.0}}}}}));
    refused("", "stage 'only': unknown metric 'reached.rat' (available: mean_return, ", "a metric that no evaluation measures");
    for (auto const& [metric, reason] : std::map<std::string, std::string>{
             {"reachd", "is absent from task.json"}, {"distance", "must be a task flag"}})
    {
        WriteCurriculum(project, Json::array({{{"name", "only"},
            {"promotion", {{"source", "episode"}, {"metric", metric}, {"window", 2}, {"threshold", 0.5}}}}}));
        refused("", "stage 'only': episode metric '" + metric + "' " + reason, "the episode metric '" + metric + "'");
    }
    WriteCurriculum(project, Json::array({{{"name", "only"},
        {"promotion", {{"source", "updates"}, {"updates", 100}, {"treshold", 1.0}}}}}));
    refused("", "stage 'only'.promotion.treshold: unknown key", "a misspelt promotion rule");
    WriteCurriculum(project, plan);
    // A stage that the plan does not have.
    refused("--curriculum-stage nowhere", "unknown --curriculum-stage 'nowhere'", "an unknown stage");
    refused("--curriculum-last-stage nowhere", "unknown --curriculum-last-stage 'nowhere'", "an unknown last stage");
    // The environment refuses to be created.
    std::ofstream(project / "refuse-creation.fixture").put('1');
    refused("", "refuses to start", "an environment that cannot be created");
    fs::remove(project / "refuse-creation.fixture");
    // An option that the configuration cannot honour.
    SwitchCurriculum(project, false);
    for (std::string const option : {"--until-curriculum", "--curriculum-stage only", "--one-curriculum-stage", "--curriculum-last-stage only",
             "--curriculum-threshold 0.5", "--curriculum-hostile-zones", "--curriculum-no-hostile-zones", "--curriculum-objective-layout l"})
        refused(option, option.substr(0, option.find(' ')) + " requires a curriculum that is declared and switched on, or --curriculum FILE",
            option + " without a running curriculum");
    SwitchCurriculum(project, true);
    // An observer block that cannot be built.
    Json const network = ReadJson(project / "network.json");
    Json withoutLibrary = network;
    withoutLibrary["components"] = Json::array({(project / "missing_components").string()});
    WriteJson(project / "network.json", withoutLibrary);
    Outcome const observers = Run("train --fresh --updates 1" + at);
    Check(observers.code != 0 && Fingerprint(checkpoints) == before && Archives(project).empty(),
        "observers that cannot be built are refused and leave the former run in place: " + observers.output);
    WriteJson(project / "network.json", network);

    // The former run is still a coherent publication: it resumes as if nothing had been tried.
    Outcome const resumed = Run("train --updates 1" + at);
    Check(resumed.code == 0 && Contains(resumed.output, "Resuming from") && Contains(resumed.output, "at update 2")
            && ppokit::artifacts::ReadArtifactHeader(checkpoints / "latest.ppokit").updates == 3
            && Archives(project).empty(),
        "after the refusals the former run resumes from its own update: " + resumed.output);

    // A fresh run that starts takes its place, and the archive holds the former run complete.
    std::map<std::string, std::string> const formerRun = Fingerprint(checkpoints);
    Outcome const fresh = Run("train --fresh --updates 1" + at);
    std::vector<fs::path> const archives = Archives(project);
    Check(fresh.code == 0 && Contains(fresh.output, "The former run is archived in") && archives.size() == 1
            && ppokit::artifacts::ReadArtifactHeader(checkpoints / "latest.ppokit").updates == 1,
        "a fresh run that starts archives the former one: " + fresh.output);
    if (archives.size() == 1)
    {
        std::map<std::string, std::string> const archived = Fingerprint(archives.front());
        bool complete = true;
        for (char const* file : {"latest.ppokit", "policy.ppokit", "metrics.jsonl", "generation.json", "best/campaign.json"})
        {
            complete = complete && archived.count(file) != 0 && archived.at(file) == formerRun.at(file);
        }
        Check(complete, "the archive holds the former checkpoint, policy, journal, manifest and BEST, byte for byte");
    }
}

/** @brief A curriculum completed by an evaluation stops at that update and publishes its state. */
void CampaignEndsTraining(fs::path const& root)
{
    auto const project = MakeProject(root / "campaign-curriculum", 100.0);
    WriteSuite(project, "first", ">= 0", 2);
    WriteSuite(project, "second", ">= 0", 2, {}, false);
    WriteCurriculum(project, Json::array({{{"name", "evaluated"}, {"payload", Json::object()},
        {"promotion", {{"source", "evaluation"}, {"suite", "first"},
            {"metric", "reached.rate"}, {"threshold", 0.0}}}}}));
    auto const finished = Run("train --updates 10 --fresh --project \"" + project.string() + "\"");
    Check(finished.code == 0 && Contains(finished.output, "curriculum ended the training at update 2")
            && Contains(finished.output, "evaluation 'first' at update 2")
            && Contains(finished.output, "evaluation 'second' at update 2")
            && !Contains(finished.output, "update 3/"),
        "a campaign ends training without another rollout, even if a later campaign returns false: " + finished.output);
    auto const checkpoints = project / "checkpoints";
    auto const generation = ReadJson(checkpoints / "generation.json");
    auto const state = generation.at("state").get<std::string>();
    Check(generation.at("update") == 2 && Contains(state, "ppokit.curriculum-state/2")
            && Contains(state, "\\\"completed\\\":true")
            && ReadJson(checkpoints / "environment_state/2.json").at("state") == state,
        "the completed campaign's curriculum state is published at the same update");
    Check(ppokit::artifacts::ReadArtifactHeader(checkpoints / "latest.ppokit").updates == 2
            && ppokit::artifacts::Sha256OfFile(checkpoints / "latest.ppokit") == generation.at("training_sha256")
            && ppokit::artifacts::Sha256OfFile(checkpoints / "policy.ppokit") == generation.at("policy_sha256"),
        "the published generation retains both complete artifacts at update 2");
    auto const first = ReadJson(checkpoints / "best/first.json");
    Check(first.at("sha256") == generation.at("policy_sha256")
            && first.at("training_sha256") == generation.at("training_sha256")
            && first.at("environment_state") != generation.at("state"),
        "the BEST retains the original evaluation context, the actor bytes and the training checkpoint of its update");
    Check(ppokit::artifacts::Sha256OfFile(checkpoints / "best/policy.ppokit") == generation.at("policy_sha256")
            && ppokit::artifacts::Sha256OfFile(checkpoints / "best/training.ppokit") == generation.at("training_sha256"),
        "the BEST files hold the published policy and training checkpoint under their fixed names");
    Check(!fs::exists(checkpoints / "best/second.json"), "a suite that does not declare \"best\" keeps none");
}

/** @brief Campaigns during training, the BEST, --until-passed, eval of the suites and play --best. */
void Evaluations(fs::path const& root)
{
    fs::path const project = MakeProject(root / "evaluated", 100.0);
    std::string const at = " --project \"" + project.string() + "\"";
    WriteSuite(project, "campaign", ">= 0", 2);

    Outcome const trained = Run("train --updates 4 --fresh" + at);
    Check(trained.code == 0 && Contains(trained.output, "evaluation 'campaign' at update 2: 6 episodes, passed")
            && Contains(trained.output, "evaluation 'campaign' at update 4"),
        "campaigns run every 2 updates and after the last one: " + trained.output);
    // What a newcomer reads: one line about the run, and after "Done." the lines to copy next.
    // The project is named as it was given, between quotes when it is not a plain path.
    std::string const given = project.string().find_first_of(" \\:~()&") == std::string::npos
        ? project.string() : "\"" + project.string() + "\"";
    std::string const next = "\nNext:\n  evaluate it:  ppokit-run eval --project " + given
                             + "\n  play it:      ppokit-run play --project " + given + "\n";
    Check(Contains(trained.output, "Training environment seed ") && Contains(trained.output, ", checkpoint every 10.\n")
            && !Contains(trained.output, "budget "),
        "the line about the run says nothing of how its updates are counted: " + trained.output);
    Check(trained.output.size() > next.size()
            && trained.output.compare(trained.output.size() - next.size(), next.size(), next) == 0,
        "a finished training ends with the lines that evaluate and play it: " + trained.output);
    ppokit::runtime::RunLog const log = ppokit::runtime::LoadRunLog(project / "checkpoints" / "metrics.jsonl");
    Check(log.evaluations.size() == 2 && log.evaluations[0].update == 2 && log.evaluations[0].promoted
            && log.evaluations[0].episodes == 6,
        "the journal records the campaigns, the first one becoming the BEST");
    bool aggregates = false;
    for (auto const& [name, value] : log.evaluations[0].metrics)
    {
        aggregates = aggregates || (name == "distance.mean" && value >= 0.0);
    }
    Check(aggregates, "the campaign reports the aggregates of the episode metrics");
    Json const best = ReadJson(project / "checkpoints" / "best" / "campaign.json");
    Check(best.at("report").at("policy_sha256") == best.at("sha256"),
        "the training campaign reports the digest of the actor promoted to BEST");
    Check(best.at("suite") == "campaign" && fs::exists(project / "checkpoints" / "best" / best.at("policy").get<std::string>()),
        "the BEST manifest names a policy kept beside it");
    fs::path const bestTraining = project / "checkpoints" / "best" / best.at("training").get<std::string>();
    Check(ppokit::artifacts::Sha256OfFile(bestTraining) == best.at("training_sha256")
            && ppokit::artifacts::ReadArtifactHeader(bestTraining).kind == ppokit::artifacts::ArtifactKind::Training
            && ppokit::artifacts::ReadArtifactHeader(bestTraining).updates == best.at("update"),
        "the BEST keeps the training checkpoint of its update: networks and optimizers");

    Outcome const goal = Run("train --updates 6 --until-passed campaign" + at);
    Check(goal.code == 0 && Contains(goal.output, "Suite 'campaign' passed at update 6"),
        "--until-passed ends the training at the first passing campaign: " + goal.output);
    Check(Contains(goal.output, ", checkpoint saved." + next),
        "a training that passed its suite says what to do next: " + goal.output);

    WriteSuite(project, "unreachable", ">= 0", 1, ">= 2", false);
    Outcome const unreached = Run("train --updates 1 --until-passed unreachable" + at);
    Check(unreached.code == 3 && Contains(unreached.output, "goal not reached") && !Contains(unreached.output, "Next:"),
        "a campaign that passes its gates but not its goal does not end the training: " + unreached.output);
    fs::remove(project / "eval" / "unreachable.json");
    {
        // A suite kept for the final check (it does not run during training) is the one to evaluate on.
        WriteSuite(project, "final", ">= 0", 1, {}, false);
        Json final = ReadJson(project / "eval" / "final.json");
        final.erase("during_training");
        WriteJson(project / "eval" / "final.json", final);
        Outcome const confirmed = Run("train --updates 1" + at);
        Check(confirmed.code == 0
                && Contains(confirmed.output, "\nNext:\n  evaluate it:  ppokit-run eval --project " + given + " --suite final\n"),
            "the suite of the final check is the one the next line evaluates on: " + confirmed.output);
        Outcome const checked = Run("eval --suite final" + at);
        Check(checked.code == 0, "that line works as printed: " + checked.output);
        fs::remove(project / "eval" / "final.json");
        fs::remove(project / "checkpoints" / "evaluation_final.json");
    }

    Outcome const budget = Run("train --updates 100000000 --max-seconds 1 --evaluate-every 1000000" + at);
    Check(budget.code == 0 && Contains(budget.output, "Time budget of 1 s spent")
            && Contains(budget.output, "evaluation 'campaign'"),
        "--max-seconds ends the training like a last update, campaigns included: "
            + budget.output.substr(budget.output.size() > 400 ? budget.output.size() - 400 : 0));

    WriteSuite(project, "impossible", ">= 2", 1, {}, false);
    Outcome const never = Run("train --updates 1 --until-passed impossible" + at);
    Check(never.code == 3 && Contains(never.output, "did not pass"), "a goal never reached exits with 3: " + never.output);

    Outcome const evaluated = Run("eval --suite campaign" + at);
    Check(evaluated.code == 0 && fs::exists(project / "checkpoints" / "evaluation_campaign.json"),
        "eval runs a suite and writes its report: " + evaluated.output);
    {
        // The model, in the two lines the Studio reads; no path of a library, and no label without a value.
        std::size_t const model = evaluated.output.find("Model LATEST  ");
        std::size_t const digest = evaluated.output.find("\nSHA-256 ", model == std::string::npos ? 0 : model);
        std::size_t const end = digest == std::string::npos ? digest : evaluated.output.find('\n', digest + 1);
        std::string const line = end == std::string::npos ? std::string() : evaluated.output.substr(digest + 1, end - digest - 1);
        Check(model != std::string::npos && !line.empty() && Contains(line, "  update ") && line.back() != ' '
                && evaluated.output.find('\n', model) == digest
                && !Contains(evaluated.output, "\nEnvironment ") && !Contains(evaluated.output, "\nNetwork "),
            "eval names the model in two lines: " + evaluated.output);
    }
    Outcome const failed = Run("eval --suite impossible" + at);
    Check(failed.code == 3 && Contains(failed.output, "not passed"), "eval exits with 3 when a gate fails");
    Outcome const unknown = Run("eval --suite nothing" + at);
    Check(unknown.code == 2 && Contains(unknown.output, "no evaluation suite 'nothing'") && Contains(unknown.output, "Available: "),
        "an unknown suite is a usage error that names the others: " + unknown.output);

    Outcome const best_played = Run("play --episodes 1 --best --suite campaign" + at);
    Check(best_played.code == 0 && Contains(best_played.output, "BEST of 'campaign'"),
        "play --best plays the BEST policy: " + best_played.output);

    // Selecting an actor must not silently expand the declared evaluation campaign.
    auto manifest = ReadJson(project / "project.json");
    manifest["program"]["evaluate"].push_back("--suite");
    manifest["program"]["evaluate"].push_back("campaign");
    manifest["program"]["inference"].push_back("--suite");
    manifest["program"]["inference"].push_back("campaign");
    WriteJson(project / "project.json", manifest);
    auto const unwantedReport = project / "checkpoints" / "evaluation_impossible.json";
    for (std::string const arguments : {"eval", "eval --model LATEST", "eval --policy checkpoints/policy.ppokit",
            "eval --best"})
    {
        fs::remove(unwantedReport);
        auto const result = Run(arguments + at);
        Check(result.code == 0 && !fs::exists(unwantedReport),
            arguments + " retains the project's evaluation suite: " + result.output);
    }
    auto const explicitSuite = Run("eval --model LATEST --suite impossible" + at);
    Check(explicitSuite.code == 3 && fs::exists(unwantedReport),
        "an explicit suite overrides the manifest independently of the policy");
    auto const declaredBest = Run("play --episodes 1 --best" + at);
    Check(declaredBest.code == 0 && Contains(declaredBest.output, "BEST of 'campaign'"),
        "explicit BEST uses the declared inference suite: " + declaredBest.output);

    // Without a selection, inference plays the BEST the project has; an explicit one is kept.
    auto const preferred = Run("play --episodes 1" + at);
    Check(preferred.code == 0 && Contains(preferred.output, "Model BEST"),
        "play without a selection plays the BEST: " + preferred.output);
    auto const latest = Run("play --episodes 1 --model LATEST" + at);
    Check(latest.code == 0 && Contains(latest.output, "Model LATEST"),
        "play --model LATEST still plays the latest policy: " + latest.output);
    auto const evaluatedLatest = Run("eval" + at);
    Check(evaluatedLatest.code == 0 && Contains(evaluatedLatest.output, "Model LATEST"),
        "eval without a selection keeps evaluating the latest policy: " + evaluatedLatest.output);

    // A project keeps one BEST: a second suite that ranks it is refused before anything runs.
    WriteSuite(project, "rival", ">= 0", 1);
    auto const rival = Run("play --episodes 1" + at);
    Check(rival.code != 0 && Contains(rival.output, "both declare \"best\""),
        "two suites that rank the BEST are refused: " + rival.output);
    fs::remove(project / "eval" / "rival.json");
}

/**
 * @brief --evaluate-every sets the rhythm of the suites that run during training: it is refused when the project has
 *        none, before anything of the former run moves. More updates than the run makes ask for no evaluation: that is
 *        accepted, and a sweep relies on it.
 */
void EvaluateEveryNeedsASuiteDuringTraining(fs::path const& root)
{
    fs::path const project = MakeProject(root / "evaluate-every", 100.0);
    std::string const at = " --project \"" + project.string() + "\"";
    fs::path const checkpoints = project / "checkpoints";
    WriteSuite(project, "final", ">= 0", 1);
    Json const during = ReadJson(project / "eval" / "final.json");
    Json suite = during;
    suite.erase("during_training");
    WriteJson(project / "eval" / "final.json", suite);

    Outcome const without = Run("train --fresh --updates 2 --evaluate-every 3" + at);
    Check(without.code == 0 && !Contains(without.output, "--evaluate-every"),
        "a number the training never reaches asks for nothing: " + without.output);
    std::map<std::string, std::string> const before = Fingerprint(checkpoints);
    for (std::string const arguments : {"--fresh --updates 2", "--resume --until-update 4", "--resume --until-update 2"})
    {
        Outcome const refused = Run("train --evaluate-every 2 " + arguments + at);
        Check(refused.code == 2 && Contains(refused.output, "--evaluate-every requires a suite that runs during training: give one of ")
                && Contains(refused.output, "\"during_training\": {\"every_updates\": N}") && Fingerprint(checkpoints) == before,
            "no evaluation can follow that rhythm, train " + arguments + ": " + refused.output);
    }
    WriteJson(project / "eval" / "final.json", during);
    Outcome const followed = Run("train --resume --updates 3 --evaluate-every 2" + at);
    ppokit::runtime::RunLog const log = ppokit::runtime::LoadRunLog(project / "checkpoints" / "metrics.jsonl");
    Check(followed.code == 0 && log.evaluations.size() == 2 && log.evaluations[0].update == 4 && log.evaluations[1].update == 5,
        "a suite that runs during training follows it: " + followed.output);
}

namespace {

/** @brief The environment states saved with the run, by update: their texts (episodes trained). */
std::map<std::uint64_t, std::uint64_t> SavedStates(fs::path const& project)
{
    std::map<std::uint64_t, std::uint64_t> states;
    fs::path const folder = project / "checkpoints" / "environment_state";
    if (!fs::exists(folder))
    {
        return states;
    }
    for (fs::directory_entry const& entry : fs::directory_iterator(folder))
    {
        Json const state = ReadJson(entry.path());
        std::string environment = state.at("state").get<std::string>();
        Json const envelope = Json::parse(environment, nullptr, false);
        if (envelope.is_object() && envelope.value("schema", std::string{}) == "ppokit.run-training-state/1")
            environment = envelope.at("environment").get<std::string>();
        states[state.at("update").get<std::uint64_t>()] = std::stoull(environment);
    }
    return states;
}

} // namespace

/**
 * @brief The environment's training state follows the run (audit P0-03, P1-02): saved with
 *        each checkpoint, restored on resume, empty for a fresh run whose predecessor is
 *        archived, never mixed with the state of another checkpoint.
 */
void ConcurrentWriters(fs::path const& root)
{
    auto const first = MakeProject(root / "writer-a", 100.0);
    auto const other = MakeProject(root / "writer-b", 100.0);
    for (auto const& project : {first, other})
    {
        auto manifest = ReadJson(project / "project.json");
        manifest["checkpoints"] = {{"training", "../shared/latest.ppokit"},
            {"training_policy", "../shared/./policy.ppokit"}, {"policy", "deployed/eval.ppokit"}};
        WriteJson(project / "project.json", manifest);
        fs::create_directories(project / "deployed");
        std::ofstream(project / "deployed/eval.ppokit") << "protected";
    }
    auto const args = " --project \"" + first.string() + "\"";
    ppokit::ipc::Supervisor supervisor;
    auto owner = std::async(std::launch::async, [&] { return Run("train --fresh --updates 100000 --max-seconds 15 --control "
        + supervisor.Endpoint() + args); });
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!fs::exists(first / "checkpoints/metrics.jsonl") && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    Check(Contains(Run("train --fresh --updates 1" + args).output, "writer lock"), "same project already owned");
    Check(Contains(Run("train --fresh --updates 1 --project \"" + other.string() + "\"").output, "writer lock"),
        "two project roots cannot overwrite shared model paths");
    Check(PollUntil(supervisor, [&] { return supervisor.Connected(); }), "the training handshake completes");
    Check(supervisor.SetRewards({17, {{0, -2.0}}}), "queue a reward edit");
    std::optional<ppokit::runtime::WeightAnswer> answer;
    Check(PollUntil(supervisor, [&] { answer = supervisor.TakeAnswer(); return answer.has_value(); })
        && answer->id == 17 && answer->applied, "the learner confirms the edit at an update boundary");
    supervisor.Request(ppokit::ipc::Command::Stop);
    Check(PollUntil(supervisor, [&] { return owner.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }),
        "cooperative training stop finishes within its deadline");
    Check(owner.get().code == 0, "owner stops cleanly after refused competing writers");
    auto const stoppedAt = ReadJson(first / "checkpoints/generation.json").at("update").get<std::uint64_t>();
    Check(stoppedAt > 0 && ppokit::artifacts::ReadArtifactHeader(root / "shared/latest.ppokit").updates == stoppedAt,
        "a Stop arriving during collection publishes the completed update");

    for (auto const& project : {first, other})
    {
        std::string reference;
        std::ifstream(project / "deployed/eval.ppokit") >> reference;
        Check(reference == "protected", "fresh does not archive or overwrite deployed evaluation weights");
    }
}

void RunState(fs::path const& root)
{
    fs::path const project = MakeProject(root / "run_state", 100.0);
    std::string const at = " --project \"" + project.string() + "\"";
    WriteSuite(project, "campaign", ">= 0", 2);

    Check(Run("train --updates 3 --fresh" + at).code == 0, "a first run trains");
    auto const manifestPath = project / "checkpoints/best/campaign.json";
    auto const promotedBest = ReadJson(manifestPath);
    // A later promotion replaces the BEST files: keep this BEST whole to put it back below.
    auto const keptBest = project / "kept_best";
    fs::copy(project / "checkpoints/best", keptBest);
    auto const first = SavedStates(project);
    Check(first.size() == 1 && first.count(3) == 1 && first.at(3) > 0,
        "the environment state of the checkpoint's update is saved beside it, and only it");

    // An interruption between the state of a later save and its checkpoint leaves a state ahead.
    fs::copy_file(project / "checkpoints" / "environment_state" / "3.json",
        project / "checkpoints" / "environment_state" / "4.json");
    Json ahead = ReadJson(project / "checkpoints" / "environment_state" / "4.json");
    ahead["update"] = 4;
    ahead["state"] = "1000000";
    WriteJson(project / "checkpoints" / "environment_state" / "4.json", ahead);
    Outcome const resumed = Run("train --resume --updates 1" + at);
    auto const second = SavedStates(project);
    Check(resumed.code == 0 && second.size() == 1 && second.count(4) == 1 && second.at(4) > first.at(3)
            && second.at(4) < 1000000,
        "a resumed run continues the state of its own checkpoint's update: " + resumed.output);

    // Preserve an older BEST while the current checkpoint advances. A different state is opt-in.
    fs::remove_all(project / "checkpoints/best");
    fs::copy(keptBest, project / "checkpoints/best");
    Check(promotedBest.at("update").get<unsigned>() < 4, "the selected BEST predates latest");
    auto const reportPath = project / "checkpoints/evaluation_campaign.json";
    Check(Run("eval --best --suite campaign" + at).code == 0, "evaluate an older generation");
    auto report = ReadJson(reportPath);
    Check(report.at("policy_sha256") == promotedBest.at("sha256") && report.at("update") == promotedBest.at("update")
            && report.at("environment_state") == promotedBest.at("environment_state")
            && report.at("reward_weights") == promotedBest.at("reward_weights")
            && report.at("evaluation_suite_sha256").get<std::string>().size() == 64, "BEST carries its own state and digest");
    auto const overridePath = project / "override.json";
    WriteJson(overridePath, Json{{"state", "17"}});
    Check(Run("eval --best --suite campaign --environment-state \"" + overridePath.string() + "\"" + at).code == 0,
        "evaluate a BEST at another explicit difficulty");
    report = ReadJson(reportPath);
    Check(report.at("context_source") == "explicit" && report.at("environment_state") == "17"
            && report.at("policy_sha256") == promotedBest.at("sha256"), "override changes only the evaluation state");
    Outcome const fresh = Run("train --updates 1 --fresh" + at);
    auto const third = SavedStates(project);
    std::vector<fs::path> const archives = Archives(project);
    Check(fresh.code == 0 && Contains(fresh.output, "The former run is archived in") && archives.size() == 1,
        "a fresh run archives the former one: " + fresh.output);
    Check(third.size() == 1 && third.count(1) == 1 && third.at(1) < second.at(4),
        "a fresh run starts its environment state afresh");
    if (archives.size() == 1)
    {
        fs::path const archive = archives.front();
        Check(fs::exists(archive / "latest.ppokit") && fs::exists(archive / "policy.ppokit")
                && fs::exists(archive / "metrics.jsonl") && fs::exists(archive / "environment_state" / "4.json")
                && fs::exists(archive / "best" / "campaign.json"),
            "the archive keeps the former checkpoint, policy, journal, environment state and BEST");
        Check(ppokit::artifacts::ReadArtifactHeader(archive / "latest.ppokit").updates == 4,
            "the archived checkpoint is the former run's, untouched");
    }
    Json const best = ReadJson(project / "checkpoints" / "best" / "campaign.json");
    Check(best.at("update") == 1, "the BEST of the fresh run is its own, not the former run's");

    auto const generation = ReadJson(project / "checkpoints/generation.json");
    Check(generation.at("schema") == "ppokit.generation/2", "new publications include their reward coefficients");
    // The journal can be unavailable when an operator moves the complete generation for evaluation.
    fs::remove(project / "checkpoints/metrics.jsonl");
    auto const evaluation = Run("eval --suite campaign --policy checkpoints/latest.ppokit" + at);
    Check(evaluation.code == 0, "the actor in the current training checkpoint can be evaluated: " + evaluation.output);
    report = ReadJson(reportPath);
    Check(report.at("policy_sha256") == generation.at("training_sha256")
            && report.at("environment_state") == generation.at("state") && report.at("context_source") == "checkpoint",
        "the report identifies the selected training file and uses its published environment state");

    Check(report.at("reward_weights") == generation.at("reward_weights"),
        "evaluation uses the reward weights published with the loaded actor");
    auto damaged = generation;
    damaged.erase("reward_weights");
    WriteJson(project / "checkpoints/generation.json", damaged);
    Check(Run("train --resume --updates 1" + at).code != 0, "a native generation with missing weights is refused");
    WriteText(project / "checkpoints/generation.json", "{ cut");
    Outcome const cut = Run("train --resume --updates 1" + at);
    Check(cut.code != 0 && Contains(cut.output, "generation.json is damaged") && !Contains(cut.output, "parse_error"),
        "a damaged generation is named, with what to do: " + cut.output);
    WriteJson(project / "checkpoints/generation.json", generation);

    // A checkpoint and states of different runs are refused, not mixed.
    fs::rename(project / "checkpoints" / "environment_state" / "1.json",
        project / "checkpoints" / "environment_state" / "7.json");
    Json other = ReadJson(project / "checkpoints" / "environment_state" / "7.json");
    other["update"] = 7;
    WriteJson(project / "checkpoints" / "environment_state" / "7.json", other);
    Outcome const mixed = Run("train --updates 1" + at);
    Check(mixed.code != 0 && Contains(mixed.output, "no environment state of update 1"),
        "a checkpoint whose update has no saved state is not resumed: " + mixed.output);

    for (std::string const command : {"play", "eval"})
    {
        for (std::string const file : {"policy.ppokit", "latest.ppokit"})
        {
            Outcome const mixedAlias = Run(command + " --policy checkpoints/../checkpoints/" + file + at);
            Check(mixedAlias.code == 1 && Contains(mixedAlias.output, "no environment state of update"),
                command + " checks the generation of " + file + ": " + mixedAlias.output);
        }
    }

    // A checkpoint of an earlier ppokit-run, saved without any state or generation manifest.
    fs::remove(project / "checkpoints/generation.json");
    fs::remove_all(project / "checkpoints" / "environment_state");
    Outcome const former = Run("train --updates 1" + at);
    Check(former.code == 0 && Contains(former.output, "No environment state saved with this checkpoint")
            && SavedStates(project).count(2) == 1,
        "a checkpoint saved without a state resumes, and its next save has one: " + former.output);

    // Before the runner envelope, the single environment owned every key in the published text.
    for (auto const* name : {"generation.json", "environment_state/2.json"})
    {
        auto const file = project / "checkpoints" / name;
        auto record = ReadJson(file);
        record["state"] = R"({"competition":"season-1"})";
        WriteJson(file, record);
    }
    Outcome const legacy = Run("train --resume --updates 1" + at);
    Check(legacy.code == 0 && SavedStates(project).count(3) == 1,
        "an opaque environment state can name a competition without enabling self-play: " + legacy.output);
}

/**
 * @brief A fresh run archives the BEST and what earlier stores left beside it, once, even after
 *        overlapping suites were renamed or removed.
 * @details Earlier ppokit-run versions kept one BEST per suite, each policy named by its content:
 *          such manifests and generations may still be in best/ next to the fixed-name BEST.
 */
void FreshAfterSuiteEdits(fs::path const& root)
{
    auto const project = MakeProject(root / "fresh_suites", 100.0);
    auto const command = "train --fresh --updates 1 --project \"" + project.string() + "\"";
    WriteSuite(project, "approach", ">= 0", 1);
    WriteSuite(project, "approach_wind", ">= 0", 1, {}, false);
    Check(Run(command).code == 0, "train the project, the suite 'approach' ranking its BEST");
    auto const best = project / "checkpoints/best";
    Json const current = ReadJson(best / "approach.json");
    Check(current.at("policy") == "policy.ppokit" && current.at("training") == "training.ppokit",
        "the BEST is kept under its fixed names");
    // Stores of two other suites as an earlier version left them: a generation named by its
    // content for a suite that still exists, one with a historical extension for a removed suite.
    auto const formerStore = [&](std::string const& suite, std::string const& policyName) {
        fs::copy_file(best / "policy.ppokit", best / policyName);
        Json manifest = current;
        manifest["suite"] = suite;
        manifest["policy"] = policyName;
        manifest.erase("training");
        manifest.erase("training_sha256");
        WriteJson(best / (suite + ".json"), manifest);
        return manifest;
    };
    std::string const digits = current.at("sha256").get<std::string>().substr(0, 16);
    formerStore("approach_wind", "approach_wind_1_" + digits + ".ppokit");
    Json const retired = formerStore("retired", "retired_1_" + digits + ".policy");
    // An older generation of the removed suite, and a file that only looks like one (no digest).
    std::string const olderGeneration = "retired_0_" + digits + ".policy";
    fs::copy_file(best / "policy.ppokit", best / olderGeneration);
    fs::copy_file(best / "policy.ppokit", best / "retired_0.policy");
    // Older, externally managed gate winners and unrelated files share the parent directory.
    fs::create_directories(best / "2v2");
    WriteJson(best / "2v2/champion.json", Json{{"owner", "native"}});
    std::ofstream(best / "approach_notes.txt") << "operator notes";
    std::ofstream(best / "approach_1.txt") << "operator notes from update 1";
    WriteJson(best / "operator.json", Json{{"owner", "operator"}});
    auto const fresh = Run(command);
    auto const archives = Archives(project);
    Check(fresh.code == 0 && archives.size() == 1,
        "fresh start succeeds with two suite names sharing a prefix: " + fresh.output);
    if (archives.size() != 1) return;
    auto const archived = archives.front() / "best";
    for (auto const* suite : {"approach", "approach_wind", "retired"})
    {
        auto const manifest = ReadJson(archived / (std::string(suite) + ".json"));
        Check(fs::is_regular_file(archived / manifest.at("policy").get<std::string>()),
            "each former BEST is archived with the exact file its manifest names");
    }
    Check(fs::is_regular_file(archived / "training.ppokit"), "the training checkpoint of the BEST is archived with it");
    Check(fs::is_regular_file(archived / olderGeneration), "older generations retain their historical extension");
    Check(ReadJson(archived / "retired.json") == retired && !fs::exists(best / "retired.json")
            && !fs::exists(best / retired.at("policy").get<std::string>()),
        "a removed suite cannot bring the previous run's BEST back when it is reintroduced");
    Check(ReadJson(best / "approach.json").at("update") == 1
            && ppokit::artifacts::Sha256OfFile(best / "policy.ppokit") == ReadJson(best / "approach.json").at("sha256"),
        "the fresh run has its own BEST under the fixed names");
    Check(fs::is_regular_file(best / "2v2/champion.json") && fs::is_regular_file(best / "approach_notes.txt")
            && fs::is_regular_file(best / "operator.json") && fs::is_regular_file(best / "approach_1.txt")
            && fs::is_regular_file(best / "retired_0.policy"),
        "native champions, operator notes and files without a digest remain in place even if their name contains an update");
}

namespace {

/** @brief Puts a complete generation back in the state of a save the system killed halfway. */
void LeavePublicationPending(fs::path const& project)
{
    fs::path const checkpoints = project / "checkpoints";
    fs::path const ready = checkpoints / ".publication-ready";
    fs::create_directories(ready);
    fs::copy_file(checkpoints / "latest.ppokit", ready / "training");
    fs::copy_file(checkpoints / "policy.ppokit", ready / "policy");
    fs::copy_file(checkpoints / "generation.json", ready / "generation.json");
    fs::remove(checkpoints / "generation.json");
}

} // namespace

/**
 * @brief eval and play finish the save a killed training left halfway; they never do it while
 *        a training holds the project, nor in a folder they cannot write.
 */
void InterruptedSaveIsFinishedByReaders(fs::path const& root)
{
    fs::path const project = MakeProject(root / "pending-save", 100.0);
    std::string const at = " --project \"" + project.string() + "\"";
    WriteSuite(project, "campaign", ">= 0", 100);
    Check(Run("train --updates 1 --fresh" + at).code == 0, "a run saves its generation");
    fs::path const ready = project / "checkpoints" / ".publication-ready";
    for (std::string const command : {"eval", "play --episodes 1 --model LATEST"})
    {
        LeavePublicationPending(project);
        Outcome const read = Run(command + at);
        Check(read.code == 0 && !fs::exists(ready) && fs::exists(project / "checkpoints" / "generation.json"),
            command + " finishes a save interrupted by a kill: " + read.output);
        if (fs::exists(ready))
        {
            fs::remove_all(project / "checkpoints" / "generation.json");
            fs::copy_file(ready / "generation.json", project / "checkpoints" / "generation.json");
            fs::remove_all(ready);
        }
    }
    std::ofstream(ready) << "not a save";
    Outcome const file = Run("eval" + at);
    Check(file.code == 1 && Contains(file.output, "publication in progress"), "a file in the place of a save is an error, not a wait: " + file.output);
    fs::remove(ready);
    LeavePublicationPending(project);
    {
        ppokit::runtime::WriterLock const training({project / "checkpoints" / "generation.json"});
        Outcome const held = Run("eval" + at);
        Check(held.code == 1 && Contains(held.output, "publication in progress") && fs::exists(ready),
            "the save of a training that is alive is left to it: " + held.output);
    }
    fs::path const lock = project / "checkpoints" / ".ppokit-writer.lock";
    fs::remove(lock);
    fs::create_directory(lock);
    Outcome const readOnly = Run("eval" + at);
    Check(readOnly.code == 1 && Contains(readOnly.output, "was interrupted")
            && Contains(readOnly.output, "cannot be written") && fs::exists(ready),
        "a folder that cannot be written says why the policy is not read: " + readOnly.output);
}

/** @brief A journal a resume cannot read is kept under another name, never erased, and the run says so. */
void UnreadableJournalIsKept(fs::path const& root)
{
    fs::path const project = MakeProject(root / "kept-journal", 100.0);
    std::string const at = " --project \"" + project.string() + "\"";
    fs::path const journal = project / "checkpoints" / "metrics.jsonl";
    Check(Run("train --updates 3 --fresh" + at).code == 0, "a run writes its journal");
    std::vector<std::string> damaged;
    for (int time = 0; time < 2; ++time)
    {
        std::string text = ReadText(journal);
        std::size_t const line = text.find('\n') + 1;
        text.replace(line, text.find('\n', line) - line, "garbage " + std::to_string(time));
        std::ofstream(journal, std::ios::binary | std::ios::trunc) << text;
        damaged.push_back(text);
        Outcome const resumed = Run("train --updates 1" + at);
        std::string const name = "metrics.kept-" + std::to_string(time + 1) + ".jsonl";
        Check(resumed.code == 0 && Contains(resumed.output, name) && Contains(resumed.output, "line 2"),
            "a resume says that the journal could not be read and where it is kept: " + resumed.output);
        Check(ReadText(project / "checkpoints" / name) == text && JournaledUpdates(project) == 1,
            "the unreadable journal is kept byte for byte and a new one starts");
    }
    Check(ReadText(project / "checkpoints" / "metrics.kept-1.jsonl") == damaged[0],
        "a journal kept earlier is not overwritten");
}

/** @brief What a killed run left half written goes at the next training; nothing else does. */
void LeftoversOfKilledRunsAreRemoved(fs::path const& root)
{
    fs::path const project = MakeProject(root / "leftovers", 100.0);
    std::string const at = " --project \"" + project.string() + "\"";
    WriteSuite(project, "campaign", ">= 0", 1);
    Check(Run("train --updates 1 --fresh" + at).code == 0, "a run saves its generation and its BEST");
    fs::path const checkpoints = project / "checkpoints";
    std::vector<fs::path> const left{checkpoints / "latest.ppokit.installing.4321.7",
        checkpoints / "policy.ppokit.installing.4321.8", checkpoints / "generation.json.tmp.4321.9",
        checkpoints / "metrics.jsonl.tmp.4321.10", checkpoints / "environment_state" / "3.json.tmp.4321.11",
        checkpoints / "best" / "policy.ppokit.new.partial.4321.12", checkpoints / "best" / "campaign.json.tmp.4321.13"};
    std::vector<fs::path> const others{checkpoints / "latest.ppokit.installing", checkpoints / "latest.ppokit.installing.4321",
        checkpoints / "latest.ppokit.installing.4321.x", checkpoints / "notes.txt.tmp.1.2",
        checkpoints / "my-policy.ppokit.installing.1.2", checkpoints / "evaluation_campaign.json.tmp.1.2",
        checkpoints / "best" / "notes.partial.1.2"};
    for (auto const& files : {left, others})
        for (fs::path const& file : files) std::ofstream(file) << "half";
    Outcome const resumed = Run("train --updates 1" + at);
    Check(resumed.code == 0, "the run resumes: " + resumed.output);
    for (fs::path const& file : left) Check(!fs::exists(file), "a half-written file is removed: " + file.filename().string());
    for (fs::path const& file : others) Check(fs::exists(file), "a file of another name stays: " + file.filename().string());
}

/**
 * @brief The campaigns a generation says are still to run are played by the resume, once, and
 *        a campaign whose results were already written is not counted a second time.
 */
void PendingCampaignsOfAGeneration(fs::path const& root)
{
    fs::path const project = MakeProject(root / "pending-campaigns", 100.0);
    std::string const at = " --project \"" + project.string() + "\"";
    fs::path const manifest = project / "checkpoints" / "generation.json";
    WriteSuite(project, "campaign", ">= 0", 2);
    Check(Run("train --until-update 2 --fresh" + at).code == 0, "a run plays its campaign");
    Json generation = ReadJson(manifest);
    Check(!generation.contains("pending_campaigns"), "a generation whose campaigns are complete names none");

    // Killed between the journal and the manifest: the BEST and the event are there already.
    generation["pending_campaigns"] = {"campaign", "a suite since removed"};
    WriteJson(manifest, generation);
    Json const best = ReadJson(project / "checkpoints" / "best" / "campaign.json");
    Outcome const resumed = Run("train --until-update 2" + at);
    Check(resumed.code == 0 && Contains(resumed.output, "evaluation 'campaign' at update 2")
            && Contains(resumed.output, "new BEST") && !Contains(resumed.output, "update 3/"),
        "the campaign plays without another update: " + resumed.output);
    Check(JournaledCampaigns(project) == std::vector<std::string>{"campaign@2"}
            && ReadJson(project / "checkpoints" / "best" / "campaign.json") == best
            && !ReadJson(manifest).contains("pending_campaigns"),
        "its results are recorded once, and nothing is left to run");
    Check(!Contains(Run("train --until-update 2" + at).output, "evaluation 'campaign'"), "a complete campaign is not replayed");
}

/**
 * @brief An update the learner cannot make (here a value error that overflows, after the
 *        Studio gave a reward channel an absurd weight) ends the run with exit code 1, but
 *        not the work since the last --save-every: the learner undid the update and the
 *        last good state is saved.
 */
void FailedUpdateSavesTheLastGoodState(fs::path const& root)
{
    fs::path const project = MakeProject(root / "failed-update", 100.0);
    ppokit::ipc::Supervisor supervisor;
    auto child = std::async(std::launch::async, [&] {
        return Run("train --updates 100000 --save-every 100000 --fresh --control " + supervisor.Endpoint() + " --project \""
            + project.string() + "\"");
    });
    bool const running = PollUntil(supervisor, [&] { return supervisor.Connected() && JournaledUpdates(project) >= 2; },
        std::chrono::seconds(60));
    Check(running, "the supervised training makes its first updates");
    constexpr double absurdWeight = 1.0e300;
    constexpr std::size_t timeChannel = 1;
    supervisor.SetRewards({1, {{timeChannel, absurdWeight}}});
    Check(PollUntil(supervisor, [&] { return child.wait_for(std::chrono::seconds(0)) == std::future_status::ready; },
              std::chrono::seconds(120)),
        "the run ends on the update it cannot make");
    if (child.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
    {
        supervisor.Request(ppokit::ipc::Command::Stop);
    }
    Outcome const failed = child.get();
    fs::path const latest = project / "checkpoints" / "latest.ppokit";
    Check(failed.code == 1 && fs::exists(latest), "a failed update exits 1 and leaves a checkpoint: " + failed.output);
    if (failed.code != 1 || !fs::exists(latest)) return;
    std::uint64_t const good = ppokit::artifacts::ReadArtifactHeader(latest).updates;
    Check(Contains(failed.output, "Update " + std::to_string(good + 1) + " failed: ")
            && Contains(failed.output, "The last good state, update " + std::to_string(good) + ", is saved"),
        "the message names the update, the cause and the state saved: " + failed.output);
    Check(good >= 2 && good < 100000 && ReadJson(project / "checkpoints" / "generation.json").at("update") == good
            && JournaledUpdates(project) == good,
        "the generation saved is the last update that succeeded, the one the journal ends with");
    Check(ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "policy.ppokit").updates == good,
        "the policy saved is the one of that update");

    // The weight is part of the run: resumed as it is, the next update fails again, with nothing more to save.
    Outcome const again = Run("train --resume --updates 1 --project \"" + project.string() + "\"");
    Check(again.code == 1 && Contains(again.output, "Resuming from")
            && Contains(again.output, "Update " + std::to_string(good + 1) + " failed: ")
            && Contains(again.output, "is already saved"),
        "the saved state resumes, and a failure right after a save says the state is already saved: " + again.output);
}

namespace {

/**
 * @brief Trains a team under supervision and, after its first updates, gives its "Progress"
 *        channel a weight the run cannot survive.
 * @param weight The weight: from UnboundedRewardWeight on, the team_line environment no longer
 *        bounds its reward.
 * @return The outcome of the run, once it ended.
 */
Outcome TrainTeamUntilWeightFails(fs::path const& project, double weight)
{
    ppokit::ipc::Supervisor supervisor;
    auto child = std::async(std::launch::async, [&] {
        return Run("train --updates 100000 --save-every 100000 --fresh --control " + supervisor.Endpoint()
            + " --project \"" + project.string() + "\"");
    });
    bool const running = PollUntil(supervisor, [&] { return supervisor.Connected() && JournaledUpdates(project) >= 2; },
        std::chrono::seconds(60));
    Check(running, "the supervised team training makes its first updates");
    constexpr std::size_t progressChannel = 0;
    supervisor.SetRewards({1, {{progressChannel, weight}}});
    Check(PollUntil(supervisor, [&] { return child.wait_for(std::chrono::seconds(0)) == std::future_status::ready; },
              std::chrono::seconds(120)),
        "the team's run ends on the weight it cannot survive");
    if (child.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
    {
        supervisor.Request(ppokit::ipc::Command::Stop);
    }
    return child.get();
}

} // namespace

/**
 * @brief The same for a team (MAPPO, PPOKit graph networks), whose learner updates by itself
 *        at the step that fills its rollout: the update it cannot make is undone, the last
 *        good state is published, the run exits with code 1, and that state resumes.
 */
void FailedTeamUpdateSavesTheLastGoodState(fs::path const& root)
{
    fs::path const project = MakeTeamGraphProject(root / "team-failed-update", 1);
    std::string const at = " --project \"" + project.string() + "\"";
    // Rewards that are finite but overflow the value error: the update fails, not the steps.
    constexpr double overflowingWeight = 1.0e30;
    Outcome const failed = TrainTeamUntilWeightFails(project, overflowingWeight);
    fs::path const latest = project / "checkpoints" / "latest.ppokit";
    Check(failed.code == 1 && fs::exists(latest),
        "a team's failed update exits 1 and leaves a checkpoint: " + failed.output);
    if (failed.code != 1 || !fs::exists(latest)) return;
    std::uint64_t const good = ppokit::artifacts::ReadArtifactHeader(latest).updates;
    Check(Contains(failed.output, "Update " + std::to_string(good + 1) + " failed: ")
            && Contains(failed.output, "non-finite")
            && Contains(failed.output, "The last good state, update " + std::to_string(good) + ", is saved"),
        "the message names the team's update, the cause and the state saved: " + failed.output);
    Check(good >= 2 && good < 100000 && ReadJson(project / "checkpoints" / "generation.json").at("update") == good
            && JournaledUpdates(project) == good
            && ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "policy.ppokit").updates == good,
        "the team's generation saved is the last update that succeeded, the one the journal ends with");

    // The weight is part of the run: resumed as it is, the next update fails again, with nothing more to save.
    Outcome const again = Run("train --resume --updates 1" + at);
    Check(again.code == 1 && Contains(again.output, "Resuming from")
            && Contains(again.output, "Update " + std::to_string(good + 1) + " failed: ")
            && Contains(again.output, "is already saved"),
        "the team's saved state resumes, and a failure right after a save says so: " + again.output);

    // With the weight put right, the run goes on from the state saved after the failure.
    Json generation = ReadJson(project / "checkpoints" / "generation.json");
    generation["reward_weights"] = Json::array({1.0, 1.0});
    WriteJson(project / "checkpoints" / "generation.json", generation);
    Outcome const resumed = Run("train --resume --updates 2" + at);
    Check(resumed.code == 0 && Contains(resumed.output, "Resuming from")
            && ppokit::artifacts::ReadArtifactHeader(latest).updates == good + 2
            && JournaledUpdates(project) == good + 2,
        "a team resumed from the state saved after a failed update trains on: " + resumed.output);

    // A reward that is not finite is refused at its step, during the rollout: no update failed,
    // the learner undid nothing and saves nothing, and the run says what was refused.
    fs::path const refusing = MakeTeamGraphProject(root / "team-refused-step", 1);
    constexpr double infiniteRewardWeight = 1.0e300;
    Outcome const refused = TrainTeamUntilWeightFails(refusing, infiniteRewardWeight);
    Check(refused.code == 1 && Contains(refused.output, "non-finite reward")
            && Contains(refused.output, "the team learner refused step ")
            && Contains(refused.output, "nothing of that rollout is saved") && !Contains(refused.output, " failed: ")
            && !fs::exists(refusing / "checkpoints" / "latest.ppokit"),
        "a team whose step is refused during the rollout ends with code 1, is not reported as a failed update "
        "and saves no rollout in progress: " + refused.output);
}

namespace {

/** @brief Updates a failure test lets succeed before the one that fails. */
constexpr std::uint64_t GoodUpdates = 2;

/** @brief Options of the failing runs and of their twins: one save at the end, a snapshot at every update. */
constexpr char const* FailureRunOptions = " --save-every 100000 --history-every 1";

/**
 * @brief The update GoodUpdates + 1 of a project fails: its environment's rewards overflow the
 *        value error from the first step of that update's rollout (unbounded-step.fixture).
 */
void FailUpdateAfterGoodOnes(fs::path const& project)
{
    std::size_t const rolloutSteps = ReadJson(project / "training.json").at("ppo").at("rollout_steps").get<std::size_t>();
    if (!(std::ofstream(project / "unbounded-step.fixture") << GoodUpdates * rolloutSteps + 1))
        throw std::runtime_error("cannot write the unbounded step fixture");
}

/** @brief A curriculum whose window moves with every training episode and never promotes in a test. */
Json WatchingStage(Json stage)
{
    stage["promotion"] = Json{{"source", "episode"}, {"metric", "reached"}, {"window", 1000}, {"threshold", 1.0}};
    return stage;
}

/**
 * @brief After a failed update, a project holds what a save at the last completed update holds,
 *        and resumes as that save does.
 * @details `failing` trains until its update GoodUpdates + 1 fails; `twin`, the same project,
 * trains GoodUpdates updates and stops. Their learner, policy, generation (environment states,
 * curriculum, reward weights), journal (no line of the failed update), curriculum status and
 * history are then the same, the creation time of the artifacts aside; so are they after both
 * resume (train --resume) with bounded rewards.
 * @param what The kind of run, for the messages.
 */
void CheckFailureMatchesTwin(fs::path const& failing, fs::path const& twin, std::string const& what)
{
    FailUpdateAfterGoodOnes(failing);
    FailUpdateAfterGoodOnes(twin);
    std::string const options = std::string(FailureRunOptions) + " --project \"";
    Outcome const failed = Run("train --fresh --updates 100000" + options + failing.string() + "\"");
    Outcome const stopped =
        Run("train --fresh --updates " + std::to_string(GoodUpdates) + options + twin.string() + "\"");
    std::string const good = std::to_string(GoodUpdates);
    Check(failed.code == 1 && Contains(failed.output, "Update " + std::to_string(GoodUpdates + 1) + " failed: ")
            && Contains(failed.output, "The last good state, update " + good + ", is saved as a save at that update")
            && Contains(failed.output, "not bit-identical"),
        what + ": the failed update exits 1 and says what resuming restarts from: " + failed.output);
    Check(stopped.code == 0, what + ": the twin trains to the last good update: " + stopped.output);
    if (failed.code != 1 || stopped.code != 0) return;
    fs::path const status = fs::path("checkpoints") / "curriculum-status.json";
    Check(SameRun(failing, twin) && JournaledUpdates(failing) == GoodUpdates,
        what + ": learner, policy, environment states, curriculum, reward weights and journal published after the "
               "failure are those of a save at the last good update");
    Check(!ReadText(failing / status).empty() && ReadText(failing / status) == ReadText(twin / status)
            && HistoryUpdates(failing) == HistoryUpdates(twin),
        what + ": the curriculum status and the history are those of that save");

    for (fs::path const& project : {failing, twin}) fs::remove(project / "unbounded-step.fixture");
    Outcome const resumed = Run("train --resume --updates 2" + options + failing.string() + "\"");
    Outcome const twinResumed = Run("train --resume --updates 2" + options + twin.string() + "\"");
    Check(resumed.code == 0 && twinResumed.code == 0
            && Contains(resumed.output, "Resuming from") && Contains(resumed.output, "at update " + good)
            && SameRun(failing, twin) && JournaledUpdates(failing) == GoodUpdates + 2,
        what + ": train --resume continues from the last good update as from its save: " + resumed.output);
}

} // namespace

/** @brief A single agent (PPO, PPOKit graph networks) whose curriculum counts its training episodes. */
void FailedUpdatePublishesTheLastUpdate(fs::path const& root)
{
    std::vector<fs::path> projects;
    for (char const* name : {"failed-update-exact", "failed-update-twin"})
    {
        projects.push_back(MakeProject(root / name, 100.0));
        WriteCurriculum(projects.back(), Json::array({WatchingStage({{"name", "watched"}, {"payload", Json::object()}})}));
    }
    CheckFailureMatchesTwin(projects[0], projects[1], "PPO");
}

/**
 * @brief A game that fails while the episodes of an update are played ends the run between two saves: the message
 *        names the checkpoint that is left, and its last line stays the reason, the one the Studio reads.
 */
void FailedEpisodesNameTheLastCheckpoint(fs::path const& root)
{
    for (bool const perEnvironment : {false, true})
    {
        std::string const what = perEnvironment ? "a generator per environment: " : "one generator: ";
        fs::path const project = MakeProject(root / (perEnvironment ? "failed-episodes-apart" : "failed-episodes"), 100.0);
        Json training = ReadJson(project / "training.json");
        if (perEnvironment) training["random"] = "per_environment";
        WriteJson(project / "training.json", training);
        std::size_t const rolloutSteps = training.at("ppo").at("rollout_steps").get<std::size_t>();
        fs::path const latest = project / "checkpoints" / "latest.ppokit";
        auto const trainUntilUpdateFails = [&](std::size_t update, std::string const& options) {
            if (!(std::ofstream(project / "fail-step.fixture") << (update - 1) * rolloutSteps + 1))
                throw std::runtime_error("cannot write the failing step fixture");
            Outcome outcome = Run("train --updates 10 " + options + " --project \"" + project.string() + "\"");
            auto const lines = Lines(outcome.output);
            Check(outcome.code == 1 && !lines.empty() && Contains(lines.back(), "ppokit-run: environment step: the reach environment fails"),
                what + "the run ends with the reason of the game: " + outcome.output);
            return outcome.output;
        };
        std::string const unsaved = trainUntilUpdateFails(3, "--save-every 5 --fresh");
        Check(Contains(unsaved, "Update 3 was not finished: this run saved no checkpoint.") && !fs::exists(latest),
            what + "a run that saved nothing yet says so: " + unsaved);
        std::string const saved = trainUntilUpdateFails(4, "--save-every 2 --fresh");
        Check(Contains(saved, "Update 4 was not finished: the last checkpoint is the one of update 2.")
                && ppokit::artifacts::ReadArtifactHeader(latest).updates == 2,
            what + "the update 3 is lost, and the message names the checkpoint: " + saved);
        std::string const resumed = trainUntilUpdateFails(2, "--save-every 5 --resume");
        Check(Contains(resumed, "Update 4 was not finished: the last checkpoint is the one of update 2."),
            what + "so does a run that resumed and saved nothing itself: " + resumed);
    }
}

/**
 * @brief A run killed between the save of an update and its snapshot in the learning history (--history-every): the run
 *        that resumes there takes the snapshot, the one the killed run would have taken.
 */
void ResumeTakesTheMissedSnapshot(fs::path const& root)
{
    fs::path const killed = MakeProject(root / "missed-snapshot", 100.0);
    fs::path const twin = root / "missed-snapshot-twin";
    WriteCurriculum(killed, Json::array({WatchingStage({{"name", "watched"}, {"payload", Json::object()}})}));
    std::string const options = " --history-every 2 --save-every 2 --project \"";
    Outcome const trained = Run("train --fresh --updates 4" + options + killed.string() + "\"");
    Check(trained.code == 0 && HistoryUpdates(killed) == std::vector<std::uint64_t>{0, 2, 4},
        "a training keeps its due updates: " + trained.output);
    fs::copy(killed, twin, fs::copy_options::recursive);
    fs::path const missed = ppokit::runtime::HistorySnapshotFolder("checkpoints", 4);
    fs::remove_all(killed / missed);

    Outcome const resumed = Run("train --resume --updates 1" + options + killed.string() + "\"");
    Check(resumed.code == 0 && HistoryUpdates(killed) == std::vector<std::uint64_t>{0, 2, 4},
        "the resumed run takes the snapshot of the update it starts from: " + resumed.output);
    if (!fs::exists(killed / missed)) return;
    Check(CheckpointWithoutDate(killed / missed / ppokit::runtime::HistoryPolicyFile)
                == CheckpointWithoutDate(twin / missed / ppokit::runtime::HistoryPolicyFile)
            && ReadText(killed / missed / ppokit::runtime::HistoryContextFile)
                == ReadText(twin / missed / ppokit::runtime::HistoryContextFile),
        "it is the snapshot the killed run would have taken");
    Outcome const other = Run("train --resume --updates 1" + options + twin.string() + "\"");
    Check(other.code == 0 && SameRun(killed, twin), "taking it changes nothing of the training: " + other.output);
}

/** @brief The same for a team (MAPPO), whose learner updates at the step that fills its rollout. */
void FailedTeamUpdatePublishesTheLastUpdate(fs::path const& root)
{
    std::vector<fs::path> projects;
    for (char const* name : {"team-failed-update-exact", "team-failed-update-twin"})
    {
        projects.push_back(MakeTeamGraphProject(root / name, 1));
        WriteCurriculum(projects.back(), Json::array({WatchingStage(TeamStage("pair", 2, Json::object()))}));
    }
    CheckFailureMatchesTwin(projects[0], projects[1], "MAPPO");
}

} // namespace run_tests
