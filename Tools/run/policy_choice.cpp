// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The latest policy, the BEST, a model of the project, a file or the teacher: which one the options ask for.
 */
#include "policy_choice.hpp"

#include "project_setup.hpp"
#include "ppokit/artifacts/artifact.hpp"
#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/editor/trained_agents.hpp"
#include "ppokit/environment/environment_library.hpp"
#include "ppokit/environment/python_game.hpp"
#include "ppokit/eval/best_store.hpp"
#include "ppokit/runtime/curriculum.hpp"
#include "ppokit/runtime/publication.hpp"
#include "ppokit/runtime/run_files.hpp"
#include "ppokit/runtime/run_state.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <nlohmann/json.hpp>

#include <exception>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace ppokit::tools {

namespace fs = std::filesystem;

namespace {

/**
 * @brief The update a policy file was saved at, when it is a PPOKit artifact (a team's DLL
 *        may keep its own file format).
 */
std::optional<std::uint64_t> PolicyUpdate(fs::path const& policyFile)
{
    try
    {
        return artifacts::ReadArtifactHeader(policyFile).updates;
    }
    catch (std::exception const&)
    {
        return std::nullopt;
    }
}

/** @brief Recognize a published file even when the selected path is a symlink or a hard link. */
bool RefersToPublishedFile(fs::path const& selected, fs::path const& published)
{
    return fs::is_regular_file(published) && fs::equivalent(selected, published);
}

/** @brief Resolve checkpoints written before generation manifests from their update-indexed sidecars. */
void ReadLegacyPolicyContext(SelectedPolicy& policy, fs::path const& checkpoints, bool hasExplicitState)
{
    auto const saved = runtime::ReadTrainingStates(checkpoints);
    if (saved.empty()) return;
    if (policy.update) policy.state = runtime::TrainingStateOfUpdate(saved, *policy.update);
    else if (saved.size() == 1) policy.state = saved.front().state;
    if (!policy.state && !hasExplicitState)
        throw std::runtime_error("no matching environment state for the current policy");
    policy.source = "checkpoint";
}

/** @brief Bind a packaged actor to its immutable provenance before opening the native network. */
void SelectReference(SelectedPolicy& policy, schema::PolicyReference const& reference)
{
    RequireReference(reference);
    policy.file = reference.file;
    policy.update = reference.sourceUpdate;
    policy.state = reference.environmentState;
    policy.source = "reference";
    policy.digest = reference.sha256;
    policy.role = reference.role;
    policy.reference = &reference;
}

schema::PolicyReference const* FindReference(std::vector<schema::PolicyReference> const& references, std::string const& role) noexcept
{
    for (auto const& reference : references)
        if (reference.role == role) return &reference;
    return nullptr;
}

/**
 * @brief Resolve a live promotion first. Only its own suite may use the packaged initial BEST.
 * @return False when the project has no BEST for `suite` (any suite when null); `result` is then untouched.
 * @throws std::runtime_error when a BEST exists but cannot be used.
 */
bool SelectBestIfAny(SelectedPolicy& result, RunSetup const& setup, Options const& options,
    eval::EvaluationSuite const* suite)
{
    auto const checkpoints = setup.project.Checkpoints();
    for (auto const& candidate : setup.suites)
    {
        if (suite && candidate.name != suite->name) continue;
        auto const best = eval::ReadBest(checkpoints, candidate.name);
        if (!best)
        {
            if (fs::exists(eval::BestManifest(checkpoints, candidate.name)))
                throw std::runtime_error("unusable BEST publication for " + candidate.name);
            continue;
        }
        result.file = best->policy;
        result.update = best->update;
        result.digest = best->sha256;
        result.state = best->environmentState;
        result.weights = best->rewardWeights;
        if (best->campaignStage)
            result.stage = CurriculumEvaluationContext{best->campaignStage->name, best->campaignStage->payload,
                best->report.curriculum ? best->report.curriculum->index : 0};
        result.source = "best";
        result.role = "BEST";
        if (!result.state && options.evaluationState.empty())
            throw std::runtime_error("historical BEST has no saved context: specify --environment-state FILE");
        // A policy converted from an archive records update 0: it never knew its own update,
        // which only its manifest names. A recorded update must be the manifest's.
        auto const headerUpdate = PolicyUpdate(result.file);
        if (headerUpdate && *headerUpdate != 0 && headerUpdate != result.update)
            throw std::runtime_error("BEST update differs from the policy header");
        std::cout << "BEST of '" << best->report.suite << "': update " << best->update << ".\n";
        return true;
    }
    auto const reference = PackagedBest(setup.references);
    if (reference && FindSuite(setup.suites, reference->suite) && (!suite || reference->suite == suite->name))
    {
        SelectReference(result, *reference);
        return true;
    }
    return false;
}

/**
 * @brief Whether the command plays the BEST when there is one and the latest policy otherwise.
 * @details Inference shows the best policy the project has; a project that was never
 *          promoted still plays what its training last saved. Any explicit selection
 *          (--best, --model, --policy) is taken as it is.
 */
bool PrefersBest(Options const& options) noexcept
{
    return (options.command == "play" || options.command == "improve") && !options.best && options.model.empty() && options.policy.empty();
}

/**
 * @brief The suite whose BEST `--best` loads for the suite played: the rule the Studio mirrors
 *        to dim its buttons (editor::ChooseBest).
 * @details A suite that keeps no BEST of its own (a quick check beside the suite that ranks
 *          the BEST) loads the BEST of the project when exactly one suite has one.
 * @return `suite` itself when it has or keeps a BEST, or when none is named.
 * @throws std::runtime_error naming the suites when `suite` keeps none and several have one.
 */
eval::EvaluationSuite const* BestOwner(RunSetup const& setup, eval::EvaluationSuite const* suite)
{
    if (suite == nullptr) return nullptr;
    std::vector<std::string> names;
    for (eval::EvaluationSuite const& candidate : setup.suites) names.push_back(candidate.name);
    std::vector<std::string> const withBest = editor::ReadTrainedAgents(setup.project, names, setup.references).best;
    editor::BestChoice const choice = editor::ChooseBest(suite->name, !suite->best.empty(), withBest);
    if (choice.kind == editor::BestChoice::Kind::Several)
        throw std::runtime_error("suite '" + suite->name + "' keeps no BEST and several suites have one ("
            + editor::QuotedNames(choice.candidates, ", ") + "): evaluate one of them (--suite NAME), or name the file (--policy FILE)");
    if (choice.kind == editor::BestChoice::Kind::Found)
        if (eval::EvaluationSuite const* const owner = FindSuite(setup.suites, choice.suite)) return owner;
    return suite;
}

/** @brief Prints which model is played or evaluated. */
void AnnounceModel(RunSetup const& setup, SelectedPolicy const& result)
{
    // Two lines the Studio reads (editor::LoadedModelTracker): the model, then its digest and update.
    // "Model BEST of 'validation'": the BEST of another suite than the one played is said to be so.
    std::cout << "Model " << result.role << (result.bestOf.empty() ? std::string() : " of '" + result.bestOf + "'") << "  "
              << fs::absolute(result.file).lexically_normal().string()
              << "\nSHA-256 " << result.digest << "  update " << (result.update ? std::to_string(*result.update) : "unknown")
              << (setup.task.contract.empty() ? std::string() : "  contract " + setup.task.contract) << std::endl;
}

/**
 * @brief The teacher of the environment, in the place of a policy.
 * @throws UsageError when the environment has none, or for a team.
 */
SelectedPolicy TeacherOf(RunSetup const& setup)
{
    if (setup.task.maximumAgents > 1) throw UsageError("a teacher plays one agent, and this project is a team");
    if (!setup.environment->HasTeacher())
    {
        throw UsageError(environment::IsPythonGame(setup.environment->Path())
                ? "this game has no teacher: add def teacher(game, observation) to " + setup.environment->Path().filename().string()
                    + ", which returns the action to play"
                : "this environment has no teacher: add void Teacher(float* action) to its class and build it again");
    }
    SelectedPolicy teacher;
    teacher.file = setup.environment->Path();
    teacher.digest = artifacts::Sha256OfFile(teacher.file);
    teacher.role = "TEACHER";
    teacher.source = "environment";
    return teacher;
}

} // namespace

schema::PolicyReference const* PackagedBest(std::vector<schema::PolicyReference> const& references) noexcept
{
    return FindReference(references, "HISTORICAL_BEST");
}

void RequireReference(schema::PolicyReference const& reference)
{
    if (!fs::is_regular_file(reference.file) || artifacts::Sha256OfFile(reference.file) != reference.sha256)
        throw std::runtime_error(reference.role + " policy missing or SHA-256 mismatch: " + reference.file.string());
    if (auto const header = PolicyUpdate(reference.file); header && reference.artifactUpdate && header != reference.artifactUpdate)
        throw std::runtime_error(reference.role + " declared artifact update differs from policy header");
}

std::optional<CurriculumEvaluationContext> RequestedStage(RunSetup const& setup, Options const& options)
{
    if (options.curriculumStage.empty()) return std::nullopt;
    if (setup.project.externalCurriculum.empty())
        throw UsageError("--curriculum-stage needs a curriculum declared by project.json (\"externalCurriculum\")");
    runtime::OrchestrationPlan const plan = runtime::LoadOrchestrationPlan(setup.project.root / setup.project.externalCurriculum);
    for (std::size_t index = 0; index < plan.stages.size(); ++index)
    {
        runtime::OrchestrationStage const& stage = plan.stages[index];
        if (stage.name == options.curriculumStage)
        {
            std::cout << "Curriculum stage '" << stage.name << "' selected.\n";
            return CurriculumEvaluationContext{stage.name, stage.payload, index};
        }
    }
    throw UsageError("unknown --curriculum-stage '" + options.curriculumStage + "'");
}

std::optional<CurriculumEvaluationContext> PlayedStage(RunSetup const& setup,
    std::optional<CurriculumEvaluationContext> const& requested, SelectedPolicy const& selected)
{
    if (requested) return requested;
    if (selected.stage)
        std::cout << "Curriculum stage '" << selected.stage->name << "' of the BEST campaign selected.\n";
    else if (!setup.project.externalCurriculum.empty() && setup.project.curriculumEnabled)
        std::cout << "No curriculum stage applied (--curriculum-stage NAME applies one).\n";
    return selected.stage;
}

SelectedPolicy ChoosePolicy(RunSetup const& setup, Options const& options, eval::EvaluationSuite const* suite)
{
    SelectedPolicy result;
    auto const checkpoints = setup.project.Checkpoints();
    if (options.best)
    {
        // The suite is named when one is played: an evaluation of several stops at the first without a BEST.
        eval::EvaluationSuite const* const owner = BestOwner(setup, suite);
        if (!SelectBestIfAny(result, setup, options, owner))
            throw std::runtime_error("no BEST policy yet in " + (checkpoints / "best").string()
                + (suite ? " for suite '" + suite->name + "'" : std::string()));
        if (owner != suite) result.bestOf = owner->name;
    }
    else if (PrefersBest(options) && SelectBestIfAny(result, setup, options, suite))
    {
        // Selected above: the BEST of the project.
    }
    else if (!options.model.empty() && options.model != "LATEST")
    {
        auto const reference = FindReference(setup.references, options.model);
        if (!reference) throw UsageError("no policy role '" + options.model + "' declared in models.json");
        SelectReference(result, *reference);
    }
    else
    {
        result.file = setup.project.Policy();
        if (options.model == "LATEST") result.file = setup.project.TrainingPolicy();
        if (!options.policy.empty()) result.file = setup.project.root / options.policy;
        if (!fs::is_regular_file(result.file))
            throw std::runtime_error("no policy at " + result.file.string());
        result.update = PolicyUpdate(result.file);
        result.source = "project defaults";
        result.role = options.policy.empty() ? "PROJECT" : "CUSTOM";
        for (auto const& reference : setup.references)
            if (RefersToPublishedFile(result.file, reference.file))
            {
                SelectReference(result, reference);
                break;
            }
        // A training checkpoint also contains an actor that the graph backend can open for inference.
        bool const trainingFile = RefersToPublishedFile(result.file, setup.project.LatestCheckpoint());
        if (!result.reference && (trainingFile || RefersToPublishedFile(result.file, setup.project.TrainingPolicy())))
        {
            result.role = "LATEST";
            auto const generation = runtime::VerifyPublication(setup.project);
            if (generation)
            {
                if (result.update && result.update != generation->update)
                    throw std::runtime_error("policy update differs from publication");
                result.update = generation->update;
                result.digest = trainingFile ? generation->trainingDigest : generation->policyDigest;
                result.state = generation->state;
                result.source = "checkpoint";
                result.weights = generation->rewardWeights;
            }
            else
            {
                ReadLegacyPolicyContext(result, checkpoints, !options.evaluationState.empty());
            }
        }
    }
    if (!options.evaluationState.empty())
    {
        std::ifstream input(options.evaluationState);
        if (!input) throw std::runtime_error("cannot open evaluation context " + options.evaluationState.string());
        // Same wrapper as checkpoints/environment_state/<update>.json. The state itself is environment-specific.
        auto const override = nlohmann::json::parse(input);
        result.state = override.at("state").get<std::string>();
        if (override.contains("reward_weights")) result.weights = override.at("reward_weights").get<std::vector<double>>();
        result.source = "explicit";
        // The context given replaces the BEST's, its stage included.
        result.stage.reset();
    }
    if (result.digest.empty()) result.digest = artifacts::Sha256OfFile(result.file);
    if (artifacts::Sha256OfFile(result.file) != result.digest)
        throw std::runtime_error("resolved policy SHA-256 mismatch at " + result.file.string());
    return result;
}

std::unique_ptr<Actor> OpenSelectedPolicy(RunSetup const& setup, Options const& options, eval::EvaluationSuite const* suite,
    SelectedPolicy& selected)
{
    if (options.teacher)
    {
        // Not a "Model" line: no trained model is loaded.
        selected = TeacherOf(setup);
        std::cout << "Teacher of " << selected.file.filename().u8string() << '\n';
        return std::make_unique<TeacherActor>(setup.task);
    }
    std::unique_ptr<Actor> actor;
    auto const open = [&] {
        selected = {};
        selected = ChoosePolicy(setup, options, suite);
        actor = OpenActor(setup, selected.file, selected.digest);
    };
    try
    {
        bool const published = !options.best && (options.model.empty() || options.model == "LATEST");
        if (published) runtime::ReadPublished(setup.project, runtime::TrainingOutputs(setup.project), open);
        else open();
    }
    catch (...)
    {
        if (!selected.digest.empty()) AnnounceModel(setup, selected);
        throw;
    }
    AnnounceModel(setup, selected);
    return actor;
}

} // namespace ppokit::tools
