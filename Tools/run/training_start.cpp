// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Resumes the checkpoint of a project, or starts from nothing.
 */
#include "training_start.hpp"

#include "training_environments.hpp"
#include "training_messages.hpp"
#include "ppokit/editor/run_training_state.hpp"
#include "ppokit/environment/environment_library.hpp"
#include "ppokit/eval/best_store.hpp"
#include "ppokit/eval/evaluation.hpp"
#include "ppokit/runtime/run_files.hpp"
#include "ppokit/runtime/run_state.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <algorithm>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

namespace ppokit::tools {

namespace fs = std::filesystem;
using runtime::WeightsInForce;

std::optional<TrainingStateEnvelope> StatesBesideCheckpoint(fs::path const& checkpoints, std::uint64_t updates)
{
    std::vector<runtime::SavedTrainingState> const saved = runtime::ReadTrainingStates(checkpoints);
    if (saved.empty())
    {
        // A checkpoint of an earlier ppokit-run: the environment keeps the state it read itself.
        std::cout << "No environment state saved with this checkpoint: the environment keeps its own.\n";
        return std::nullopt;
    }
    std::optional<std::string> const state = runtime::TrainingStateOfUpdate(saved, updates);
    if (!state)
    {
        throw std::runtime_error(runtime::TrainingStateFolder(checkpoints).string()
            + " has no environment state of update " + std::to_string(updates)
            + ", the update of the checkpoint: the checkpoint and the states are of different runs");
    }
    return DecodeTrainingState(*state);
}

CollectionStart StartOfEnvironments(RunSetup const& setup, std::uint64_t seed, bool resumed,
    std::optional<TrainingStateEnvelope> const& saved, runtime::CurriculumEngine const* curriculum)
{
    CollectionStart start;
    start.span = {0, setup.environments};
    start.seed = seed;
    start.states.assign(setup.environments, resumed && !saved ? std::nullopt : std::optional<std::string>(std::string()));
    if (saved)
    {
        start.states.front() = saved->environment;
        for (std::size_t index = 1; index < std::min(start.states.size(), saved->otherEnvironments.size() + 1); ++index)
            start.states[index] = saved->otherEnvironments[index - 1];
    }
    if (curriculum) start.stage = StageToPlay{curriculum->ActiveStageName(), curriculum->StagePayload()};
    return start;
}

std::uint64_t EnvironmentSeedAt(RunSetup const& setup, std::uint64_t update)
{
    if (!setup.profile) return ResumedSeed(setup.settings.seed + 1, update);
    if (setup.profile->randomizeTrainingSeed != 0) return std::random_device{}();
    return update == 0 ? setup.profile->trainingSeed : setup.environment->RunProfile(setup.project.root, update).trainingSeed;
}

bool ResumesTraining(RunSetup const& setup, Options const& options)
{
    schema::Project const& project = setup.project;
    fs::path const checkpoints = project.Checkpoints();
    bool const haveCheckpoint = fs::is_regular_file(project.LatestCheckpoint());
    if (options.requireResume && !haveCheckpoint)
        throw std::runtime_error("--resume requires the training checkpoint at " + project.LatestCheckpoint().string());
    bool const autoResume = !setup.profile || setup.profile->resumeIfAvailable != 0;
    bool const resume = haveCheckpoint && !options.fresh && (options.requireResume || autoResume);
    // A manifest commits this project to a complete generation. Losing the learner must never
    // turn a requested/default continuation into an implicit fresh run.
    if (!haveCheckpoint && !options.fresh && fs::exists(checkpoints / "generation.json"))
        throw std::runtime_error("published training checkpoint is missing: " + project.LatestCheckpoint().string() + ". Put it back, or start a new training with --fresh");
    // A run that goes on keeps the BEST it finds; one that starts again archives it.
    for (eval::EvaluationSuite const& suite : setup.suites)
        if (resume && suite.everyUpdates != 0 && !suite.best.empty())
            eval::RequireFreeBest(checkpoints, suite.name, {project.TrainingPolicy(), project.LatestCheckpoint(), {}});
    return resume;
}

TrainingStart LoadStart(RunSetup const& setup, Trainee& trainee, bool resume)
{
    TrainingStart start;
    start.resume = resume;
    if (resume)
    {
        fs::path const checkpoint = setup.project.LatestCheckpoint();
        start.generation = runtime::VerifyPublication(setup.project);
        trainee.Load(checkpoint);
        if (start.generation && start.generation->update != trainee.Updates())
            throw std::runtime_error("learner update differs from publication");
        std::cout << "Resuming from " << checkpoint.string() << " at update " << trainee.Updates() << ".\n";
    }
    AnnounceFilling(setup, resume);
    start.update = trainee.Updates();
    if (start.generation) start.state = DecodeTrainingState(start.generation->state);
    return start;
}

std::vector<double> FormerWeights(RunSetup const& setup, TrainingStart const& start)
{
    if (start.generation) return start.generation->rewardWeights;
    if (start.resume) return WeightsInForce(setup.project.Journal(), start.update, setup.task.rewards.size());
    return {};
}

} // namespace ppokit::tools
