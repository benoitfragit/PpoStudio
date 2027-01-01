// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Refuses what the project cannot collect from, and counts the threads.
 */
#include "training_checks.hpp"

#include "ppokit/demonstrations/demonstrations.hpp"
#include "ppokit/environment/environment_library.hpp"
#include "ppokit/network/network_library.hpp"
#include "ppokit/runtime/step_pool.hpp"
#include "ppokit/runtime/update_threads.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "ppokit/schema/train_schema.hpp"

#include <filesystem>
#include <optional>
#include <stdexcept>

namespace ppokit::tools {

void RequireEnvironments(RunSetup const& setup, Trainee const& trainee)
{
    if (trainee.Environments() == setup.environments)
    {
        return;
    }
    throw std::runtime_error(setup.project.Training().filename().string() + " asks for "
        + std::to_string(setup.environments) + " environments (\"environments\"), but the network library "
        + setup.network->Path().filename().string() + " collects from " + std::to_string(trainee.Environments())
        + ": only the PPOKit graph networks collect from several environments; set \"environments\" to 1");
}

std::size_t CollectionThreads(RunSetup const& setup, Options const& options)
{
    if (setup.environment->Info().parallelInstances == 0)
    {
        return 1;
    }
    return runtime::CollectionThreads(options.threads.value_or(0), setup.environments);
}

std::size_t GiveUpdateThreads(Trainee& trainee, Options const& options)
{
    std::size_t const requested = options.threads.value_or(0);
    std::size_t const threads = runtime::UpdateThreadCount(requested);
    return threads > 1 && trainee.SetUpdateThreads(requested) ? threads : 1;
}

std::string WhyNotShared(RunSetup const& setup, bool keyToCome)
{
    std::string const file = setup.project.Training().filename().string();
    std::string const algorithm = setup.plan.AlgorithmFor(setup.task.maximumAgents > 1);
    if (algorithm != "ppo" && algorithm != "mappo")
        return "a training with \"" + algorithm + "\" is not shared between computers: PPO and MAPPO are";
    if (!setup.plan.randomPerEnvironment && !keyToCome)
        return "the environments share one random generator: the result would depend on who plays them. Add \"random\": \"per_environment\" at "
               "the top of " + file;
    return {};
}

void RequireCollectionApart(RunSetup const& setup)
{
    if (setup.network->CollectsApart()) return;
    throw std::runtime_error(setup.project.Training().filename().string() + " asks for \"random\": \"per_environment\", but the network library "
        + setup.network->Path().filename().string() + " does not play its environments apart: build it with this PPOStudio, or remove the key");
}

std::size_t FillingUpdates(RunSetup const& setup, bool resumed)
{
    std::size_t const remembered = setup.plan.improvement.demonstrations
        ? demonstrations::LoadDemonstrations(setup.project.root, setup.task).Lines() : 0;
    return setup.plan.UpdatesBeforeLearning(resumed, remembered);
}

} // namespace ppokit::tools
