// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The libraries of a project, the policy it chooses, and the checks that refuse what does not fit.
 */
#include "project_setup.hpp"

#include "ppokit_run_tools.hpp"
#include "ppokit/component/native_module.hpp"
#include "ppokit/environment/environment_abi.h"
#include "ppokit/environment/environment_library.hpp"
#include "ppokit/network/network_abi.h"
#include "ppokit/network/network_library.hpp"
#include "ppokit/runtime/run_files.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/policy_reference.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "ppokit/schema/train_schema.hpp"

#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>

namespace ppokit::tools {

namespace fs = std::filesystem;

namespace {

/** @brief The library `name` of the project, or a message saying where it was looked for. */
fs::path RequireLibrary(schema::Project const& project, std::string const& name, char const* role)
{
    if (name.empty())
    {
        throw std::runtime_error(project.Manifest().string() + ": \"libraries\" has no " + role
            + " (e.g. \"libraries\": {\"environment\": \"reach_environment\", \"network\": \"reach_network\"})");
    }
    fs::path const found = schema::FindLibrary(project, name, schema::ReadProgramRegistry(PPOKIT_PROGRAM_REGISTRY));
    if (found.empty())
    {
        // The environment is what the build of the project makes: without it, the project is not built.
        if (std::string(role) == "environment") tools::RequireBuilt(project);
        throw std::runtime_error(std::string(role) + " library '" + name
            + "' not found in the project folder nor among the libraries of the build");
    }
    return found;
}

/** @brief Resolve the project policy and suite independently, as in the Studio.
 * Explicit CLI selections override their respective defaults. Pacing, episode counts
 * and budgets remain opt-in on the CLI.
 */
void ApplyProjectPolicy(schema::Project const& project, Options& options)
{
    if (options.command != "eval" && options.command != "play")
        return;
    if (options.teacher) return;
    auto const mode = options.command == "eval" ? schema::ProjectCommand::Evaluate : schema::ProjectCommand::Inference;
    auto const selection = schema::DeclaredPolicy(project, mode);
    if (options.suite.empty())
    {
        options.suite = selection.suite;
    }
    if (!options.best && options.model.empty() && options.policy.empty())
    {
        options.model = selection.role;
        options.policy = selection.file;
        options.best = options.model == "BEST";
    }
}

} // namespace

eval::EvaluationSuite const* FindSuite(std::vector<eval::EvaluationSuite> const& suites, std::string const& name)
{
    for (eval::EvaluationSuite const& suite : suites)
    {
        if (suite.name == name)
        {
            return &suite;
        }
    }
    return nullptr;
}

RunSetup Prepare(Options& options)
{
    RunSetup setup;
    setup.project = schema::LoadProject(options.project);
    ApplyProjectPolicy(setup.project, options);
    // First of all: a project that is not built yet says so, before network.json misses its Visualiseur.
    fs::path const environment = RequireLibrary(setup.project, setup.project.environmentLibrary, "environment");
    // Component libraries of network.json (the Visualiseurs) may be named like the project's libraries.
    component::SetKnownModules(schema::ReadProgramRegistry(PPOKIT_PROGRAM_REGISTRY));
    setup.task = schema::LoadTaskSchema(setup.project.Task());
    // A team's networks may live entirely in their DLL: network.json then only adds observers, if any.
    if (fs::exists(setup.project.Network()))
    {
        setup.graphs = schema::LoadBlockGraph(setup.project.Network(), setup.task);
    }
    if (fs::exists(setup.project.Training()))
    {
        setup.plan = schema::LoadTrainingPlan(setup.project.Training());
        setup.settings = setup.plan.Settings();
        setup.sequenceLength = setup.plan.SequenceLength();
        setup.environments = setup.plan.Environments();
        setup.rolloutSteps = setup.plan.RolloutSteps();
    }
    setup.environment = environment::EnvironmentLibrary::OpenFor(setup.project, environment);
    setup.network = network::NetworkLibrary::Open(
        RequireLibrary(setup.project, setup.project.networkLibrary, "network").string(), {}, &setup.task);
    PpokitEnvironmentInfo const& world = setup.environment->Info();
    PpokitNetworkInfo const& networks = setup.network->Info();
    std::size_t const worldSize = setup.task.world ? setup.task.world->size : 0;
    bool const fits = world.task && networks.task && setup.task.name == world.task && setup.task.name == networks.task
        && world.observationSize == setup.task.observation.size && world.actionSize == setup.task.actionSize
        && world.rewardChannels == setup.task.rewards.size() && world.worldSize == worldSize
        && networks.observationSize == world.observationSize && networks.actionSize == world.actionSize
        && world.metricCount == setup.task.metrics.size() && world.agentCapacity == setup.task.maximumAgents
        && networks.agentCapacity == world.agentCapacity;
    if (!fits)
    {
        throw std::runtime_error("the environment (" + std::string(world.task ? world.task : "<unnamed>") + "), the networks ("
            + std::string(networks.task ? networks.task : "<unnamed>") + ") and task.json do not have the same sizes or agents: rebuild the libraries");
    }
    auto const taskContract = schema::SemanticHash(setup.task);
    setup.environment->VerifyTaskContract(taskContract);
    setup.network->VerifyTaskContract(taskContract);
    if (setup.project.environmentRunProfile)
        setup.profile = setup.environment->RunProfile(setup.project.root, 0);
    setup.references = schema::LoadPolicyReferences(setup.project.root);
    setup.suites = runtime::ProjectSuites(setup.project, setup.task);
    tools::RequireOneRanking(setup.project, setup.suites);
    for (eval::EvaluationSuite& suite : setup.suites)
    {
        if (options.evaluateEvery != 0 && suite.everyUpdates != 0)
        {
            suite.everyUpdates = static_cast<std::size_t>(options.evaluateEvery);
        }
    }
    for (std::string const* named : {&options.untilPassed, &options.suite})
    {
        if (!named->empty() && FindSuite(setup.suites, *named) == nullptr)
        {
            throw UsageError("no evaluation suite '" + *named + "' in " + setup.project.Evaluations().string()
                + tools::AvailableSuites(setup.suites));
        }
    }
    if (!options.untilPassed.empty() && FindSuite(setup.suites, options.untilPassed)->everyUpdates == 0)
    {
        throw UsageError("suite '" + options.untilPassed
            + "' does not run during training: give it \"during_training\": {\"every_updates\": N}");
    }
    return setup;
}

} // namespace ppokit::tools
