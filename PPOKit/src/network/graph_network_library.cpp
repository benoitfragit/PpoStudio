// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Shared graph PPO module and fixed-contract compatibility adapter.
 * @details The shared module binds a task's semantic identity when each policy or learner
 * is created. The fixed-contract adapter remains for native ABI regression tests.
 * Dimensions and topology are loaded from task.json and network.json.
 * Exceptions never cross the C boundary: they become the handle's error.
 */
#include "ppokit/network/network_abi.h"

#if !defined(PPOKIT_DYNAMIC_GRAPH)
#include PPOKIT_TASK_LAYOUT
#endif

#if defined(PPOKIT_DYNAMIC_GRAPH)
#include "ppokit/algorithms/collectors.hpp"
#endif
#include "ppokit/algorithms/registry.hpp"
#include "ppokit/component/native_module.hpp"
#include "ppokit/graph/graph_learner.hpp"
#if defined(PPOKIT_DYNAMIC_GRAPH)
#include "ppokit/graph/team_graph_learner.hpp"
#endif
#if defined(PPOKIT_DYNAMIC_GRAPH)
#include "ppokit/runtime/update_threads.hpp"
#endif
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "ppokit/schema/train_schema.hpp"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

#if !defined(PPOKIT_DYNAMIC_GRAPH)
using Layout = PPOKIT_TASK_NAMESPACE::TaskLayout;
constexpr std::size_t ObservationSize = Layout::Observation::Size;
constexpr std::size_t ActionSize = Layout::Action::Size;
#endif
using Learner = ppokit::graph::GraphLearnerCore;
using ppokit::algorithms::SingleAgentAlgorithm;

/** @brief Task, networks and training plan of a project folder, checked against this DLL. */
struct ProjectNetworks final
{
    std::filesystem::path folder;
    ppokit::schema::TaskSchema task;
    ppokit::schema::BlockGraphSchema graphs;
    /** @brief training.json, or its defaults without one. */
    ppokit::schema::TrainingPlan plan;
    ppokit::artifacts::ArtifactIdentity identity;
};

/**
 * @brief Reads the project folder (task.json, network.json, training.json) and checks its task.
 * @param team True for the networks of a team (agents.max above 1), false for one agent.
 */
ProjectNetworks ReadProject(std::filesystem::path const& folder, std::uint64_t expectedContract, bool team = false)
{
    ppokit::schema::Project files;
    files.root = folder;
    ProjectNetworks project;
    project.folder = folder;
    project.task = ppokit::schema::LoadTaskSchema(files.Task());
    if (ppokit::schema::SemanticHash(project.task) != expectedContract)
    {
#if defined(PPOKIT_DYNAMIC_GRAPH)
        throw std::runtime_error(files.Task().string() + ": bound graph task contract differs from task.json");
#else
        throw std::runtime_error(files.Task().string() + " is not the task this network DLL was built for ("
            + std::string(Layout::Name) + "): rebuild the DLL");
#endif
    }
    if ((project.task.maximumAgents > 1) != team)
    {
        throw std::runtime_error(files.Task().string() + (team ? ": a team learner needs agents.max above 1"
                                                               : ": a team task has no single-agent networks"));
    }
#if defined(PPOKIT_PROGRAM_REGISTRY)
    // Initialize the module's registry once; multiple projects can open this DLL concurrently.
    static std::once_flag registryOnce;
    std::call_once(registryOnce, [] {
        ppokit::component::SetKnownModules(ppokit::schema::ReadProgramRegistry(PPOKIT_PROGRAM_REGISTRY));
    });
#endif
    project.graphs = ppokit::schema::LoadBlockGraph(files.Network(), project.task);
    if (std::filesystem::exists(files.Training()))
    {
        project.plan = ppokit::schema::LoadTrainingPlan(files.Training());
    }
    project.identity = ppokit::schema::ArtifactIdentityOf(project.task, project.graphs);
    return project;
}

/** @brief What plays a policy file: the actor of network.json, whatever the algorithm that taught it. */
Learner MakePolicy(ProjectNetworks const& project)
{
    Learner learner(ppokit::schema::BuildGraph(project.graphs.actor), ppokit::schema::BuildGraph(project.graphs.critic),
        ppokit::schema::MakePolicyLayout(project.graphs, project.task),
        ppokit::core::InferenceSettings(project.plan.Settings()),
        project.task.observation.size, project.task.actionSize);
    learner.SetSequenceLength(project.plan.SequenceLength());
    learner.PrepareForInference();
    return learner;
}

ppokit::algorithms::AlgorithmSetup SetupOf(ProjectNetworks const& project)
{
    return {project.task, project.graphs, project.plan, project.folder};
}

/** @brief The seed the caller asks for in place of the one of training.json. */
void SetSeed(ppokit::schema::TrainingPlan& plan, std::uint64_t seed)
{
    if (seed == 0) return;
    auto const value = static_cast<double>(static_cast<std::uint32_t>(seed));
    plan.ppo.Set(ppokit::core::PpoParameter::Seed, value);
    plan.dqn.Set(ppokit::core::DqnParameter::Seed, value);
    plan.sac.Set(ppokit::core::SacParameter::Seed, value);
    plan.imitation.Set(ppokit::core::ImitationParameter::Seed, value);
}

void CopyError(std::string const& message, char* error, std::size_t errorSize) noexcept
{
    if (error != nullptr && errorSize > 0)
    {
        std::snprintf(error, errorSize, "%s", message.c_str());
    }
}

/** @brief Runs `body`; an exception becomes return code 1 and `error`. */
template<typename Body>
int Guarded(std::string& error, Body&& body) noexcept
{
    try
    {
        body();
        return 0;
    }
    catch (std::exception const& failure)
    {
        error = failure.what();
    }
    catch (...)
    {
        error = "unknown exception";
    }
    return 1;
}

ppokit::runtime::StepEnd ToStepEnd(std::uint32_t end)
{
    switch (end)
    {
    case PPOKIT_STEP_RUNNING:
        return ppokit::runtime::StepEnd::Running;
    case PPOKIT_STEP_TERMINATED:
        return ppokit::runtime::StepEnd::Terminated;
    case PPOKIT_STEP_TRUNCATED:
        return ppokit::runtime::StepEnd::Truncated;
    default:
        throw std::invalid_argument("unknown step end " + std::to_string(end));
    }
}

#if defined(PPOKIT_DYNAMIC_GRAPH)
/** @brief Created only on request, once the learner and its graphs have their final addresses. */
struct LearnerProbes final
{
    LearnerProbes(SingleAgentAlgorithm& learner, std::uint32_t interval)
        : every(interval), actor(learner.ActorProbes()), critic(learner.CriticProbes())
    {
        // Graph topology is fixed at creation. Count queries need no allocation, even on failure.
        std::size_t const actors = actor.Summary().size();
        std::size_t const critics = critic ? critic->Summary().size() : 0;
        if (actors > UINT32_MAX || critics > UINT32_MAX - actors)
        {
            throw std::length_error("too many blocks for PPO probes");
        }
        count = static_cast<std::uint32_t>(actors + critics);
    }

    /** @brief Build the summaries on first read, keeping borrowed strings stable across queries. */
    void Read(std::uint32_t index, PpokitBlockProbe& output)
    {
        if (!cached)
        {
            actorSummary = actor.Summary();
            if (critic) criticSummary = critic->Summary();
            cached = true;
        }
        bool const fromActor = index < actorSummary.size();
        auto const& probe = fromActor ? actorSummary[index] : criticSummary[index - actorSummary.size()];
        output = PpokitBlockProbe{fromActor ? "actor" : "critic", probe.block.c_str(), probe.type.c_str(),
            probe.samples, probe.mean, probe.deviation, probe.minimum, probe.maximum, probe.deadShare,
            probe.saturatedShare, probe.hasGradient ? 1 : 0, probe.gradientNorm};
    }

    std::uint32_t every;
    std::uint32_t count = 0;
    ppokit::graph::GraphProbes actor;
    std::optional<ppokit::graph::GraphProbes> critic;
    std::vector<ppokit::runtime::BlockProbe> actorSummary;
    std::vector<ppokit::runtime::BlockProbe> criticSummary;
    bool ready = false;
    bool cached = false;
};

/** @brief The step ends of a team learner's environments, as the learner reads them. */
void ReadStepEnds(std::uint32_t const* ends, std::vector<ppokit::runtime::StepEnd>& converted)
{
    for (std::size_t environment = 0; environment < converted.size(); ++environment)
    {
        converted[environment] = ToStepEnd(ends[environment]);
    }
}

/** @brief How the rollouts of `algorithm` are shared. @throws std::logic_error when they are not. */
template<typename Algorithm>
ppokit::collection::RolloutSharing& SharingOf(Algorithm& algorithm)
{
    ppokit::collection::RolloutSharing* const sharing = algorithm.Sharing();
    if (sharing == nullptr)
    {
        throw std::logic_error("training.json: sharing the environments between collectors is for \"ppo\" and \"mappo\", with "
                               "\"random\": \"per_environment\"");
    }
    return *sharing;
}

PpokitBytes BytesOf(std::string_view bytes) noexcept { return {bytes.data(), bytes.size()}; }

/** @brief Merges the segments of a call. A null one is empty, which the merge refuses. */
void MergeSegments(ppokit::collection::RolloutSharing& sharing, PpokitBytes const* segments, std::uint32_t count)
{
    std::vector<std::string_view> views;
    views.reserve(count);
    for (std::uint32_t index = 0; index < count; ++index)
    {
        views.emplace_back(static_cast<char const*>(segments[index].data), segments[index].data == nullptr ? 0 : segments[index].size);
    }
    sharing.Merge(views);
}
#endif

} // namespace

struct PpokitPolicy final
{
    ProjectNetworks project;
    Learner learner;
    std::string error;
};

struct PpokitLearner final
{
    ProjectNetworks project;
    std::unique_ptr<SingleAgentAlgorithm> algorithm;
    mutable std::string error;
#if defined(PPOKIT_DYNAMIC_GRAPH)
    // Readers share the lazy summaries and the error string, even when probes are disabled.
    mutable std::mutex probeReadMutex;
    std::unique_ptr<LearnerProbes> probes;
    /** @brief Threads of the updates (ppokit_learner_set_threads); none until the host asks. */
    std::unique_ptr<ppokit::runtime::UpdateThreads> threads;
#endif
};

#if defined(PPOKIT_DYNAMIC_GRAPH)
/** @brief A team's actor for inference: the team learner of the project, with a one-step rollout. */
struct PpokitTeamPolicy final
{
    explicit PpokitTeamPolicy(ProjectNetworks networks)
        : project(std::move(networks)),
          learner(project.task, project.graphs, ppokit::core::InferenceSettings(project.plan.Settings()), 1, 1,
              project.plan.SequenceLength())
    {
        learner.Models().Actor().PrepareForInference();
        learner.Models().Critic().PrepareForInference();
    }

    ProjectNetworks project;
    ppokit::graph::TeamGraphLearner learner;
    std::string error;
};

struct PpokitTeamLearner final
{
    explicit PpokitTeamLearner(ProjectNetworks networks)
        : project(std::move(networks)),
          algorithm(ppokit::algorithms::MakeTeam(SetupOf(project))), ends(algorithm->Environments())
    {
        if (project.plan.probeEvery != 0)
        {
            actorProbes = std::make_unique<ppokit::graph::GraphProbes>(algorithm->ActorProbes());
            criticProbes = std::make_unique<ppokit::graph::GraphProbes>(algorithm->CriticProbes());
            ScheduleProbes();
        }
    }

    /** @brief Enable probes for the next scheduled update, after creation or resume. */
    void ScheduleProbes() noexcept
    {
        bool const enabled = project.plan.probeEvery != 0
            && algorithm->Updates() % project.plan.probeEvery == project.plan.probeEvery - 1;
        if (enabled)
        {
            actorProbes->Reset();
            criticProbes->Reset();
        }
        algorithm->SetProbes(enabled ? actorProbes.get() : nullptr, enabled ? criticProbes.get() : nullptr);
        probing = enabled;
    }

    /** @brief Preserve the completed update's probe results before scheduling the next one, and offer its diagnostics. */
    void FinishUpdate()
    {
        diagnosticReady = diagnostics && diagnostics->Due(algorithm->Updates() - 1);
        actorSummary.clear();
        criticSummary.clear();
        if (probing)
        {
            actorSummary = actorProbes->Summary();
            criticSummary = criticProbes->Summary();
        }
        ScheduleProbes();
    }

    ProjectNetworks project;
    std::unique_ptr<ppokit::runtime::TeamDiagnostics> diagnostics;
    std::string diagnosticJson;
    bool diagnosticReady = false;
    std::unique_ptr<ppokit::algorithms::TeamAlgorithm> algorithm;
    std::unique_ptr<ppokit::graph::GraphProbes> actorProbes;
    std::unique_ptr<ppokit::graph::GraphProbes> criticProbes;
    std::vector<ppokit::runtime::BlockProbe> actorSummary;
    std::vector<ppokit::runtime::BlockProbe> criticSummary;
    bool probing = false;
    /** @brief The step end of each environment, converted for the learner at each Observe. */
    std::vector<ppokit::runtime::StepEnd> ends;
    /** @brief Threads of the updates (ppokit_team_learner_set_threads); none until the host asks. */
    std::unique_ptr<ppokit::runtime::UpdateThreads> threads;
    /** @brief Message of the last failed call; also set by the const probe query. */
    mutable std::string error;
};

struct PpokitCollector final
{
    std::unique_ptr<ppokit::collection::Collector> collector;
    /** @brief The step end of each environment, converted at each Observe. */
    std::vector<ppokit::runtime::StepEnd> ends;
    std::string error;
};
#endif

extern "C" {

PPOKIT_NETWORK_EXPORT void ppokit_network_info(PpokitNetworkInfo* info)
{
    info->abi = PPOKIT_NETWORK_ABI;
    info->agentCapacity = 1;
#if defined(PPOKIT_DYNAMIC_GRAPH)
    info->observationSize = 0;
    info->actionSize = 0;
    info->task = nullptr;
    info->backend = PPOKIT_GRAPH_DYNAMIC_BACKEND;
#else
    info->observationSize = static_cast<std::uint32_t>(ObservationSize);
    info->actionSize = static_cast<std::uint32_t>(ActionSize);
    info->task = Layout::Name;
    info->backend = "graph";
#endif
}

#if defined(PPOKIT_DYNAMIC_GRAPH)
PPOKIT_NETWORK_EXPORT PpokitPolicy* ppokit_graph_policy_open(char const* project, char const* policyFile,
    std::uint64_t expectedContract, char* error, std::size_t errorSize)
#else
PPOKIT_NETWORK_EXPORT PpokitPolicy* ppokit_policy_open(char const* project, char const* policyFile, char* error,
    std::size_t errorSize)
#endif
{
#if !defined(PPOKIT_DYNAMIC_GRAPH)
    constexpr auto expectedContract = Layout::SemanticHash;
#endif
    try
    {
        ProjectNetworks networks = ReadProject(project, expectedContract);
        Learner learner = MakePolicy(networks);
        learner.LoadPolicy(policyFile, networks.identity);
        return new PpokitPolicy{std::move(networks), std::move(learner), {}};
    }
    catch (std::exception const& failure)
    {
        CopyError(failure.what(), error, errorSize);
    }
    return nullptr;
}

PPOKIT_NETWORK_EXPORT int ppokit_policy_act(PpokitPolicy* policy, float const* observation, float* action,
    int deterministic)
{
    return Guarded(policy->error, [&] {
        if (deterministic != 0)
        {
            policy->learner.Mean(observation, action);
        }
        else
        {
            double logProbability = 0.0;
            double value = 0.0;
            policy->learner.Decide(observation, action, logProbability, value);
        }
    });
}

PPOKIT_NETWORK_EXPORT int ppokit_policy_reset(PpokitPolicy* policy)
{
    return Guarded(policy->error, [&] { policy->learner.StartEpisodes(); });
}

PPOKIT_NETWORK_EXPORT char const* ppokit_policy_error(PpokitPolicy const* policy)
{
    return policy->error.c_str();
}

PPOKIT_NETWORK_EXPORT void ppokit_policy_close(PpokitPolicy* policy)
{
    delete policy;
}

#if defined(PPOKIT_DYNAMIC_GRAPH)
PPOKIT_NETWORK_EXPORT PpokitLearner* ppokit_graph_learner_create(char const* project, std::uint64_t seed,
    std::uint64_t expectedContract, char* error, std::size_t errorSize)
#else
PPOKIT_NETWORK_EXPORT PpokitLearner* ppokit_learner_create(char const* project, std::uint64_t seed, char* error,
    std::size_t errorSize)
#endif
{
#if !defined(PPOKIT_DYNAMIC_GRAPH)
    constexpr auto expectedContract = Layout::SemanticHash;
#endif
    try
    {
        ProjectNetworks networks = ReadProject(project, expectedContract);
        SetSeed(networks.plan, seed);
        std::unique_ptr<SingleAgentAlgorithm> algorithm = ppokit::algorithms::MakeSingleAgent(SetupOf(networks));
        return new PpokitLearner{std::move(networks), std::move(algorithm), {}};
    }
    catch (std::exception const& failure)
    {
        CopyError(failure.what(), error, errorSize);
    }
    return nullptr;
}

PPOKIT_NETWORK_EXPORT std::uint32_t ppokit_learner_environments(PpokitLearner const* learner)
{
    return static_cast<std::uint32_t>(learner->algorithm->Environments());
}

PPOKIT_NETWORK_EXPORT int ppokit_learner_decide(PpokitLearner* learner, std::uint32_t environment,
    float const* observation, float* action, double* logProbability, double* value)
{
    return Guarded(learner->error, [&] {
        learner->algorithm->Decide(observation, action, *logProbability, *value, environment);
    });
}

PPOKIT_NETWORK_EXPORT int ppokit_learner_value(PpokitLearner* learner, std::uint32_t environment,
    float const* observation, double* value)
{
    return Guarded(learner->error, [&] { *value = learner->algorithm->Value(observation, environment); });
}

PPOKIT_NETWORK_EXPORT int ppokit_learner_decide_all(PpokitLearner* learner, float const* const* observations,
    float* const* actions, double* logProbabilities, double* values)
{
    return Guarded(learner->error, [&] {
        learner->algorithm->DecideAll(observations, actions, logProbabilities, values);
    });
}

PPOKIT_NETWORK_EXPORT int ppokit_learner_value_all(PpokitLearner* learner, std::uint32_t count,
    std::uint32_t const* environments, float const* const* observations, double* values)
{
    return Guarded(learner->error,
        [&] { learner->algorithm->ValueAll(environments, observations, values, count); });
}

PPOKIT_NETWORK_EXPORT int ppokit_learner_append(PpokitLearner* learner, std::uint32_t environment,
    PpokitTransition const* transition)
{
    return Guarded(learner->error, [&] {
        learner->algorithm->Append({transition->observation, transition->action, transition->logProbability,
                                       transition->value, transition->reward, transition->nextValue,
                                       ToStepEnd(transition->end)},
            environment);
    });
}

PPOKIT_NETWORK_EXPORT int ppokit_learner_restart_episode(PpokitLearner* learner)
{
    return Guarded(learner->error, [&] {
        if (learner->algorithm->Recurrent() && learner->algorithm->Collected() != 0)
        {
            // The steps already collected would run, without an end between them, into the
            // new episodes: the update would replay them from states the collection never had.
            throw std::logic_error(
                "PPOKit graph learner: restarting the episodes of a network with memory requires an empty rollout "
                "(update boundary)");
        }
        learner->algorithm->StartEpisodes();
    });
}

PPOKIT_NETWORK_EXPORT int ppokit_learner_full(PpokitLearner const* learner)
{
    return learner->algorithm->Full() ? 1 : 0;
}

PPOKIT_NETWORK_EXPORT int ppokit_learner_update(PpokitLearner* learner, PpokitUpdateStatistics* statistics)
{
    return Guarded(learner->error, [&] {
#if defined(PPOKIT_DYNAMIC_GRAPH)
        auto* probes = learner->probes.get();
        bool due = false;
        if (probes != nullptr)
        {
            // Use the live counter, including after a checkpoint load. Update resets the
            // attached accumulators before training. A failed update publishes nothing.
            probes->ready = false;
            probes->cached = false;
            due = learner->algorithm->Updates() % probes->every == probes->every - 1;
            learner->algorithm->SetProbes(due ? &probes->actor : nullptr, due && probes->critic ? &*probes->critic : nullptr);
        }
#endif
        ppokit::core::UpdateStatistics const result = learner->algorithm->Update();
#if defined(PPOKIT_DYNAMIC_GRAPH)
        if (due)
        {
            probes->ready = true;
        }
#endif
        statistics->updates = result.updates;
        statistics->policyLoss = result.policyLoss;
        statistics->valueLoss = result.valueLoss;
        statistics->entropy = result.entropy;
        statistics->approximateKl = result.approximateKl;
        statistics->clipFraction = result.clipFraction;
        statistics->explainedVariance = result.explainedVariance;
        statistics->actorKlSkips = result.actorKlSkips;
        statistics->actorGradientNorm = result.actorGradientNorm;
        statistics->criticGradientNorm = result.criticGradientNorm;
        statistics->actorLearningRate = result.actorLearningRate;
        statistics->criticLearningRate = result.criticLearningRate;
        statistics->entropyCoefficient = result.entropyCoefficient;
        statistics->valueClipFraction = result.valueClipFraction;
        statistics->valueMean = result.valueMean;
        statistics->valueDeviation = result.valueDeviation;
        statistics->normalizationKl = result.normalizationKl;
    });
}

PPOKIT_NETWORK_EXPORT int ppokit_learner_save(PpokitLearner* learner, char const* trainingFile, char const* policyFile)
{
    return Guarded(learner->error, [&] {
        if (trainingFile != nullptr)
        {
            // The rollout of a failed update is not part of the state: SaveTraining writes update N, the last completed one.
            if (learner->algorithm->Collected() != 0 && !learner->algorithm->UpdateFailed())
            {
                throw std::logic_error("PPOKit graph learner: training checkpoint requires an empty rollout (update boundary)");
            }
            learner->algorithm->SaveTraining(trainingFile, learner->project.identity);
        }
        if (policyFile != nullptr)
        {
            learner->algorithm->SavePolicy(policyFile, learner->project.identity);
        }
    });
}

PPOKIT_NETWORK_EXPORT int ppokit_learner_load(PpokitLearner* learner, char const* trainingFile)
{
    return Guarded(learner->error, [&] {
        if (learner->algorithm->Collected() != 0)
        {
            throw std::logic_error("PPOKit graph learner: loading training state requires an empty rollout (update boundary)");
        }
        learner->algorithm->LoadTraining(trainingFile, learner->project.identity);
#if defined(PPOKIT_DYNAMIC_GRAPH)
        if (learner->probes)
        {
            learner->probes->ready = false;
        }
#endif
    });
}

PPOKIT_NETWORK_EXPORT std::uint64_t ppokit_learner_updates(PpokitLearner const* learner)
{
    return learner->algorithm->Updates();
}

PPOKIT_NETWORK_EXPORT char const* ppokit_learner_error(PpokitLearner const* learner)
{
    return learner->error.c_str();
}

PPOKIT_NETWORK_EXPORT void ppokit_learner_destroy(PpokitLearner* learner)
{
    delete learner;
}

#if defined(PPOKIT_DYNAMIC_GRAPH)
PPOKIT_NETWORK_EXPORT int ppokit_learner_set_probe_interval_v1(PpokitLearner* learner, std::uint32_t every)
{
    if (learner == nullptr)
    {
        return 1;
    }
    return Guarded(learner->error, [&] {
        // Prepare both probes before withdrawing the old ones. Zero opts out entirely.
        std::unique_ptr<LearnerProbes> next;
        if (every != 0)
        {
            next = std::make_unique<LearnerProbes>(*learner->algorithm, every);
        }
        learner->algorithm->SetProbes(nullptr, nullptr);
        learner->probes = std::move(next);
    });
}

PPOKIT_NETWORK_EXPORT std::uint32_t ppokit_learner_probe_count_v1(PpokitLearner const* learner)
{
    return learner != nullptr && learner->probes && learner->probes->ready ? learner->probes->count : 0;
}

PPOKIT_NETWORK_EXPORT int ppokit_learner_probe_v1(PpokitLearner const* learner, std::uint32_t index,
    PpokitBlockProbe* output)
{
    if (learner == nullptr)
    {
        return 1;
    }
    try
    {
        // Keep allocations on the read path. A summary failure cannot undo an already committed update.
        std::lock_guard<std::mutex> lock(learner->probeReadMutex);
        return Guarded(learner->error, [&] {
            if (output == nullptr || index >= ppokit_learner_probe_count_v1(learner))
            {
                throw std::invalid_argument("invalid PPO probe output or index");
            }
            learner->probes->Read(index, *output);
        });
    }
    catch (...)
    {
        // A failed lock cannot safely publish an error to the shared handle.
        return 1;
    }
}

PPOKIT_NETWORK_EXPORT int ppokit_learner_set_threads(PpokitLearner* learner, std::uint32_t threads)
{
    return Guarded(learner->error, [&] {
        // The learner must never keep threads that are gone: withdrawn first, offered once made.
        learner->algorithm->SetParallel(nullptr);
        learner->threads = std::make_unique<ppokit::runtime::UpdateThreads>(ppokit::runtime::UpdateThreadCount(threads));
        learner->algorithm->SetParallel(learner->threads->Parallel());
    });
}

PPOKIT_NETWORK_EXPORT int ppokit_team_learner_set_threads(PpokitTeamLearner* learner, std::uint32_t threads)
{
    return Guarded(learner->error, [&] {
        learner->algorithm->SetParallel(nullptr);
        learner->threads = std::make_unique<ppokit::runtime::UpdateThreads>(ppokit::runtime::UpdateThreadCount(threads));
        learner->algorithm->SetParallel(learner->threads->Parallel());
    });
}

PPOKIT_NETWORK_EXPORT PpokitTeamPolicy* ppokit_graph_team_policy_open(char const* project, char const* policyFile,
    std::uint64_t expectedContract, char* error, std::size_t errorSize)
{
    try
    {
        ProjectNetworks networks = ReadProject(project, expectedContract, true);
        auto policy = std::make_unique<PpokitTeamPolicy>(std::move(networks));
        policy->learner.LoadPolicy(policyFile, policy->project.identity);
        return policy.release();
    }
    catch (std::exception const& failure)
    {
        CopyError(failure.what(), error, errorSize);
    }
    return nullptr;
}

PPOKIT_NETWORK_EXPORT int ppokit_team_policy_act(PpokitTeamPolicy* policy, float const* observations,
    std::uint8_t const* available, float* actions)
{
    return Guarded(policy->error, [&] { policy->learner.Act(observations, available, actions, true); });
}

PPOKIT_NETWORK_EXPORT int ppokit_team_policy_reset(PpokitTeamPolicy* policy)
{
    return Guarded(policy->error, [&] { policy->learner.StartEpisodes(); });
}

PPOKIT_NETWORK_EXPORT char const* ppokit_team_policy_error(PpokitTeamPolicy const* policy)
{
    return policy->error.c_str();
}

PPOKIT_NETWORK_EXPORT void ppokit_team_policy_close(PpokitTeamPolicy* policy)
{
    delete policy;
}

PPOKIT_NETWORK_EXPORT PpokitTeamLearner* ppokit_graph_team_learner_create(char const* project, std::uint64_t seed,
    std::uint64_t expectedContract, char* error, std::size_t errorSize)
{
    try
    {
        ProjectNetworks networks = ReadProject(project, expectedContract, true);
        SetSeed(networks.plan, seed);
        return new PpokitTeamLearner(std::move(networks));
    }
    catch (std::exception const& failure)
    {
        CopyError(failure.what(), error, errorSize);
    }
    return nullptr;
}

PPOKIT_NETWORK_EXPORT std::uint32_t ppokit_team_learner_environments(PpokitTeamLearner const* learner)
{
    return static_cast<std::uint32_t>(learner->algorithm->Environments());
}

PPOKIT_NETWORK_EXPORT int ppokit_team_learner_act(PpokitTeamLearner* learner, float const* const* observations,
    std::uint8_t const* const* available, float* const* actions, int deterministic)
{
    return Guarded(learner->error, [&] {
        if (!deterministic) learner->diagnosticReady = false;
        learner->algorithm->Act(observations, available, actions, deterministic != 0);
    });
}

PPOKIT_NETWORK_EXPORT int ppokit_team_learner_observe(PpokitTeamLearner* learner,
    float const* const* observations, std::uint8_t const* const* available, double const* const* rewards,
    std::uint32_t const* ends, int* updated)
{
    return Guarded(learner->error, [&] {
        ReadStepEnds(ends, learner->ends);
        *updated = learner->algorithm->Observe(observations, available, rewards, learner->ends.data()) ? 1 : 0;
        if (*updated != 0)
        {
            learner->FinishUpdate();
        }
    });
}

PPOKIT_NETWORK_EXPORT int ppokit_team_learner_restart_episode(PpokitTeamLearner* learner)
{
    return Guarded(learner->error, [&] { learner->algorithm->RestartEpisode(); });
}

PPOKIT_NETWORK_EXPORT int ppokit_team_learner_statistics(PpokitTeamLearner const* learner,
    PpokitUpdateStatistics* statistics)
{
    ppokit::runtime::TeamUpdateStatistics const& last = learner->algorithm->LastUpdate();
    *statistics = PpokitUpdateStatistics{};
    statistics->updates = learner->algorithm->Updates();
    statistics->policyLoss = last.policyLoss;
    statistics->valueLoss = last.valueLoss;
    statistics->entropy = last.entropy;
    statistics->approximateKl = last.approximateKl;
    statistics->clipFraction = last.clipFraction;
    statistics->explainedVariance = last.explainedVariance;
    statistics->actorKlSkips = last.actorKlSkips;
    statistics->advantageAbsMean = last.advantageAbsMean;
    statistics->actionStdMean = last.actionStdMean;
    statistics->learnableRows = last.learnableRows;
    statistics->criticRows = last.criticRows;
    ppokit::graph::TeamOptimizerReport const& optimizer = learner->algorithm->LastOptimization();
    statistics->actorGradientNorm = optimizer.actorGradientNorm;
    statistics->criticGradientNorm = optimizer.criticGradientNorm;
    statistics->actorLearningRate = optimizer.actorLearningRate;
    statistics->criticLearningRate = optimizer.criticLearningRate;
    statistics->entropyCoefficient = last.entropyCoefficient;
    statistics->valueClipFraction = last.valueClipFraction;
    statistics->valueMean = last.valueMean;
    statistics->valueDeviation = last.valueDeviation;
    statistics->normalizationKl = last.normalizationKl;
    return 0;
}

PPOKIT_NETWORK_EXPORT int ppokit_team_learner_settings(PpokitTeamLearner const* learner,
    PpokitTeamSettings* settings)
{
    ppokit::runtime::TeamPpoSettings const& team = learner->algorithm->Settings();
    settings->gamma = team.gamma;
    settings->lambda = team.lambda;
    settings->clip = team.clip;
    settings->entropyCoefficient = team.entropyCoefficient;
    settings->epochs = static_cast<std::uint32_t>(team.epochs);
    settings->minibatch = static_cast<std::uint32_t>(team.minibatch);
    settings->entropySchedule = static_cast<std::uint32_t>(team.entropySchedule);
    settings->valueNormalization = static_cast<std::uint32_t>(team.valueNormalization);
    settings->finalEntropyCoefficient = team.finalEntropyCoefficient;
    settings->entropyScheduleUpdates = team.entropyScheduleUpdates;
    settings->valueClip = team.valueClip;
    ppokit::core::PpoSettings const& schedule = learner->algorithm->ScheduleSettings();
    settings->learningRateSchedule = static_cast<std::uint32_t>(schedule.learningRateSchedule);
    settings->minimumActorLearningRate = schedule.minimumActorLearningRate;
    settings->maximumActorLearningRate = schedule.maximumActorLearningRate;
    return 0;
}

PPOKIT_NETWORK_EXPORT int ppokit_team_set_diagnostics_v1(PpokitTeamLearner* learner, std::uint32_t every,
    char const* roles, char const* identities)
{
    if (!learner || !roles || !identities) return 1;
    return Guarded(learner->error, [&] {
        std::unique_ptr<ppokit::runtime::TeamDiagnostics> next;
        if (every)
        {
            auto const& actor = learner->project.graphs.actor.blocks;
            bool const builtIn = std::none_of(actor.begin(), actor.end(),
                [](auto const& block) { return block.type == ppokit::schema::BlockType::Component; });
            next = std::make_unique<ppokit::runtime::TeamDiagnostics>(
                learner->project.task, every, roles, identities, builtIn);
        }
        learner->algorithm->SetDiagnostics(next.get());
        learner->diagnostics = std::move(next);
        learner->diagnosticReady = false;
    });
}

PPOKIT_NETWORK_EXPORT int ppokit_team_diagnostics_v1(PpokitTeamLearner* learner, char const** result)
{
    if (!learner || !result) return 1;
    return Guarded(learner->error, [&] {
        learner->diagnosticJson = learner->diagnosticReady
            ? ppokit::runtime::EncodeTeamReport(learner->diagnostics->Report()) : std::string{};
        *result = learner->diagnosticJson.c_str();
    });
}

PPOKIT_NETWORK_EXPORT std::uint32_t ppokit_team_learner_probe_count(PpokitTeamLearner const* learner)
{
    return static_cast<std::uint32_t>(learner->actorSummary.size() + learner->criticSummary.size());
}

PPOKIT_NETWORK_EXPORT int ppokit_team_learner_probe(PpokitTeamLearner const* learner, std::uint32_t index,
    PpokitBlockProbe* output)
{
    if (index >= ppokit_team_learner_probe_count(learner))
    {
        learner->error = "no probe " + std::to_string(index) + " in the last update";
        return 1;
    }
    bool const actor = index < learner->actorSummary.size();
    auto const& probe = actor ? learner->actorSummary[index] : learner->criticSummary[index - learner->actorSummary.size()];
    *output = PpokitBlockProbe{};
    output->network = actor ? "actor" : "critic";
    output->block = probe.block.c_str();
    output->type = probe.type.c_str();
    output->samples = probe.samples;
    output->mean = probe.mean;
    output->deviation = probe.deviation;
    output->minimum = probe.minimum;
    output->maximum = probe.maximum;
    output->deadShare = probe.deadShare;
    output->saturatedShare = probe.saturatedShare;
    output->hasGradient = probe.hasGradient ? 1 : 0;
    output->gradientNorm = probe.gradientNorm;
    return 0;
}

PPOKIT_NETWORK_EXPORT int ppokit_team_learner_save(PpokitTeamLearner* learner, char const* trainingFile,
    char const* policyFile)
{
    return Guarded(learner->error, [&] {
        if (trainingFile != nullptr)
        {
            learner->algorithm->SaveTraining(trainingFile, learner->project.identity);
        }
        if (policyFile != nullptr)
        {
            learner->algorithm->SavePolicy(policyFile, learner->project.identity);
        }
    });
}

PPOKIT_NETWORK_EXPORT int ppokit_team_learner_load(PpokitTeamLearner* learner, char const* trainingFile)
{
    return Guarded(learner->error, [&] {
        learner->algorithm->LoadTraining(trainingFile, learner->project.identity);
        learner->diagnosticReady = false;
        learner->actorSummary.clear();
        learner->criticSummary.clear();
        learner->ScheduleProbes();
    });
}

PPOKIT_NETWORK_EXPORT std::uint64_t ppokit_team_learner_updates(PpokitTeamLearner const* learner)
{
    return learner->algorithm->Updates();
}

PPOKIT_NETWORK_EXPORT char const* ppokit_team_learner_error(PpokitTeamLearner const* learner)
{
    return learner->error.c_str();
}

PPOKIT_NETWORK_EXPORT void ppokit_team_learner_destroy(PpokitTeamLearner* learner)
{
    delete learner;
}

PPOKIT_NETWORK_EXPORT int ppokit_learner_snapshot(PpokitLearner* learner, std::uint32_t first, std::uint32_t count,
    PpokitBytes* snapshot)
{
    return Guarded(learner->error, [&] { *snapshot = BytesOf(SharingOf(*learner->algorithm).Snapshot(first, count)); });
}

PPOKIT_NETWORK_EXPORT int ppokit_learner_merge(PpokitLearner* learner, PpokitBytes const* segments, std::uint32_t count)
{
    return Guarded(learner->error, [&] { MergeSegments(SharingOf(*learner->algorithm), segments, count); });
}

PPOKIT_NETWORK_EXPORT int ppokit_team_learner_snapshot(PpokitTeamLearner* learner, std::uint32_t first,
    std::uint32_t count, PpokitBytes* snapshot)
{
    return Guarded(learner->error, [&] { *snapshot = BytesOf(SharingOf(*learner->algorithm).Snapshot(first, count)); });
}

PPOKIT_NETWORK_EXPORT int ppokit_team_learner_merge(PpokitTeamLearner* learner, PpokitBytes const* segments,
    std::uint32_t count)
{
    return Guarded(learner->error, [&] {
        MergeSegments(SharingOf(*learner->algorithm), segments, count);
        // As after the first act of a rollout: the diagnostics of the update before are over.
        learner->diagnosticReady = false;
    });
}

PPOKIT_NETWORK_EXPORT int ppokit_team_learner_update(PpokitTeamLearner* learner)
{
    return Guarded(learner->error, [&] {
        learner->algorithm->Update();
        learner->FinishUpdate();
    });
}

PPOKIT_NETWORK_EXPORT PpokitCollector* ppokit_graph_collector_create(char const* project, std::uint32_t environments,
    std::uint64_t expectedContract, char* error, std::size_t errorSize)
{
    try
    {
        ppokit::schema::Project files;
        files.root = project;
        bool const team = ppokit::schema::LoadTaskSchema(files.Task()).maximumAgents > 1;
        ProjectNetworks const networks = ReadProject(project, expectedContract, team);
        ppokit::algorithms::AlgorithmSetup setup = SetupOf(networks);
        setup.collects = environments;
        auto handle = std::make_unique<PpokitCollector>();
        handle->collector = ppokit::algorithms::MakeCollector(setup);
        handle->ends.resize(environments);
        return handle.release();
    }
    catch (std::exception const& failure)
    {
        CopyError(failure.what(), error, errorSize);
    }
    return nullptr;
}

PPOKIT_NETWORK_EXPORT int ppokit_collector_load(PpokitCollector* collector, void const* snapshot, std::size_t size)
{
    return Guarded(collector->error,
        [&] { collector->collector->Load({static_cast<char const*>(snapshot), snapshot == nullptr ? 0 : size}); });
}

PPOKIT_NETWORK_EXPORT int ppokit_collector_restart_episode(PpokitCollector* collector)
{
    return Guarded(collector->error, [&] { collector->collector->RestartEpisode(); });
}

PPOKIT_NETWORK_EXPORT int ppokit_collector_act(PpokitCollector* collector, float const* const* observations,
    std::uint8_t const* const* available, float* const* actions)
{
    return Guarded(collector->error, [&] { collector->collector->Act(observations, available, actions); });
}

PPOKIT_NETWORK_EXPORT int ppokit_collector_observe(PpokitCollector* collector, float const* const* observations,
    std::uint8_t const* const* available, double const* const* rewards, std::uint32_t const* ends)
{
    return Guarded(collector->error, [&] {
        ReadStepEnds(ends, collector->ends);
        collector->collector->Observe(observations, available, rewards, collector->ends.data());
    });
}

PPOKIT_NETWORK_EXPORT int ppokit_collector_full(PpokitCollector const* collector)
{
    return collector->collector->Full() ? 1 : 0;
}

PPOKIT_NETWORK_EXPORT int ppokit_collector_segment(PpokitCollector* collector, PpokitBytes* segment)
{
    return Guarded(collector->error, [&] { *segment = BytesOf(collector->collector->Segment()); });
}

PPOKIT_NETWORK_EXPORT char const* ppokit_collector_error(PpokitCollector const* collector)
{
    return collector->error.c_str();
}

PPOKIT_NETWORK_EXPORT void ppokit_collector_destroy(PpokitCollector* collector)
{
    delete collector;
}
#endif

} // extern "C"
