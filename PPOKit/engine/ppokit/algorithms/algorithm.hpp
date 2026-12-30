// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/algorithms/algorithm.hpp
 * @brief What a learning algorithm is to the rest of PPOStudio.
 * @details The runner, the host library and the Studio collect steps, save, evaluate and show
 * a training without knowing how it learns. An algorithm is a class that implements
 * SingleAgentAlgorithm (one agent) or TeamAlgorithm (a team), and one entry of the registry
 * (ppokit/algorithms/registry.hpp), under the name training.json gives in "algorithm".
 *
 * Whatever the algorithm, a policy is the actor of network.json: SavePolicy writes the file
 * every other tool reads (evaluation, viewer, C export).
 */
#pragma once

#include "ppokit/artifacts/artifact.hpp"
#include "ppokit/collection/collection.hpp"
#include "ppokit/core/ppo_settings.hpp"
#include "ppokit/graph/parallel.hpp"
#include "ppokit/graph/probes.hpp"
#include "ppokit/graph/team_graph_models.hpp"
#include "ppokit/runtime/hosted_trainer.hpp"
#include "ppokit/runtime/step_end.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "ppokit/schema/train_schema.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>

namespace ppokit::algorithms {

/** @brief What an algorithm is built from: the files of the project. Read during the construction only. */
struct AlgorithmSetup final
{
    schema::TaskSchema const& task;
    schema::BlockGraphSchema const& graphs;
    schema::TrainingPlan const& plan;
    /** @brief Folder of the project, for an algorithm that reads more of it. */
    std::filesystem::path project{};
    /**
     * @brief Of a collector, which plays that many environments of the plan for as many steps each; 0 for
     *        a learner, which has them all.
     */
    std::size_t collects = 0;

    std::size_t Environments() const noexcept { return collects != 0 ? collects : plan.Environments(); }
    std::size_t RolloutSteps() const noexcept { return plan.RolloutSteps() / plan.Environments() * Environments(); }
};

/** @brief One step of experience, in the caller's memory. */
struct AlgorithmStep final
{
    float const* observation = nullptr;
    /** @brief As Decide wrote it. */
    float const* action = nullptr;
    /** @brief As Decide gave them. */
    double logProbability = 0.0;
    double value = 0.0;
    /** @brief Total (weighted) reward of the step. */
    double reward = 0.0;
    /** @brief What Value gave for the observation after the step; ignored on termination. */
    double nextValue = 0.0;
    runtime::StepEnd end = runtime::StepEnd::Running;
};

/**
 * @brief An algorithm that teaches one agent, from one or several environments stepped together.
 * @details The caller repeats: Decide for each environment, Value on the observation each step
 * led to (except after a termination), Append for each environment; then Update when Full. The
 * batched forms do what the calls in turn do. A failed Update throws and leaves the last good
 * networks: a SaveTraining then writes the state of the last completed update.
 */
class SingleAgentAlgorithm
{
public:
    SingleAgentAlgorithm() = default;
    SingleAgentAlgorithm(SingleAgentAlgorithm const&) = delete;
    SingleAgentAlgorithm& operator=(SingleAgentAlgorithm const&) = delete;
    virtual ~SingleAgentAlgorithm() = default;

    virtual std::size_t Environments() const noexcept = 0;
    /** @brief An action to learn from, explored as the algorithm does. */
    virtual void Decide(float const* observation, float* action, double& logProbability, double& value,
        std::size_t environment) = 0;
    /** @brief Decide for every environment, in environment order. */
    virtual void DecideAll(float const* const* observations, float* const* actions, double* logProbabilities,
        double* values) = 0;
    /** @brief The best action known, without exploration: what a saved policy plays. */
    virtual void Best(float const* observation, float* action) = 0;
    /** @brief The observation the step of `environment` led to; returns what AlgorithmStep::nextValue must hold. */
    virtual double Value(float const* observation, std::size_t environment) = 0;
    virtual void ValueAll(std::uint32_t const* environments, float const* const* observations, double* values,
        std::size_t count) = 0;
    virtual void Append(AlgorithmStep const& step, std::size_t environment) = 0;

    /** @brief Steps collected since the last update, and the number an update needs. */
    virtual std::size_t Collected() const noexcept = 0;
    virtual std::size_t StepsPerUpdate() const noexcept = 0;
    bool Full() const noexcept { return Collected() == StepsPerUpdate(); }
    /** @brief Learns from the collected steps, which are then forgotten. */
    virtual core::UpdateStatistics Update() = 0;
    virtual std::uint64_t Updates() const noexcept = 0;
    /** @brief True from an Update that failed until the next one that succeeds, or a load. */
    virtual bool UpdateFailed() const noexcept = 0;

    /** @brief True when a network remembers the steps of its episode. */
    virtual bool Recurrent() const noexcept = 0;
    /** @brief Every environment starts an episode. */
    virtual void StartEpisodes() = 0;

    virtual void SaveTraining(std::filesystem::path const& file, artifacts::ArtifactIdentity const& identity) = 0;
    virtual void SavePolicy(std::filesystem::path const& file, artifacts::ArtifactIdentity const& identity) = 0;
    /** @brief Resumes from a file of SaveTraining; the learner is unchanged on failure. */
    virtual void LoadTraining(std::filesystem::path const& file, artifacts::ArtifactIdentity const& expected) = 0;

    /**
     * @brief How others may play its rollouts (ppokit/collection/collection.hpp); null when they may not: with
     *        another algorithm, or when the environments share a generator (training.json "random").
     */
    virtual collection::RolloutSharing* Sharing() noexcept { return nullptr; }

    /** @brief Threads the updates may share their work between; null for the calling thread alone. */
    virtual void SetParallel(graph::Parallel* threads) noexcept = 0;

    /** @brief Probes for SetProbes; no critic probes for an algorithm that trains no critic. */
    virtual graph::GraphProbes ActorProbes() = 0;
    virtual std::optional<graph::GraphProbes> CriticProbes() = 0;
    /** @brief Probes the next updates measure; null for none. */
    virtual void SetProbes(graph::GraphProbes* actor, graph::GraphProbes* critic) noexcept = 0;
};

/**
 * @brief An algorithm that teaches a team, from one or several environments stepped together.
 * @details The caller repeats Act then Observe, which updates the networks when it has enough
 * steps. Buffers hold agents.max rows per environment (ppokit/network/network_abi.h).
 */
class TeamAlgorithm
{
public:
    TeamAlgorithm() = default;
    TeamAlgorithm(TeamAlgorithm const&) = delete;
    TeamAlgorithm& operator=(TeamAlgorithm const&) = delete;
    virtual ~TeamAlgorithm() = default;

    virtual std::size_t Environments() const noexcept = 0;
    virtual void Act(float const* const* observations, std::uint8_t const* const* available, float* const* actions,
        bool deterministic) = 0;
    /** @brief The steps the actions led to. @return True when they completed an update. */
    virtual bool Observe(float const* const* observations, std::uint8_t const* const* available,
        double const* const* rewards, runtime::StepEnd const* ends) = 0;
    virtual void RestartEpisode() = 0;

    /** @brief As SingleAgentAlgorithm::Sharing. */
    virtual collection::RolloutSharing* Sharing() noexcept { return nullptr; }
    /** @brief The update of a rollout that others played (RolloutSharing::Merge); it fails as that of Observe does. */
    virtual void Update() = 0;

    virtual std::uint64_t Updates() const noexcept = 0;
    virtual runtime::TeamUpdateStatistics const& LastUpdate() const noexcept = 0;
    virtual graph::TeamOptimizerReport const& LastOptimization() const noexcept = 0;
    virtual void SetDiagnostics(runtime::TeamDiagnostics* diagnostics) = 0;
    /** @brief The settings in force, for the journal of the run. */
    virtual runtime::TeamPpoSettings const& Settings() const noexcept = 0;
    virtual core::PpoSettings const& ScheduleSettings() const noexcept = 0;

    virtual void SaveTraining(std::filesystem::path const& file, artifacts::ArtifactIdentity const& identity) = 0;
    virtual void SavePolicy(std::filesystem::path const& file, artifacts::ArtifactIdentity const& identity) = 0;
    virtual void LoadTraining(std::filesystem::path const& file, artifacts::ArtifactIdentity const& expected) = 0;

    virtual void SetParallel(graph::Parallel* threads) noexcept = 0;
    virtual graph::GraphProbes ActorProbes() = 0;
    virtual graph::GraphProbes CriticProbes() = 0;
    virtual void SetProbes(graph::GraphProbes* actor, graph::GraphProbes* critic) noexcept = 0;
};

} // namespace ppokit::algorithms
