// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/algorithms/mappo_algorithm.hpp
 * @brief MAPPO for a team (ppokit/graph/team_graph_learner.hpp) as a TeamAlgorithm.
 */
#pragma once

#include "ppokit/algorithms/algorithm.hpp"
#include "ppokit/collection/team_exchange.hpp"
#include "ppokit/graph/team_graph_learner.hpp"

#include <optional>

namespace ppokit::algorithms {

class MappoAlgorithm final : public TeamAlgorithm
{
public:
    explicit MappoAlgorithm(AlgorithmSetup const& setup)
        : learner_(setup.task, setup.graphs, setup.plan.Settings(), setup.RolloutSteps(),
              setup.Environments(), setup.plan.SequenceLength())
    {
        if (setup.plan.randomPerEnvironment)
        {
            learner_.DrawPerEnvironment();
            exchange_.emplace(learner_, schema::ArtifactIdentityOf(setup.task, setup.graphs));
        }
    }

    std::size_t Environments() const noexcept override { return learner_.Environments(); }
    void Act(float const* const* observations, std::uint8_t const* const* available, float* const* actions,
        bool deterministic) override
    {
        learner_.Act(observations, available, actions, deterministic);
    }
    bool Observe(float const* const* observations, std::uint8_t const* const* available,
        double const* const* rewards, runtime::StepEnd const* ends) override
    {
        return learner_.Observe(observations, available, rewards, ends);
    }
    void RestartEpisode() override { learner_.RestartEpisode(); }
    void Update() override { learner_.Update(); }

    collection::RolloutSharing* Sharing() noexcept override { return Exchange(); }
    /** @brief Sharing, with the side of a collector; null when the environments share a generator. */
    collection::TeamExchange* Exchange() noexcept { return exchange_ ? &*exchange_ : nullptr; }
    /** @brief Observe only records from now on: for a collector (HostedTrainer::HoldRollout). */
    void HoldRollout() noexcept { learner_.HoldRollout(); }
    bool RolloutFull() const noexcept { return learner_.RolloutFull(); }

    std::uint64_t Updates() const noexcept override { return learner_.Updates(); }
    runtime::TeamUpdateStatistics const& LastUpdate() const noexcept override { return learner_.LastUpdate(); }
    graph::TeamOptimizerReport const& LastOptimization() const noexcept override { return learner_.LastOptimization(); }
    runtime::TeamPpoSettings const& Settings() const noexcept override { return learner_.Settings(); }
    core::PpoSettings const& ScheduleSettings() const noexcept override { return learner_.ScheduleSettings(); }

    void SaveTraining(std::filesystem::path const& file, artifacts::ArtifactIdentity const& identity) override
    {
        learner_.SaveTraining(file, identity);
    }
    void SavePolicy(std::filesystem::path const& file, artifacts::ArtifactIdentity const& identity) override
    {
        learner_.SavePolicy(file, identity);
    }
    void LoadTraining(std::filesystem::path const& file, artifacts::ArtifactIdentity const& expected) override
    {
        learner_.LoadTraining(file, expected);
    }

    void SetDiagnostics(runtime::TeamDiagnostics* diagnostics) override { learner_.SetDiagnostics(diagnostics); }
    void SetParallel(graph::Parallel* threads) noexcept override { learner_.SetParallel(threads); }
    graph::GraphProbes ActorProbes() override { return graph::GraphProbes(learner_.Models().Actor()); }
    graph::GraphProbes CriticProbes() override { return graph::GraphProbes(learner_.Models().Critic()); }
    void SetProbes(graph::GraphProbes* actor, graph::GraphProbes* critic) noexcept override
    {
        learner_.Models().SetProbes(actor, critic);
    }

private:
    graph::TeamGraphLearner learner_;
    std::optional<collection::TeamExchange> exchange_;
};

} // namespace ppokit::algorithms
