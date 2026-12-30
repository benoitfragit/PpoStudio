// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/algorithms/ppo_algorithm.hpp
 * @brief PPO for one agent (ppokit/graph/graph_learner.hpp) as a SingleAgentAlgorithm.
 */
#pragma once

#include "ppokit/algorithms/algorithm.hpp"
#include "ppokit/algorithms/starting_point.hpp"
#include "ppokit/collection/agent_exchange.hpp"
#include "ppokit/graph/graph_learner.hpp"
#include "ppokit/runtime/rollout.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ppokit::algorithms {

class PpoAlgorithm final : public SingleAgentAlgorithm
{
public:
    explicit PpoAlgorithm(AlgorithmSetup const& setup)
        : learner_(schema::BuildGraph(setup.graphs.actor), schema::BuildGraph(StateCritic(setup)),
              schema::MakePolicyLayout(setup.graphs, setup.task), setup.plan.Settings(), setup.task.observation.size,
              setup.task.actionSize),
          buffer_(setup.RolloutSteps(), setup.task.observation.size, setup.task.actionSize, setup.Environments())
    {
        learner_.SetSequenceLength(setup.plan.SequenceLength());
        learner_.ReserveEnvironments(setup.Environments());
        learner_.ReserveRollout(setup.RolloutSteps());
        if (setup.plan.randomPerEnvironment)
        {
            learner_.DrawPerEnvironment();
            exchange_.emplace(learner_, buffer_, schema::ArtifactIdentityOf(setup.task, setup.graphs));
        }
        row_.observation.resize(setup.task.observation.size);
        row_.action.resize(setup.task.actionSize);
        // A collector plays the policies it is sent.
        if (setup.plan.improvement.Asked() && setup.collects == 0)
        {
            learner_.LoadPolicy(StartingPolicy(setup), schema::ArtifactIdentityOf(setup.task, setup.graphs));
            if (learner_.GaussianHead() != nullptr)
                ResetDeviations(*learner_.GaussianHead(), learner_.Heads().gaussianAxes, setup);
            learner_.HoldActor(setup.plan.improvement.criticUpdates);
        }
    }

    std::size_t Environments() const noexcept override { return buffer_.Streams(); }

    void Decide(float const* observation, float* action, double& logProbability, double& value,
        std::size_t environment) override
    {
        learner_.Decide(observation, action, logProbability, value, environment);
    }

    void DecideAll(float const* const* observations, float* const* actions, double* logProbabilities,
        double* values) override
    {
        learner_.DecideAll(observations, actions, logProbabilities, values, buffer_.Streams());
    }

    void Best(float const* observation, float* action) override { learner_.Mean(observation, action); }

    double Value(float const* observation, std::size_t environment) override
    {
        return learner_.Value(observation, environment);
    }

    void ValueAll(std::uint32_t const* environments, float const* const* observations, double* values,
        std::size_t count) override
    {
        learner_.ValueAll(environments, observations, values, count);
    }

    void Append(AlgorithmStep const& step, std::size_t environment) override
    {
        std::copy_n(step.observation, row_.observation.size(), row_.observation.begin());
        std::copy_n(step.action, row_.action.size(), row_.action.begin());
        row_.logProbability = step.logProbability;
        row_.value = step.value;
        row_.reward = step.reward;
        row_.nextValue = step.nextValue;
        row_.end = step.end;
        buffer_.Append(row_, environment);
        if (learner_.Recurrent())
        {
            // Networks with a memory: the states this step started from, and whether it ended its episode.
            learner_.RecordStep(buffer_.Size() - 1, environment, row_.end);
        }
    }

    std::size_t Collected() const noexcept override { return buffer_.Size(); }
    std::size_t StepsPerUpdate() const noexcept override { return buffer_.Capacity(); }
    core::UpdateStatistics Update() override { return learner_.Update(buffer_); }
    std::uint64_t Updates() const noexcept override { return learner_.Updates(); }
    bool UpdateFailed() const noexcept override { return learner_.UpdateFailed(); }
    bool Recurrent() const noexcept override { return learner_.Recurrent(); }
    void StartEpisodes() override { learner_.StartEpisodes(); }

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

    collection::RolloutSharing* Sharing() noexcept override { return Exchange(); }
    /** @brief Sharing, with the side of a collector; null when the environments share a generator. */
    collection::AgentExchange* Exchange() noexcept { return exchange_ ? &*exchange_ : nullptr; }

    void SetParallel(graph::Parallel* threads) noexcept override { learner_.SetParallel(threads); }
    graph::GraphProbes ActorProbes() override { return learner_.ActorProbes(); }
    std::optional<graph::GraphProbes> CriticProbes() override { return learner_.CriticProbes(); }
    void SetProbes(graph::GraphProbes* actor, graph::GraphProbes* critic) noexcept override
    {
        learner_.SetProbes(actor, critic);
    }

private:
    /** @brief The critic, refused when it values an action: PPO needs the value of the state alone. */
    static schema::BlockNetworkSpec const& StateCritic(AlgorithmSetup const& setup)
    {
        std::string const input = schema::ActionInputOf(setup.graphs.critic);
        if (!input.empty())
        {
            throw std::invalid_argument("network.json: critic.nodes." + input + ".from: \"action\" is for the critic of "
                "SAC. PPO needs a critic that values the state alone: remove this input, or set \"algorithm\": \"sac\" in "
                "training.json");
        }
        return setup.graphs.critic;
    }

    graph::GraphLearnerCore learner_;
    runtime::DynamicRolloutBuffer buffer_;
    /** @brief The step being appended, allocated once. */
    runtime::DynamicTransition row_;
    std::optional<collection::AgentExchange> exchange_;
};

} // namespace ppokit::algorithms
