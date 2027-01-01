// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief DQN for one agent that chooses among a few actions.
 * @details V. Mnih et al., "Human-level control through deep reinforcement learning", Nature
 * 518 (2015), with the double targets of H. van Hasselt, A. Guez and D. Silver, "Deep
 * Reinforcement Learning with Double Q-learning", AAAI 2016 (arXiv:1509.06461).
 *
 * The actor graph of network.json is the Q network: the output of its categorical head for an
 * action is the return expected after it. The best action is the largest output, which is what
 * a policy file plays without exploration, so evaluation, viewer and C export read it as any
 * other policy. The critic graph is not used.
 *
 * Unlike PPO, the steps of former updates are learned from again: they stay in a replay
 * memory. That memory is not saved: a resumed training fills it again.
 */
#pragma once

#include "ppokit/algorithms/algorithm.hpp"
#include "ppokit/algorithms/replay_memory.hpp"
#include "ppokit/core/dqn_settings.hpp"
#include "ppokit/core/observation_normalizer.hpp"
#include "ppokit/graph/adam.hpp"
#include "ppokit/graph/graph.hpp"
#include "ppokit/graph/graph_learner.hpp"
#include "ppokit/graph/policy_layout.hpp"
#include "ppokit/heads/action_distribution.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <random>
#include <vector>

namespace ppokit::algorithms {

class DqnAlgorithm final : public SingleAgentAlgorithm
{
public:
    /** @throws std::invalid_argument for a task or a network DQN cannot learn, with the reason. */
    explicit DqnAlgorithm(AlgorithmSetup const& setup);

    std::size_t Environments() const noexcept override { return collection_.Environments(); }

    void Decide(float const* observation, float* action, double& logProbability, double& value,
        std::size_t environment) override;
    void DecideAll(float const* const* observations, float* const* actions, double* logProbabilities,
        double* values) override;
    void Best(float const* observation, float* action) override;

    /** @brief Keeps the observation for the step's Append. The value is not needed: 0. */
    double Value(float const* observation, std::size_t environment) override;

    void ValueAll(std::uint32_t const* environments, float const* const* observations, double* values,
        std::size_t count) override;
    void Append(AlgorithmStep const& step, std::size_t environment) override;

    std::size_t Collected() const noexcept override { return collection_.Collected(); }
    std::size_t StepsPerUpdate() const noexcept override { return settings_.Whole(core::DqnParameter::RolloutSteps); }

    /** @brief gradient_steps minibatches drawn from the replay memory. */
    core::UpdateStatistics Update() override;

    std::uint64_t Updates() const noexcept override { return updates_; }
    bool UpdateFailed() const noexcept override { return updateFailed_; }
    bool Recurrent() const noexcept override { return false; }
    void StartEpisodes() override { collection_.StartEpisodes(); }

    void SaveTraining(std::filesystem::path const& file, artifacts::ArtifactIdentity const& identity) override;
    void SavePolicy(std::filesystem::path const& file, artifacts::ArtifactIdentity const& identity) override;
    void LoadTraining(std::filesystem::path const& file, artifacts::ArtifactIdentity const& expected) override;

    void SetParallel(graph::Parallel* threads) noexcept override { parallel_ = threads; }
    graph::GraphProbes ActorProbes() override { return graph::GraphProbes(online_); }
    std::optional<graph::GraphProbes> CriticProbes() override { return std::nullopt; }
    void SetProbes(graph::GraphProbes* actor, graph::GraphProbes* /*critic*/) noexcept override { probes_ = actor; }

    /** @brief Outputs of the Q network for one observation, for tests: one value per action. */
    float const* Q(float const* observation);

private:
    /** @brief Rows sent through a graph at once: the result does not depend on it. */
    static constexpr std::size_t BatchRows = graph::GraphLearnerCore::DefaultBatchRows;

    DqnAlgorithm(AlgorithmSetup const& setup, graph::PolicyLayout layout);
    void RequireChoices() const;

    /** @brief Forward pass of `network` over `count` observations. */
    void Bind(graph::Graph& network, graph::InputBinder& inputs, float const* const* observations, std::size_t count);

    float const* QValues(graph::Graph const& network, std::size_t row) const noexcept;
    void BindActions(float const* values, float const* observation) noexcept;

    /** @brief The action the values prefer, among those the observation allows. */
    std::size_t Preferred(float const* values, float const* observation);

    void DecideRows(float const* const* observations, float* const* actions, double* logProbabilities, double* values,
        std::size_t count);
    void Learn(core::UpdateStatistics& statistics);

    /**
     * @brief The return each step of the batch should be worth: its reward, plus the discounted
     *        value of the best action after it. The value is always the target network's; the
     *        action is chosen by the online network with double targets.
     */
    void ReadTargets(std::size_t first, std::size_t count);

    struct Totals;

    /**
     * @brief Loss of the action taken: half the square of its error. With the Huber loss, straight
     *        beyond an error of 1: the gradient no longer grows with the error.
     */
    void AccumulateGradients(std::size_t first, std::size_t count, bool probed, Totals& totals);

    void CopyOnlineToTarget();
    void Write(std::filesystem::path const& file, artifacts::ArtifactIdentity const& identity, artifacts::ArtifactKind kind);

    core::DqnSettings settings_;
    std::size_t observationSize_;
    /** @brief The network that learns, and the one its targets come from: a copy made every target_every steps. */
    graph::Graph online_;
    graph::Graph target_;
    graph::InputBinder onlineInputs_;
    graph::InputBinder targetInputs_;
    heads::ActionDistribution<double> distribution_;
    std::size_t actions_;
    std::vector<float> noPreference_;
    core::ObservationNormalizer normalizer_;
    std::mt19937 random_;
    std::mt19937 randomAtLastUpdate_;
    std::vector<graph::Parameter*> onlineParameters_;
    std::vector<graph::Parameter*> targetParameters_;
    graph::Adam optimizer_;
    graph::Adam::UpdateBackup backup_;
    std::vector<std::vector<float>> targetBackup_;
    ReplayCollection collection_;
    ReplayMemory const& replay_;
    std::uint64_t gradientSteps_ = 0;
    std::uint64_t updates_ = 0;
    bool updateFailed_ = false;
    graph::Parallel* parallel_ = nullptr;
    graph::GraphProbes* probes_ = nullptr;
    /** @brief The minibatch: steps of the replay memory, and what they should be worth. */
    std::vector<std::size_t> batch_;
    std::vector<float> targets_;
    /** @brief Rows of the pass being prepared. */
    std::array<float const*, BatchRows> nextRows_{};
    std::array<std::size_t, BatchRows> nextOf_{};
    std::vector<float const*> rows_;
    std::vector<float> normalized_;
    std::vector<float> chosen_;
    std::vector<float> gradient_;
};

} // namespace ppokit::algorithms
