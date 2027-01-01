// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief SAC for one agent whose actions are continuous.
 * @details T. Haarnoja et al., "Soft Actor-Critic Algorithms and Applications" (arXiv:1812.05905), with the
 * conventions of Stable-Baselines3 2.9.2 (sac.py). The policy draws u = mean + exp(log_std) n, n a unit normal,
 * and plays a = tanh(u) in ]-1, 1[; task.json "map": "tanh" brings a between the bounds of the environment. With
 *
 *     log p(a|s) = sum over the actions of  -n^2 / 2 - log_std - log(2 pi) / 2 - log(1 - a^2 + 1e-6)
 *
 * a gradient step on B steps of the replay memory does, in this order:
 *
 *     H      = entropy_per_action x number of actions; alpha = exp(log_alpha)
 *     log_alpha descends  -mean(log_alpha (log p(a_pi|s) + H)), a_pi drawn for s (alpha above is the one before)
 *     y      = r + gamma (min(T1, T2)(s', a') - alpha log p(a'|s')), a' drawn for s';  y = r after a termination
 *     Q1, Q2 descend      1/2 (mean (Q1(s, a) - y)^2 + mean (Q2(s, a) - y)^2), one Adam for both
 *     actor descends      mean(alpha log p(a_pi|s) - min(Q1, Q2)(s, a_pi)), with the critics just updated
 *     T1, T2 = (1 - target_rate) T + target_rate Q
 *
 * An action of this algorithm is u: Decide writes it, a policy file plays the mean, and the program that steps the
 * environment applies the tanh (ppokit/schema/action_commands.hpp). The memory and the critics hold a. The critic
 * graph of network.json is built four times: Q1, Q2 and their targets T1, T2.
 *
 * As with DQN the replay memory is not saved: a resumed training fills it again before it learns, exploring with
 * its policy.
 *
 * A training may go on from a copy of a teacher (training.json "improve", schema::Improvement): the actor of the copy
 * plays instead of the random actions, and the demonstrations are the first steps of the replay memory, put back by a
 * resume. The critics, which know nothing yet, learn alone first: critic_updates x gradient_steps gradient steps on the
 * demonstrations, just before the first ones above; without demonstrations, the updates up to critic_updates leave the
 * actor and alpha as they are.
 */
#pragma once

#include "ppokit/algorithms/algorithm.hpp"
#include "ppokit/algorithms/replay_memory.hpp"
#include "ppokit/core/observation_normalizer.hpp"
#include "ppokit/core/sac_settings.hpp"
#include "ppokit/demonstrations/demonstrations.hpp"
#include "ppokit/graph/adam.hpp"
#include "ppokit/graph/graph.hpp"
#include "ppokit/graph/policy_layout.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <random>
#include <vector>

namespace ppokit::algorithms {

class SacAlgorithm final : public SingleAgentAlgorithm
{
public:
    /** @brief Added to 1 - a^2 before its logarithm, as Stable-Baselines3. */
    static constexpr double SquashEpsilon = 1e-6;
    /** @brief Largest random action, so that its u is finite. */
    static constexpr double LargestRandomAction = 1.0 - 1e-6;

    /** @throws std::invalid_argument for a task or a network SAC cannot learn, with what to change. */
    explicit SacAlgorithm(AlgorithmSetup const& setup);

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
    std::size_t StepsPerUpdate() const noexcept override { return settings_.Whole(core::SacParameter::RolloutSteps); }

    /** @brief gradient_steps minibatches of the replay memory; none until it holds the steps this session waits for. */
    core::UpdateStatistics Update() override;

    std::uint64_t Updates() const noexcept override { return updates_; }
    bool UpdateFailed() const noexcept override { return updateFailed_; }
    bool Recurrent() const noexcept override { return false; }
    void StartEpisodes() override { collection_.StartEpisodes(); }

    void SaveTraining(std::filesystem::path const& file, artifacts::ArtifactIdentity const& identity) override;
    void SavePolicy(std::filesystem::path const& file, artifacts::ArtifactIdentity const& identity) override;
    void LoadTraining(std::filesystem::path const& file, artifacts::ArtifactIdentity const& expected) override;

    void SetParallel(graph::Parallel* threads) noexcept override { parallel_ = threads; }
    graph::GraphProbes ActorProbes() override { return graph::GraphProbes(actor_); }
    /** @brief Those of the first critic. */
    std::optional<graph::GraphProbes> CriticProbes() override { return graph::GraphProbes(critics_[0].graph); }
    void SetProbes(graph::GraphProbes* actor, graph::GraphProbes* critic) noexcept override;

    /** @brief The weight of the entropy (alpha). */
    double Temperature() const noexcept;

    /** @brief For tests: the networks. `critic` is 0 or 1. */
    graph::Graph& Actor() noexcept { return actor_; }
    graph::Graph& Critic(std::size_t critic) noexcept { return critics_[critic].graph; }
    graph::Graph& Target(std::size_t critic) noexcept { return targets_[critic].graph; }
    /** @brief For tests: the steps it can learn from now. */
    std::size_t Remembered() const noexcept { return collection_.Memory().Size(); }

private:
    /**
     * @brief Rows sent through a graph at once: the result does not depend on it. The default minibatch: the
     *        forward pass of the actor then serves both the temperature and the step of the actor.
     */
    static constexpr std::size_t PassRows = 256;

    struct CriticNetwork final
    {
        explicit CriticNetwork(schema::BlockNetworkSpec const& network)
            : graph(schema::BuildGraph(network)), parameters(graph.Parameters())
        {
        }

        graph::Graph graph;
        std::vector<graph::Parameter*> parameters;
    };

    SacAlgorithm(AlgorithmSetup const& setup, graph::PolicyLayout layout);

    /** @brief Takes what "improve" gives. A training that resumes then reads its own networks over the copy. */
    void StartFrom(AlgorithmSetup const& setup);

    /** @brief The demonstrations, if any, in an empty memory. */
    void Remember();

    void RequireNetworks(graph::PolicyLayout const& layout) const;

    // --- Networks -----------------------------------------------------------------------------

    /** @brief A row a critic reads: the observation as the networks see it, then the action. */
    float* StateRow(std::size_t row) noexcept { return states_.data() + row * (observationSize_ + actions_); }

    void ReadStates(float const* const* observations, std::size_t count);

    /** @brief The policy for the rows of ReadStates: means_ and logDeviations_, in the order of the head. */
    void ForwardActor(std::size_t count);

    void ReadPolicy(float const* const* observations, std::size_t count);

    /** @brief Writes `action` after the observation of the row `row` of the pass. */
    void WriteAction(std::size_t row, double const* action) noexcept;

    void DecideRows(float const* const* observations, float* const* actions, double* logProbabilities, double* values,
        std::size_t count);

    // --- Learning -----------------------------------------------------------------------------

    /** @brief The actions drawn for the states of a minibatch, row after row. */
    struct Samples final
    {
        void Reserve(std::size_t rows, std::size_t actions)
        {
            noise.assign(rows * actions, 0.0);
            action.assign(rows * actions, 0.0);
            spread.assign(rows * actions, 0.0);
            logProbability.assign(rows, 0.0);
        }

        std::vector<double> noise;
        /** @brief tanh(u). */
        std::vector<double> action;
        /** @brief exp(log_std) n: the derivative of u with respect to log_std. */
        std::vector<double> spread;
        std::vector<double> logProbability;
    };

    struct Totals;

    void LearnOrRestore(core::UpdateStatistics& statistics);
    void Learn(core::UpdateStatistics& statistics);

    /** @brief The critics alone, on the demonstrations and what was played so far: what the policy they start from is worth. */
    void TeachCritics();

    /** @brief How much the policy explores, in an update that does not change it. */
    void CountPolicy(Totals& totals) const noexcept;

    /** @brief The steps of the minibatch and all its noise, in the documented order. */
    void Draw() noexcept;

    /** @brief The action drawn in the row `row` of the pass of the actor, for the row `at` of the minibatch. */
    void Sample(Samples& samples, std::size_t row, std::size_t at) noexcept;

    /** @brief What each step of the minibatch is worth: targetValues_. */
    void ReadTargets(double temperature);

    /** @brief The observations of the rows `first ..` of the minibatch, as the networks read them. */
    void ReadObservations(std::size_t first, std::size_t rows);

    /** @brief The actions of the policy for the observations of the minibatch. */
    void SampleActions();

    void StepTemperature();

    /** @brief Whether the last pass of the actor and the rows it read are those of the whole minibatch. */
    bool OnePass() const noexcept { return batch_.size() <= PassRows; }

    void StepCritics(graph::GraphProbes* probes, Totals& totals);
    double Clip(graph::Adam& optimizer) const;
    void StepActor(double temperature, graph::GraphProbes* probes, Totals& totals);

    /** @brief values_, and the derivative of the smaller one with respect to the actions of the pass: actionGradient_. */
    void DifferentiateValues(std::size_t rows);

    /** @brief The gradients of the loss of the actor for one row: that of its mean and that of its log_std. */
    void DifferentiatePolicy(std::size_t row, std::size_t at, double temperature) noexcept;

    void FollowCritics() noexcept;
    void Write(std::filesystem::path const& file, artifacts::ArtifactIdentity const& identity, artifacts::ArtifactKind kind);

    /** @brief A critic input that reads the action: its node, and its values in the action. */
    struct ActionInput final
    {
        graph::NodeId node;
        std::size_t offset;
        std::size_t size;
    };

    core::SacSettings settings_;
    std::size_t observationSize_;
    std::size_t actions_;
    graph::Graph actor_;
    std::array<CriticNetwork, 2> critics_;
    std::array<CriticNetwork, 2> targets_;
    /** @brief The head of actor_: its deviations, and their gradients. */
    graph::HeadNode* head_;
    graph::InputBinder actorInputs_;
    graph::InputBinder criticInputs_;
    core::ObservationNormalizer normalizer_;
    std::mt19937 random_;
    std::mt19937 randomAtLastUpdate_;
    std::vector<graph::Parameter*> actorParameters_;
    /** @brief Those of both critics, one after the other. */
    std::vector<graph::Parameter*> criticParameters_;
    graph::Parameter logTemperature_;
    graph::Adam actorOptimizer_;
    graph::Adam criticOptimizer_;
    graph::Adam temperatureOptimizer_;
    graph::Adam::UpdateBackup actorBackup_;
    graph::Adam::UpdateBackup criticBackup_;
    graph::Adam::UpdateBackup temperatureBackup_;
    std::array<std::vector<std::vector<float>>, 2> targetBackup_;
    ReplayCollection collection_;
    /** @brief Actions drawn uniformly so far: random_steps of them start a training. */
    std::size_t decided_ = 0;
    /** @brief Steps the replay memory holds before the first gradient step of this session. */
    std::size_t stepsBeforeLearning_ = settings_.StepsBeforeLearning();
    std::uint64_t updates_ = 0;
    /** @brief "improve": its demonstrations with their task, the gradient steps of TeachCritics, and the updates that leave the actor. */
    schema::TaskSchema task_;
    std::optional<demonstrations::Demonstrations> demonstrations_;
    std::size_t criticSteps_ = 0;
    bool updateFailed_ = false;
    graph::Parallel* parallel_ = nullptr;
    graph::GraphProbes* actorProbes_ = nullptr;
    graph::GraphProbes* criticProbes_ = nullptr;
    /** @brief The output of the head for each component of the action. */
    std::vector<std::size_t> componentOf_;
    std::vector<ActionInput> readsAction_;
    std::vector<std::size_t> actionInputs_;
    /** @brief The action of the step being appended. */
    std::vector<float> taken_;

    /** @brief The minibatch: steps of the replay memory, what they are worth, and the actions drawn for them. */
    std::vector<std::size_t> batch_;
    std::vector<double> targetValues_;
    Samples samples_;
    Samples followingSamples_;

    /** @brief The rows of the pass: what the networks read, and what they give. */
    std::vector<float> states_;
    std::array<float const*, PassRows> stateRows_{};
    std::array<float const*, PassRows> observationRows_{};
    std::array<std::size_t, PassRows> rowOf_{};
    float const* means_ = nullptr;
    float const* logDeviations_ = nullptr;
    std::array<std::vector<float>, 2> values_;
    std::vector<float> valueGradient_;
    std::vector<float> actionGradient_;
    std::vector<float> meanGradient_;
};

} // namespace ppokit::algorithms
