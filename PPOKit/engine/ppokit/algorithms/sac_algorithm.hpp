// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/algorithms/sac_algorithm.hpp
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
#include "ppokit/algorithms/starting_point.hpp"
#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/core/observation_normalizer.hpp"
#include "ppokit/core/sac_settings.hpp"
#include "ppokit/graph/adam.hpp"
#include "ppokit/graph/checkpoint_io.hpp"
#include "ppokit/graph/graph.hpp"
#include "ppokit/graph/graph_learner.hpp"
#include "ppokit/graph/policy_layout.hpp"
#include "ppokit/heads/gaussian.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <locale>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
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
    explicit SacAlgorithm(AlgorithmSetup const& setup)
        : SacAlgorithm(setup, schema::MakePolicyLayout(Learnable(setup).graphs, setup.task))
    {
    }

    std::size_t Environments() const noexcept override { return collection_.Environments(); }

    void Decide(float const* observation, float* action, double& logProbability, double& value,
        std::size_t environment) override
    {
        collection_.RequireEnvironment(environment);
        float const* const row = collection_.Checked(observation);
        DecideRows(&row, &action, &logProbability, &value, 1);
    }

    void DecideAll(float const* const* observations, float* const* actions, double* logProbabilities,
        double* values) override
    {
        for (std::size_t first = 0; first < Environments(); first += PassRows)
        {
            std::size_t const rows = std::min(PassRows, Environments() - first);
            for (std::size_t row = 0; row < rows; ++row) collection_.Checked(observations[first + row]);
            DecideRows(observations + first, actions + first, logProbabilities + first, values + first, rows);
        }
    }

    void Best(float const* observation, float* action) override
    {
        float const* const row = collection_.Checked(observation);
        ReadPolicy(&row, 1);
        for (std::size_t axis = 0; axis < actions_; ++axis) action[axis] = Finite(means_[componentOf_[axis]]);
    }

    /** @brief Keeps the observation for the step's Append. The value is not needed: 0. */
    double Value(float const* observation, std::size_t environment) override
    {
        collection_.Follow(observation, environment);
        return 0.0;
    }

    void ValueAll(std::uint32_t const* environments, float const* const* observations, double* values,
        std::size_t count) override
    {
        for (std::size_t index = 0; index < count; ++index) values[index] = Value(observations[index], environments[index]);
    }

    void Append(AlgorithmStep const& step, std::size_t environment) override
    {
        for (std::size_t axis = 0; axis < actions_; ++axis)
        {
            if (!std::isfinite(step.action[axis])) throw std::invalid_argument("PPOKit SAC: non-finite action");
            taken_[axis] = static_cast<float>(std::tanh(static_cast<double>(step.action[axis])));
        }
        collection_.Append(step, taken_.data(), environment);
    }

    std::size_t Collected() const noexcept override { return collection_.Collected(); }
    std::size_t StepsPerUpdate() const noexcept override { return settings_.Whole(core::SacParameter::RolloutSteps); }

    /** @brief gradient_steps minibatches of the replay memory; none until it holds the steps this session waits for. */
    core::UpdateStatistics Update() override
    {
        if (!Full()) throw std::invalid_argument("PPOKit SAC: an update requires every step of its collection");
        core::UpdateStatistics statistics;
        if (collection_.Memory().Size() >= stepsBeforeLearning_)
        {
            LearnOrRestore(statistics);
        }
        statistics.entropyCoefficient = Temperature();
        statistics.actorLearningRate = settings_[core::SacParameter::LearningRate];
        statistics.criticLearningRate = settings_[core::SacParameter::CriticLearningRate];
        statistics.updates = ++updates_;
        collection_.Restart();
        randomAtLastUpdate_ = random_;
        updateFailed_ = false;
        return statistics;
    }

    std::uint64_t Updates() const noexcept override { return updates_; }
    bool UpdateFailed() const noexcept override { return updateFailed_; }
    bool Recurrent() const noexcept override { return false; }
    void StartEpisodes() override { collection_.StartEpisodes(); }

    void SaveTraining(std::filesystem::path const& file, artifacts::ArtifactIdentity const& identity) override
    {
        Write(file, identity, artifacts::ArtifactKind::Training);
    }
    void SavePolicy(std::filesystem::path const& file, artifacts::ArtifactIdentity const& identity) override
    {
        Write(file, identity, artifacts::ArtifactKind::Policy);
    }

    void LoadTraining(std::filesystem::path const& file, artifacts::ArtifactIdentity const& expected) override
    {
        using namespace graph::checkpoint;
        std::string const source = file.filename().string();
        std::ifstream in(file, std::ios::binary);
        if (!in) throw std::runtime_error(source + ": cannot open the checkpoint");
        in.imbue(std::locale::classic());
        artifacts::ArtifactHeader const header = artifacts::ReadCompatibleHeader(in, expected, source, true);
        // Everything is read before anything is applied: a damaged file leaves the learner as it was.
        auto const sizes = SizesOf(actorParameters_);
        auto const criticSizes = SizesOf(critics_[0].parameters);
        Tensors const actor = ReadTensors(in, "actor", sizes, source);
        std::array<Tensors, 2> critics;
        std::array<Tensors, 2> targets;
        for (std::size_t critic = 0; critic < 2; ++critic) critics[critic] = ReadTensors(in, CriticLabels[critic], criticSizes, source);
        for (std::size_t critic = 0; critic < 2; ++critic) targets[critic] = ReadTensors(in, TargetLabels[critic], criticSizes, source);
        Tensors const logTemperature = ReadTensors(in, "sac_log_temperature", {1}, source);
        graph::Adam::State actorState = ReadAdam(in, "sac_actor_adam", actorParameters_, source);
        graph::Adam::State criticState = ReadAdam(in, "sac_critic_adam", criticParameters_, source);
        graph::Adam::State temperatureState = ReadAdam(in, "sac_temperature_adam", {&logTemperature_}, source);
        std::mt19937 const random = ReadRandomState(in, source);
        artifacts::RequirePayloadEnd(in, source);
        actorOptimizer_.ValidateState(actorState);
        criticOptimizer_.ValidateState(criticState);
        temperatureOptimizer_.ValidateState(temperatureState);
        Apply(actor, actorParameters_);
        for (std::size_t critic = 0; critic < 2; ++critic)
        {
            Apply(critics[critic], critics_[critic].parameters);
            Apply(targets[critic], targets_[critic].parameters);
        }
        logTemperature_.value = logTemperature[0];
        actorOptimizer_.Restore(std::move(actorState));
        criticOptimizer_.Restore(std::move(criticState));
        temperatureOptimizer_.Restore(std::move(temperatureState));
        random_ = random;
        randomAtLastUpdate_ = random;
        settings_.Set(core::SacParameter::Seed, static_cast<double>(header.seed));
        updates_ = header.updates;
        updateFailed_ = false;
        collection_.Clear();
        Remember();
        // What is played from here comes from the policy: a minibatch is enough to go on. Waiting for
        // random_steps again would make short sessions, each one a resume, learn nothing at all.
        decided_ = settings_.Whole(core::SacParameter::RandomSteps);
        stepsBeforeLearning_ = settings_.Whole(core::SacParameter::Minibatch);
    }

    void SetParallel(graph::Parallel* threads) noexcept override { parallel_ = threads; }
    graph::GraphProbes ActorProbes() override { return graph::GraphProbes(actor_); }
    /** @brief Those of the first critic. */
    std::optional<graph::GraphProbes> CriticProbes() override { return graph::GraphProbes(critics_[0].graph); }
    void SetProbes(graph::GraphProbes* actor, graph::GraphProbes* critic) noexcept override
    {
        actorProbes_ = actor;
        criticProbes_ = critic;
    }

    /** @brief The weight of the entropy (alpha). */
    double Temperature() const noexcept
    {
        return settings_.AutomaticTemperature() ? std::exp(static_cast<double>(logTemperature_.value[0]))
                                                : settings_[core::SacParameter::InitialTemperature];
    }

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
    static constexpr std::array<char const*, 2> CriticLabels{graph::checkpoint::SacCriticLabel, "sac_critic2"};
    static constexpr std::array<char const*, 2> TargetLabels{"sac_target1", "sac_target2"};

    struct CriticNetwork final
    {
        explicit CriticNetwork(schema::BlockNetworkSpec const& network)
            : graph(schema::BuildGraph(network)), parameters(graph.Parameters())
        {
        }

        graph::Graph graph;
        std::vector<graph::Parameter*> parameters;
    };

    SacAlgorithm(AlgorithmSetup const& setup, graph::PolicyLayout layout)
        : settings_(setup.plan.sac), observationSize_(setup.task.observation.size), actions_(setup.task.actionSize),
          actor_(schema::BuildGraph(setup.graphs.actor)),
          critics_{CriticNetwork(setup.graphs.critic), CriticNetwork(setup.graphs.critic)},
          targets_{CriticNetwork(setup.graphs.critic), CriticNetwork(setup.graphs.critic)},
          head_(dynamic_cast<graph::HeadNode*>(&actor_.At(actor_.OutputId(0)))),
          actorInputs_(layout.actorInputs, observationSize_), criticInputs_(layout.criticInputs, observationSize_ + actions_),
          normalizer_(std::move(layout.observationNormalization)),
          random_(static_cast<std::uint32_t>(settings_.Whole(core::SacParameter::Seed))),
          actorParameters_(actor_.Parameters()), criticParameters_(critics_[0].parameters), logTemperature_(1),
          actorOptimizer_(actorParameters_, AdamAt(setup, core::SacParameter::LearningRate)),
          criticOptimizer_(Joined(criticParameters_, critics_[1].parameters), AdamAt(setup, core::SacParameter::CriticLearningRate)),
          temperatureOptimizer_({&logTemperature_}, AdamAt(setup, core::SacParameter::CriticLearningRate)),
          collection_("SAC", settings_.Whole(core::SacParameter::RolloutSteps), settings_.Whole(core::SacParameter::ReplaySteps),
              observationSize_, settings_.Whole(core::SacParameter::Environments), actions_)
    {
        RequireNetworks(layout);
        componentOf_.resize(actions_);
        for (std::size_t component = 0; component < actions_; ++component)
            componentOf_[layout.heads.gaussianAxes[component]] = component;
        for (std::size_t input = 0; input < layout.criticInputs.size(); ++input)
        {
            if (!layout.criticInputs[input].action) continue;
            readsAction_.push_back({critics_[0].graph.InputId(input), layout.criticInputs[input].offset - observationSize_,
                layout.criticInputs[input].shape.Size()});
            actionInputs_.push_back(input);
        }

        actor_.Initialize(random_);
        for (CriticNetwork& critic : critics_) critic.graph.Initialize(random_);
        for (std::size_t critic = 0; critic < 2; ++critic)
        {
            for (std::size_t tensor = 0; tensor < critics_[critic].parameters.size(); ++tensor)
                targets_[critic].parameters[tensor]->value = critics_[critic].parameters[tensor]->value;
        }
        logTemperature_.value[0] = static_cast<float>(std::log(settings_[core::SacParameter::InitialTemperature]));
        randomAtLastUpdate_ = random_;

        actor_.SkipInputGradients();
        actor_.Reserve(PassRows);
        actorInputs_.Reserve(PassRows);
        criticInputs_.Reserve(PassRows);
        for (CriticNetwork& critic : critics_)
        {
            critic.graph.SeparateGradients(actionInputs_);
            RequireDifferentiable(critic.graph);
            critic.graph.Reserve(PassRows);
        }
        for (CriticNetwork& target : targets_) target.graph.Reserve(PassRows);

        std::size_t const minibatch = settings_.Whole(core::SacParameter::Minibatch);
        batch_.assign(minibatch, 0);
        targetValues_.assign(minibatch, 0.0);
        samples_.Reserve(minibatch, actions_);
        followingSamples_.Reserve(minibatch, actions_);
        taken_.assign(actions_, 0.F);
        states_.assign(PassRows * (observationSize_ + actions_), 0.F);
        valueGradient_.assign(PassRows, 0.F);
        actionGradient_.assign(PassRows * actions_, 0.F);
        meanGradient_.assign(PassRows * actions_, 0.F);
        for (std::size_t row = 0; row < PassRows; ++row) stateRows_[row] = StateRow(row);
        for (std::vector<float>& lowest : values_) lowest.assign(PassRows, 0.F);
        StartFrom(setup);
    }

    /** @brief Takes what "improve" gives. A training that resumes then reads its own networks over the copy. */
    void StartFrom(AlgorithmSetup const& setup)
    {
        schema::Improvement const& improvement = setup.plan.improvement;
        if (!improvement.Asked()) return;
        if (!improvement.policy.empty())
        {
            std::filesystem::path const file = StartingPolicy(setup);
            std::string const source = file.filename().string();
            std::ifstream in(file, std::ios::binary);
            if (!in) throw std::runtime_error(source + ": cannot open the policy");
            in.imbue(std::locale::classic());
            (void)artifacts::ReadCompatibleHeader(in, schema::ArtifactIdentityOf(setup.task, setup.graphs), source, false);
            graph::checkpoint::Apply(
                graph::checkpoint::ReadTensors(in, "actor", graph::checkpoint::SizesOf(actorParameters_), source), actorParameters_);
            std::vector<std::size_t> axes(actions_);
            for (std::size_t component = 0; component < actions_; ++component) axes[componentOf_[component]] = component;
            ResetDeviations(*head_, axes, setup);
            decided_ = settings_.Whole(core::SacParameter::RandomSteps);
        }
        if (improvement.demonstrations)
        {
            task_ = setup.task;
            demonstrations_.emplace(demonstrations::LoadDemonstrations(setup.project, setup.task));
            Remember();
        }
        criticSteps_ = improvement.criticUpdates * settings_.Whole(core::SacParameter::GradientSteps);
    }

    /** @brief The demonstrations, if any, in an empty memory. */
    void Remember()
    {
        if (!demonstrations_) return;
        RememberDemonstrations(*demonstrations_, task_, settings_.Whole(core::SacParameter::ReplaySteps), collection_.Memory());
    }

    static graph::AdamSettings AdamAt(AlgorithmSetup const& setup, core::SacParameter rate)
    {
        return graph::AdamFor(setup.plan.Settings(), setup.plan.sac[rate]);
    }

    static std::vector<graph::Parameter*> const& Joined(std::vector<graph::Parameter*>& all, std::vector<graph::Parameter*> const& others)
    {
        all.insert(all.end(), others.begin(), others.end());
        return all;
    }

    /** @brief `setup`, once its task and its critic are of those SAC learns. */
    static AlgorithmSetup const& Learnable(AlgorithmSetup const& setup)
    {
        // First what no change of the project repairs.
        if (!setup.task.activities.empty())
        {
            throw std::invalid_argument("SAC does not learn actions that are active only in some states (task.json "
                                        "\"active\"): use PPO");
        }
        for (schema::ActionGroup const& group : setup.task.actions)
        {
            if (group.head != schema::ActionHead::Gaussian)
            {
                throw std::invalid_argument("SAC learns continuous actions: task.json: actions." + group.name
                    + " must have the head \"gaussian\" (PPO learns the others, DQN one choice)");
            }
            if (group.mapping != schema::ActionMapping::Tanh)
            {
                throw std::invalid_argument("SAC plays the tanh of what it draws: write \"map\": \"tanh\" in task.json: actions."
                    + group.name);
            }
        }
        if (schema::ActionInputOf(setup.graphs.critic).empty())
        {
            throw std::invalid_argument("network.json: the critic of SAC values an action in a state: add the input "
                                        "{\"type\": \"input\", \"from\": \"action\"} to critic.nodes and connect it");
        }
        return setup;
    }

    void RequireNetworks(graph::PolicyLayout const& layout) const
    {
        if (!layout.sharedBlocks.empty())
        {
            throw std::invalid_argument("network.json: \"share\": SAC trains its actor and its critics apart: remove it, or use PPO");
        }
        if (normalizer_.Running())
        {
            throw std::invalid_argument("SAC does not learn with \"normalize\": \"running\": its replay memory would mix "
                                        "observations of different scales. Give fixed scales in task.json, or use PPO");
        }
        if (actor_.StateSize() != 0 || critics_[0].graph.StateSize() != 0)
            throw std::invalid_argument("SAC does not train a network with a memory (gru, lstm): use PPO");
        if (head_ == nullptr || !head_->StateDependentLogStd())
        {
            throw std::invalid_argument("network.json: SAC learns a deviation for each state: write \"log_std\": \"state\" in "
                                        "the gaussian_head of the actor");
        }
        if (critics_[0].graph.OutputCount() != 1 || critics_[0].graph.OutputShape().Size() != 1)
            throw std::invalid_argument("network.json: the critic of SAC must have one \"value\" output");
    }

    static void RequireDifferentiable(graph::Graph& critic)
    {
        for (graph::NodeId node = 0; node < critic.NodeCount(); ++node)
        {
            if (critic.Reached(node) && std::string(critic.At(node).Type()) == "component")
            {
                throw std::invalid_argument("network.json: critic.nodes." + critic.NameOf(node) + ": SAC needs the gradient of "
                    "the value with respect to the action: no component may stand between them");
            }
        }
        if (!critic.Reached(critic.OutputId(0)))
            throw std::invalid_argument("network.json: the action input of the critic must lead to its \"value\"");
    }

    static float Finite(float value)
    {
        if (!std::isfinite(value)) throw std::runtime_error("PPOKit SAC: non-finite network output");
        return value;
    }

    /** @brief A unit normal number, the same on every platform (Box and Muller, its cosine alone). */
    static double Normal(graph::LearnerRandom& random) noexcept
    {
        constexpr double TwoPi = 6.283185307179586476925286766559;
        double const radius = std::sqrt(-2.0 * std::log(1.0 - random.Uniform()));
        return radius * std::cos(TwoPi * random.Uniform());
    }

    // --- Networks -----------------------------------------------------------------------------

    /** @brief A row a critic reads: the observation as the networks see it, then the action. */
    float* StateRow(std::size_t row) noexcept { return states_.data() + row * (observationSize_ + actions_); }

    void ReadStates(float const* const* observations, std::size_t count)
    {
        for (std::size_t row = 0; row < count; ++row)
        {
            if (normalizer_.Enabled()) normalizer_.Normalize(observations[row], StateRow(row));
            else std::copy_n(observations[row], observationSize_, StateRow(row));
        }
    }

    /** @brief The policy for the rows of ReadStates: means_ and logDeviations_, in the order of the head. */
    void ForwardActor(std::size_t count)
    {
        means_ = actor_.Forward(actorInputs_.BindRows(stateRows_.data(), count), count).values;
        logDeviations_ = head_->CurrentLogStdValues();
    }

    void ReadPolicy(float const* const* observations, std::size_t count)
    {
        ReadStates(observations, count);
        ForwardActor(count);
    }

    /** @brief Writes `action` after the observation of the row `row` of the pass. */
    void WriteAction(std::size_t row, double const* action) noexcept
    {
        float* const written = StateRow(row) + observationSize_;
        for (std::size_t axis = 0; axis < actions_; ++axis) written[axis] = static_cast<float>(action[axis]);
    }

    void DecideRows(float const* const* observations, float* const* actions, double* logProbabilities, double* values,
        std::size_t count)
    {
        std::size_t const randomSteps = settings_.Whole(core::SacParameter::RandomSteps);
        if (decided_ + count > randomSteps) ReadPolicy(observations, count);
        graph::LearnerRandom random(random_);
        for (std::size_t row = 0; row < count; ++row)
        {
            bool const uniform = decided_ < randomSteps;
            for (std::size_t axis = 0; axis < actions_; ++axis)
            {
                if (uniform)
                {
                    double const drawn = std::clamp(2.0 * random.Uniform() - 1.0, -LargestRandomAction, LargestRandomAction);
                    actions[row][axis] = static_cast<float>(std::atanh(drawn));
                    continue;
                }
                std::size_t const at = row * actions_ + componentOf_[axis];
                actions[row][axis] = Finite(static_cast<float>(means_[at]
                    + std::exp(static_cast<double>(logDeviations_[at])) * Normal(random)));
            }
            if (uniform) ++decided_;
            logProbabilities[row] = 0.0;
            values[row] = 0.0;
        }
    }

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

    struct Totals final
    {
        double criticLoss = 0.0;
        double actorLoss = 0.0;
        double logProbability = 0.0;
        double value = 0.0;
        double target = 0.0;
        double targetSquares = 0.0;
        double errorSquares = 0.0;
        double actorNorm = 0.0;
        double criticNorm = 0.0;
    };

    void LearnOrRestore(core::UpdateStatistics& statistics)
    {
        graph::ParallelScope const threads(parallel_);
        actorBackup_.Capture(actorOptimizer_);
        criticBackup_.Capture(criticOptimizer_);
        temperatureBackup_.Capture(temperatureOptimizer_);
        for (std::size_t critic = 0; critic < 2; ++critic)
        {
            targetBackup_[critic].resize(targets_[critic].parameters.size());
            for (std::size_t tensor = 0; tensor < targetBackup_[critic].size(); ++tensor)
                targetBackup_[critic][tensor] = targets_[critic].parameters[tensor]->value;
        }
        try
        {
            Learn(statistics);
        }
        catch (...)
        {
            actorBackup_.Restore();
            criticBackup_.Restore();
            temperatureBackup_.Restore();
            for (std::size_t critic = 0; critic < 2; ++critic)
            {
                for (std::size_t tensor = 0; tensor < targetBackup_[critic].size(); ++tensor)
                    targets_[critic].parameters[tensor]->value.swap(targetBackup_[critic][tensor]);
            }
            updateFailed_ = true;
            throw;
        }
    }

    void Learn(core::UpdateStatistics& statistics)
    {
        std::size_t const steps = settings_.Whole(core::SacParameter::GradientSteps);
        if (actorProbes_ != nullptr) actorProbes_->Reset();
        if (criticProbes_ != nullptr) criticProbes_->Reset();
        Totals totals;
        if (demonstrations_ && criticOptimizer_.StepCount() == 0) TeachCritics();
        // Counted in steps of the critics, which a checkpoint keeps: a resume fills its memory again, and goes on from there.
        // An actor that has started to learn never stops, even when the settings change.
        bool const held = actorOptimizer_.StepCount() == 0 && criticOptimizer_.StepCount() < criticSteps_;
        for (std::size_t step = 0; step < steps; ++step)
        {
            Draw();
            double const temperature = Temperature();
            // The order of the two draws does not change them: the pass of the actor on the states comes last, for StepActor.
            ReadTargets(temperature);
            SampleActions();
            if (!held) StepTemperature();
            bool const last = step + 1 == steps;
            StepCritics(last ? criticProbes_ : nullptr, totals);
            if (held) CountPolicy(totals);
            else StepActor(temperature, last ? actorProbes_ : nullptr, totals);
            FollowCritics();
            if (!std::isfinite(totals.criticLoss) || !std::isfinite(totals.actorLoss))
                throw std::runtime_error("PPOKit SAC: the update diverged (a loss is not finite)");
        }
        double const count = static_cast<double>(steps);
        double const samples = count * static_cast<double>(batch_.size());
        statistics.valueLoss = totals.criticLoss / samples;
        statistics.policyLoss = totals.actorLoss / samples;
        statistics.entropy = -totals.logProbability / samples;
        statistics.valueMean = 0.5 * totals.value / samples;
        statistics.actorGradientNorm = totals.actorNorm / count;
        statistics.criticGradientNorm = totals.criticNorm / count;
        double const mean = totals.target / samples;
        double const variance = totals.targetSquares / samples - mean * mean;
        statistics.explainedVariance = variance > 0.0 ? 1.0 - 0.5 * totals.errorSquares / samples / variance : 0.0;
    }

    /** @brief The critics alone, on the demonstrations and what was played so far: what the policy they start from is worth. */
    void TeachCritics()
    {
        Totals ignored;
        for (std::size_t step = 0; step < criticSteps_; ++step)
        {
            Draw();
            ReadTargets(Temperature());
            // StepCritics reads the rows of this pass.
            SampleActions();
            StepCritics(nullptr, ignored);
            FollowCritics();
        }
    }

    /** @brief How much the policy explores, in an update that does not change it. */
    void CountPolicy(Totals& totals) const noexcept
    {
        for (double const logProbability : samples_.logProbability) totals.logProbability += logProbability;
    }

    /** @brief The steps of the minibatch and all its noise, in the documented order. */
    void Draw() noexcept
    {
        graph::LearnerRandom random(random_);
        std::size_t const size = collection_.Memory().Size();
        for (std::size_t& drawn : batch_)
            drawn = std::min(size - 1, static_cast<std::size_t>(random.Uniform() * static_cast<double>(size)));
        for (double& noise : samples_.noise) noise = Normal(random);
        for (double& noise : followingSamples_.noise) noise = Normal(random);
    }

    /** @brief The action drawn in the row `row` of the pass of the actor, for the row `at` of the minibatch. */
    void Sample(Samples& samples, std::size_t row, std::size_t at) noexcept
    {
        double logProbability = 0.0;
        for (std::size_t axis = 0; axis < actions_; ++axis)
        {
            std::size_t const output = row * actions_ + componentOf_[axis];
            std::size_t const index = at * actions_ + axis;
            double const noise = samples.noise[index];
            double const logDeviation = logDeviations_[output];
            double const spread = std::exp(logDeviation) * noise;
            double const action = std::tanh(means_[output] + spread);
            samples.spread[index] = spread;
            samples.action[index] = action;
            logProbability -= 0.5 * noise * noise + logDeviation + heads::HalfLogTwoPi<double>
                + std::log(1.0 - action * action + SquashEpsilon);
        }
        samples.logProbability[at] = logProbability;
    }

    /** @brief What each step of the minibatch is worth: targetValues_. */
    void ReadTargets(double temperature)
    {
        double const gamma = settings_[core::SacParameter::Gamma];
        ReplayMemory const& memory = collection_.Memory();
        for (std::size_t first = 0; first < batch_.size(); first += PassRows)
        {
            std::size_t const rows = std::min(PassRows, batch_.size() - first);
            std::size_t following = 0;
            for (std::size_t at = first; at < first + rows; ++at)
            {
                targetValues_[at] = memory.Reward(batch_[at]);
                float const* const next = memory.Following(batch_[at]);
                if (next == nullptr) continue;
                observationRows_[following] = next;
                rowOf_[following++] = at;
            }
            if (following == 0) continue;
            ReadPolicy(observationRows_.data(), following);
            for (std::size_t row = 0; row < following; ++row)
            {
                Sample(followingSamples_, row, rowOf_[row]);
                WriteAction(row, &followingSamples_.action[rowOf_[row] * actions_]);
            }
            std::vector<graph::Signal> const& inputs = criticInputs_.BindRows(stateRows_.data(), following);
            float const* const value1 = targets_[0].graph.Forward(inputs, following).values;
            float const* const value2 = targets_[1].graph.Forward(inputs, following).values;
            for (std::size_t row = 0; row < following; ++row)
            {
                targetValues_[rowOf_[row]] += gamma
                    * (std::min(value1[row], value2[row]) - temperature * followingSamples_.logProbability[rowOf_[row]]);
            }
        }
    }

    /** @brief The observations of the rows `first ..` of the minibatch, as the networks read them. */
    void ReadObservations(std::size_t first, std::size_t rows)
    {
        for (std::size_t row = 0; row < rows; ++row) observationRows_[row] = collection_.Memory().Observation(batch_[first + row]);
        ReadStates(observationRows_.data(), rows);
    }

    /** @brief The actions of the policy for the observations of the minibatch. */
    void SampleActions()
    {
        for (std::size_t first = 0; first < batch_.size(); first += PassRows)
        {
            std::size_t const rows = std::min(PassRows, batch_.size() - first);
            ReadObservations(first, rows);
            ForwardActor(rows);
            for (std::size_t row = 0; row < rows; ++row) Sample(samples_, row, first + row);
        }
    }

    void StepTemperature()
    {
        if (!settings_.AutomaticTemperature()) return;
        double total = 0.0;
        for (double const logProbability : samples_.logProbability) total += logProbability;
        double const entropy = settings_[core::SacParameter::EntropyPerAction] * static_cast<double>(actions_);
        logTemperature_.gradient[0] = static_cast<float>(-(total / static_cast<double>(batch_.size()) + entropy));
        temperatureOptimizer_.Step();
    }

    /** @brief Whether the last pass of the actor and the rows it read are those of the whole minibatch. */
    bool OnePass() const noexcept { return batch_.size() <= PassRows; }

    void StepCritics(graph::GraphProbes* probes, Totals& totals)
    {
        for (CriticNetwork& critic : critics_) critic.graph.ZeroGradients();
        double const scale = 1.0 / static_cast<double>(batch_.size());
        for (std::size_t first = 0; first < batch_.size(); first += PassRows)
        {
            std::size_t const rows = std::min(PassRows, batch_.size() - first);
            if (!OnePass()) ReadObservations(first, rows);
            for (std::size_t row = 0; row < rows; ++row)
            {
                std::copy_n(collection_.Memory().Values(batch_[first + row]), actions_, StateRow(row) + observationSize_);
                double const target = targetValues_[first + row];
                totals.target += target;
                totals.targetSquares += target * target;
            }
            std::vector<graph::Signal> const& inputs = criticInputs_.BindRows(stateRows_.data(), rows);
            for (CriticNetwork& critic : critics_)
            {
                float const* const values = critic.graph.Forward(inputs, rows).values;
                if (probes != nullptr && &critic == &critics_[0]) probes->ObserveForward();
                for (std::size_t row = 0; row < rows; ++row)
                {
                    double const error = values[row] - targetValues_[first + row];
                    totals.value += values[row];
                    totals.criticLoss += 0.5 * error * error;
                    totals.errorSquares += error * error;
                    valueGradient_[row] = static_cast<float>(error * scale);
                }
                critic.graph.BackwardToParameters(valueGradient_.data());
            }
        }
        if (probes != nullptr) probes->ObserveGradients();
        totals.criticNorm += Clip(criticOptimizer_);
        criticOptimizer_.Step();
    }

    double Clip(graph::Adam& optimizer) const
    {
        double const maximum = settings_[core::SacParameter::MaxGradientNorm];
        return maximum > 0.0 ? optimizer.ClipGradientNorm(maximum) : optimizer.GradientNorm();
    }

    void StepActor(double temperature, graph::GraphProbes* probes, Totals& totals)
    {
        actor_.ZeroGradients();
        for (std::size_t first = 0; first < batch_.size(); first += PassRows)
        {
            std::size_t const rows = std::min(PassRows, batch_.size() - first);
            if (!OnePass())
            {
                ReadObservations(first, rows);
                ForwardActor(rows);
            }
            if (probes != nullptr) probes->ObserveForward();
            for (std::size_t row = 0; row < rows; ++row) WriteAction(row, &samples_.action[(first + row) * actions_]);
            DifferentiateValues(rows);
            for (std::size_t row = 0; row < rows; ++row)
            {
                double const logProbability = samples_.logProbability[first + row];
                totals.logProbability += logProbability;
                totals.actorLoss += temperature * logProbability - std::min(values_[0][row], values_[1][row]);
                DifferentiatePolicy(row, first + row, temperature);
            }
            actor_.Backward(meanGradient_.data());
        }
        if (probes != nullptr) probes->ObserveGradients();
        totals.actorNorm += Clip(actorOptimizer_);
        actorOptimizer_.Step();
    }

    /** @brief values_, and the derivative of the smaller one with respect to the actions of the pass: actionGradient_. */
    void DifferentiateValues(std::size_t rows)
    {
        std::vector<graph::Signal> const& inputs = criticInputs_.BindRows(stateRows_.data(), rows);
        for (std::size_t critic = 0; critic < 2; ++critic)
            std::copy_n(critics_[critic].graph.Forward(inputs, rows).values, rows, values_[critic].begin());
        std::fill(actionGradient_.begin(), actionGradient_.end(), 0.F);
        for (std::size_t critic = 0; critic < 2; ++critic)
        {
            for (std::size_t row = 0; row < rows; ++row)
            {
                bool const firstIsLower = values_[0][row] <= values_[1][row];
                valueGradient_[row] = firstIsLower == (critic == 0) ? 1.F : 0.F;
            }
            graph::Graph& network = critics_[critic].graph;
            network.BackwardToInputs(valueGradient_.data());
            for (ActionInput const& input : readsAction_)
            {
                float const* const gradient = network.OutputGradient(input.node).data();
                for (std::size_t row = 0; row < rows; ++row)
                {
                    for (std::size_t value = 0; value < input.size; ++value)
                        actionGradient_[row * actions_ + input.offset + value] += gradient[row * input.size + value];
                }
            }
        }
    }

    /** @brief The gradients of the loss of the actor for one row: that of its mean and that of its log_std. */
    void DifferentiatePolicy(std::size_t row, std::size_t at, double temperature) noexcept
    {
        double const scale = 1.0 / static_cast<double>(batch_.size());
        for (std::size_t axis = 0; axis < actions_; ++axis)
        {
            std::size_t const index = at * actions_ + axis;
            double const action = samples_.action[index];
            double const slope = 1.0 - action * action;
            double const latent = scale
                * (temperature * 2.0 * action * slope / (slope + SquashEpsilon) - actionGradient_[row * actions_ + axis] * slope);
            std::size_t const output = row * actions_ + componentOf_[axis];
            meanGradient_[output] = static_cast<float>(latent);
            head_->LogStdGradient()[output] = static_cast<float>(latent * samples_.spread[index] - scale * temperature);
        }
    }

    void FollowCritics() noexcept
    {
        float const rate = static_cast<float>(settings_[core::SacParameter::TargetRate]);
        float const kept = 1.F - rate;
        for (std::size_t critic = 0; critic < 2; ++critic)
        {
            for (std::size_t tensor = 0; tensor < targets_[critic].parameters.size(); ++tensor)
            {
                std::vector<float>& target = targets_[critic].parameters[tensor]->value;
                float const* const learned = critics_[critic].parameters[tensor]->value.data();
                for (std::size_t index = 0; index < target.size(); ++index)
                    target[index] = kept * target[index] + rate * learned[index];
            }
        }
    }

    void Write(std::filesystem::path const& file, artifacts::ArtifactIdentity const& identity, artifacts::ArtifactKind kind)
    {
        artifacts::ArtifactHeader header;
        header.kind = kind;
        header.identity = identity;
        header.updates = updates_;
        header.seed = static_cast<std::uint32_t>(settings_.Whole(core::SacParameter::Seed));
        header.created = artifacts::UtcNow();
        artifacts::WriteFileAtomically(
            file,
            [&](std::ostream& out) {
                using namespace graph::checkpoint;
                out << artifacts::HeaderLine(header);
                WriteTensors(out, "actor", actorParameters_);
                if (kind != artifacts::ArtifactKind::Training) return;
                for (std::size_t critic = 0; critic < 2; ++critic) WriteTensors(out, CriticLabels[critic], critics_[critic].parameters);
                for (std::size_t critic = 0; critic < 2; ++critic) WriteTensors(out, TargetLabels[critic], targets_[critic].parameters);
                WriteTensors(out, "sac_log_temperature", {&logTemperature_});
                WriteAdam(out, "sac_actor_adam", actorOptimizer_.Save());
                WriteAdam(out, "sac_critic_adam", criticOptimizer_.Save());
                WriteAdam(out, "sac_temperature_adam", temperatureOptimizer_.Save());
                // After a failed update: the generator of the last completed one, whose networks are saved.
                WriteRandomState(out, updateFailed_ ? randomAtLastUpdate_ : random_);
            },
            artifacts::AtomicWriteOptions{}, "PPOKit SAC checkpoint");
    }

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
