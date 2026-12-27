// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/algorithms/dqn_algorithm.hpp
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
#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/core/dqn_settings.hpp"
#include "ppokit/core/observation_normalizer.hpp"
#include "ppokit/graph/adam.hpp"
#include "ppokit/graph/checkpoint_io.hpp"
#include "ppokit/graph/graph.hpp"
#include "ppokit/graph/graph_learner.hpp"
#include "ppokit/graph/policy_layout.hpp"
#include "ppokit/heads/action_distribution.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <locale>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ppokit::algorithms {

/**
 * @brief The last steps collected, the oldest replaced first.
 * @details The observation after a step is most often the one the next step starts from: it is
 * kept once for both, which halves the memory a project with images needs.
 */
class ReplayMemory final
{
public:
    ReplayMemory(std::size_t capacity, std::size_t observationSize, std::size_t environments)
        : capacity_(capacity), observationSize_(observationSize), last_(environments, None)
    {
    }

    std::size_t Size() const noexcept { return steps_.size(); }
    /** @brief Observations held in memory. */
    std::size_t Frames() const noexcept { return frames_.size() - free_.size(); }

    /** @param next Observation after the step; null when the step terminated its episode. */
    void Add(std::size_t environment, float const* observation, std::size_t action, float reward, float const* next)
    {
        Step step;
        step.action = static_cast<std::uint32_t>(action);
        step.reward = reward;
        std::size_t const last = last_[environment];
        bool const continues = last != None && std::equal(frames_[last].begin(), frames_[last].end(), observation);
        step.observation = continues ? last : Keep(observation);
        ++users_[step.observation];
        if (next != nullptr)
        {
            step.following = Keep(next);
            ++users_[step.following];
            ++users_[step.following];
        }
        if (last != None) Release(last);
        last_[environment] = step.following;
        if (Size() < capacity_)
        {
            steps_.push_back(step);
            return;
        }
        std::swap(steps_[oldest_], step);
        oldest_ = (oldest_ + 1) % capacity_;
        Release(step.observation);
        if (step.following != None) Release(step.following);
    }

    void Clear() noexcept
    {
        steps_.clear();
        frames_.clear();
        users_.clear();
        free_.clear();
        std::fill(last_.begin(), last_.end(), None);
        oldest_ = 0;
    }

    float const* Observation(std::size_t step) const noexcept { return frames_[steps_[step].observation].data(); }
    /** @brief The observation after the step; null when the step terminated its episode. */
    float const* Following(std::size_t step) const noexcept
    {
        std::size_t const frame = steps_[step].following;
        return frame != None ? frames_[frame].data() : nullptr;
    }
    std::size_t Action(std::size_t step) const noexcept { return steps_[step].action; }
    float Reward(std::size_t step) const noexcept { return steps_[step].reward; }

private:
    static constexpr std::size_t None = std::numeric_limits<std::size_t>::max();

    struct Step final
    {
        std::size_t observation = None;
        std::size_t following = None;
        std::uint32_t action = 0;
        float reward = 0.F;
    };

    std::size_t Keep(float const* observation)
    {
        if (free_.empty())
        {
            frames_.emplace_back(observation, observation + observationSize_);
            users_.push_back(0);
            return frames_.size() - 1;
        }
        std::size_t const frame = free_.back();
        free_.pop_back();
        std::copy_n(observation, observationSize_, frames_[frame].begin());
        return frame;
    }

    void Release(std::size_t frame)
    {
        if (--users_[frame] == 0) free_.push_back(frame);
    }

    std::size_t capacity_;
    std::size_t observationSize_;
    std::size_t oldest_ = 0;
    std::vector<Step> steps_;
    std::vector<std::vector<float>> frames_;
    /** @brief Per frame: the steps that read it, and the environment it is the last observation of. */
    std::vector<std::uint8_t> users_;
    std::vector<std::size_t> free_;
    /** @brief Per environment: the observation after its last step. */
    std::vector<std::size_t> last_;
};

class DqnAlgorithm final : public SingleAgentAlgorithm
{
public:
    /** @throws std::invalid_argument for a task or a network DQN cannot learn, with the reason. */
    explicit DqnAlgorithm(AlgorithmSetup const& setup)
        : DqnAlgorithm(setup, schema::MakePolicyLayout(setup.graphs, setup.task))
    {
    }

    std::size_t Environments() const noexcept override { return pending_.size(); }

    void Decide(float const* observation, float* action, double& logProbability, double& value,
        std::size_t environment) override
    {
        RequireEnvironment(environment);
        float const* const row = Checked(observation);
        DecideRows(&row, &action, &logProbability, &value, 1);
    }

    void DecideAll(float const* const* observations, float* const* actions, double* logProbabilities,
        double* values) override
    {
        for (std::size_t first = 0; first < Environments(); first += BatchRows)
        {
            std::size_t const rows = std::min(BatchRows, Environments() - first);
            for (std::size_t row = 0; row < rows; ++row) Checked(observations[first + row]);
            DecideRows(observations + first, actions + first, logProbabilities + first, values + first, rows);
        }
    }

    void Best(float const* observation, float* action) override
    {
        float const* const row = Checked(observation);
        Bind(online_, onlineInputs_, &row, 1);
        BindActions(QValues(online_, 0), observation);
        distribution_.Mode(action);
    }

    /** @brief Keeps the observation for the step's Append. The value is not needed: 0. */
    double Value(float const* observation, std::size_t environment) override
    {
        RequireEnvironment(environment);
        Checked(observation);
        std::copy_n(observation, observationSize_, pending_[environment].observation.begin());
        pending_[environment].known = true;
        return 0.0;
    }

    void ValueAll(std::uint32_t const* environments, float const* const* observations, double* values,
        std::size_t count) override
    {
        for (std::size_t index = 0; index < count; ++index) values[index] = Value(observations[index], environments[index]);
    }

    void Append(AlgorithmStep const& step, std::size_t environment) override
    {
        RequireEnvironment(environment);
        if (Full()) throw std::logic_error("PPOKit DQN: the collected steps wait for an update");
        bool const terminated = step.end == runtime::StepEnd::Terminated;
        Following& following = pending_[environment];
        if (!terminated && !following.known)
            throw std::logic_error("PPOKit DQN: a step that does not terminate needs Value on the observation after it");
        float const reward = static_cast<float>(step.reward);
        if (!std::isfinite(reward)) throw std::invalid_argument("PPOKit DQN: non-finite reward");
        float const chosen = step.action[0];
        if (!(chosen >= 0.F) || chosen >= static_cast<float>(actions_))
            throw std::invalid_argument("PPOKit DQN: the action is not one of the task");
        replay_.Add(environment, Checked(step.observation), static_cast<std::size_t>(chosen), reward,
            terminated ? nullptr : following.observation.data());
        following.known = false;
        ++collected_;
    }

    std::size_t Collected() const noexcept override { return collected_; }
    std::size_t StepsPerUpdate() const noexcept override { return settings_.Whole(core::DqnParameter::RolloutSteps); }

    /** @brief gradient_steps minibatches drawn from the replay memory. */
    core::UpdateStatistics Update() override
    {
        if (!Full()) throw std::invalid_argument("PPOKit DQN: an update requires every step of its collection");
        graph::ParallelScope const threads(parallel_);
        core::UpdateStatistics statistics;
        backup_.Capture(optimizer_);
        CopyValues(targetParameters_, targetBackup_);
        std::uint64_t const stepsBefore = gradientSteps_;
        try
        {
            Learn(statistics);
        }
        catch (...)
        {
            backup_.Restore();
            for (std::size_t tensor = 0; tensor < targetParameters_.size(); ++tensor)
                targetParameters_[tensor]->value.swap(targetBackup_[tensor]);
            gradientSteps_ = stepsBefore;
            updateFailed_ = true;
            throw;
        }
        statistics.entropyCoefficient = settings_.Exploration(updates_);
        statistics.actorLearningRate = settings_[core::DqnParameter::LearningRate];
        statistics.updates = ++updates_;
        collected_ = 0;
        randomAtLastUpdate_ = random_;
        updateFailed_ = false;
        return statistics;
    }

    std::uint64_t Updates() const noexcept override { return updates_; }
    bool UpdateFailed() const noexcept override { return updateFailed_; }
    bool Recurrent() const noexcept override { return false; }
    void StartEpisodes() override
    {
        for (Following& following : pending_) following.known = false;
    }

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
        std::string const source = file.filename().string();
        std::ifstream in(file, std::ios::binary);
        if (!in) throw std::runtime_error(source + ": cannot open the checkpoint");
        in.imbue(std::locale::classic());
        artifacts::ArtifactHeader const header = artifacts::ReadCompatibleHeader(in, expected, source, true);
        // Everything is read before anything is applied: a damaged file leaves the learner as it was.
        auto const sizes = graph::checkpoint::SizesOf(onlineParameters_);
        auto const online = graph::checkpoint::ReadTensors(in, "actor", sizes, source);
        auto const target = graph::checkpoint::ReadTensors(in, graph::checkpoint::DqnTargetLabel, sizes, source);
        graph::Adam::State state = graph::checkpoint::ReadAdam(in, "dqn_adam", onlineParameters_, source);
        std::mt19937 const random = graph::checkpoint::ReadRandomState(in, source);
        graph::checkpoint::RequireLabel(in, "dqn_steps", source);
        std::uint64_t steps = 0;
        if (!(in >> steps)) throw std::runtime_error(source + ": damaged checkpoint: invalid number of steps");
        artifacts::RequirePayloadEnd(in, source);
        optimizer_.ValidateState(state);
        graph::checkpoint::Apply(online, onlineParameters_);
        graph::checkpoint::Apply(target, targetParameters_);
        optimizer_.Restore(std::move(state));
        random_ = random;
        randomAtLastUpdate_ = random;
        settings_.Set(core::DqnParameter::Seed, static_cast<double>(header.seed));
        gradientSteps_ = steps;
        updates_ = header.updates;
        updateFailed_ = false;
        replay_.Clear();
        collected_ = 0;
        StartEpisodes();
    }

    void SetParallel(graph::Parallel* threads) noexcept override { parallel_ = threads; }
    graph::GraphProbes ActorProbes() override { return graph::GraphProbes(online_); }
    std::optional<graph::GraphProbes> CriticProbes() override { return std::nullopt; }
    void SetProbes(graph::GraphProbes* actor, graph::GraphProbes* /*critic*/) noexcept override { probes_ = actor; }

    /** @brief Outputs of the Q network for one observation, for tests: one value per action. */
    float const* Q(float const* observation)
    {
        float const* const row = Checked(observation);
        Bind(online_, onlineInputs_, &row, 1);
        return QValues(online_, 0);
    }

private:
    /** @brief Rows sent through a graph at once: the result does not depend on it. */
    static constexpr std::size_t BatchRows = graph::GraphLearnerCore::DefaultBatchRows;

    /** @brief What the last step of an environment led to, until its Append. */
    struct Following final
    {
        std::vector<float> observation;
        bool known = false;
    };

    DqnAlgorithm(AlgorithmSetup const& setup, graph::PolicyLayout layout)
        : settings_(setup.plan.dqn), observationSize_(setup.task.observation.size),
          online_(schema::BuildGraph(setup.graphs.actor)), target_(schema::BuildGraph(setup.graphs.actor)),
          onlineInputs_(layout.actorInputs, observationSize_), targetInputs_(layout.actorInputs, observationSize_),
          distribution_(std::move(layout.heads), setup.task.actionSize, observationSize_),
          actions_(distribution_.CategoricalLogits()), noPreference_(actions_, 0.F),
          normalizer_(std::move(layout.observationNormalization)),
          random_(static_cast<std::uint32_t>(settings_.Whole(core::DqnParameter::Seed))),
          onlineParameters_(online_.Parameters()), targetParameters_(target_.Parameters()),
          optimizer_(onlineParameters_, graph::AdamFor(setup.plan.Settings(), settings_[core::DqnParameter::LearningRate])),
          replay_(settings_.Whole(core::DqnParameter::ReplaySteps), observationSize_,
              settings_.Whole(core::DqnParameter::Environments)),
          pending_(settings_.Whole(core::DqnParameter::Environments))
    {
        RequireChoices();
        for (Following& following : pending_) following.observation.assign(observationSize_, 0.F);
        online_.Initialize(random_);
        CopyOnlineToTarget();
        randomAtLastUpdate_ = random_;
        online_.SkipInputGradients();
        online_.Reserve(BatchRows);
        target_.Reserve(BatchRows);
        onlineInputs_.Reserve(BatchRows);
        targetInputs_.Reserve(BatchRows);
        normalized_.assign(normalizer_.Enabled() ? BatchRows * observationSize_ : 0, 0.F);
        rows_.assign(BatchRows, nullptr);
        chosen_.assign(setup.task.actionSize, 0.F);
        gradient_.assign(BatchRows * actions_, 0.F);
    }

    void RequireChoices() const
    {
        if (distribution_.CategoricalComponents() != 1 || distribution_.GaussianSize() != 0
            || distribution_.BernoulliSize() != 0)
        {
            throw std::invalid_argument("DQN learns one choice among a few actions: task.json must have one "
                                        "\"categorical\" action and nothing else (PPO learns the others)");
        }
        if (online_.StateSize() != 0)
            throw std::invalid_argument("DQN does not train a network with a memory (gru, lstm): use PPO");
        if (normalizer_.Running())
        {
            throw std::invalid_argument("DQN does not learn with \"normalize\": \"running\": its replay memory would mix "
                                        "observations of different scales. Give fixed scales in task.json, or use PPO");
        }
    }

    void RequireEnvironment(std::size_t environment) const
    {
        if (environment >= pending_.size())
            throw std::out_of_range("PPOKit DQN: environment " + std::to_string(environment) + " of "
                + std::to_string(pending_.size()));
    }

    float const* Checked(float const* observation) const
    {
        if (!std::all_of(observation, observation + observationSize_, [](float value) { return std::isfinite(value); }))
            throw std::invalid_argument("PPOKit DQN: non-finite observation");
        return observation;
    }

    /** @brief Forward pass of `network` over `count` observations. */
    void Bind(graph::Graph& network, graph::InputBinder& inputs, float const* const* observations, std::size_t count)
    {
        for (std::size_t row = 0; row < count; ++row)
        {
            rows_[row] = observations[row];
            if (!normalizer_.Enabled()) continue;
            float* const normalized = normalized_.data() + row * observationSize_;
            normalizer_.Normalize(observations[row], normalized);
            rows_[row] = normalized;
        }
        network.Forward(inputs.BindRows(rows_.data(), count), count);
        float const* const values = QValues(network, 0);
        if (!std::all_of(values, values + count * actions_, [](float value) { return std::isfinite(value); }))
            throw std::runtime_error("PPOKit DQN: non-finite network output");
    }

    float const* QValues(graph::Graph const& network, std::size_t row) const noexcept
    {
        return network.Output(0).values + row * actions_;
    }

    void BindActions(float const* values, float const* observation) noexcept
    {
        heads::HeadOutputs outputs;
        outputs.categoricalLogits = values;
        distribution_.Bind(outputs, observation);
    }

    /** @brief The action the values prefer, among those the observation allows. */
    std::size_t Preferred(float const* values, float const* observation)
    {
        BindActions(values, observation);
        distribution_.Mode(chosen_.data());
        return static_cast<std::size_t>(chosen_[0]);
    }

    void DecideRows(float const* const* observations, float* const* actions, double* logProbabilities, double* values,
        std::size_t count)
    {
        double const exploration = settings_.Exploration(updates_);
        Bind(online_, onlineInputs_, observations, count);
        for (std::size_t row = 0; row < count; ++row)
        {
            graph::LearnerRandom random(random_);
            bool const explores = random.Uniform() < exploration;
            // Equal values: every allowed action has the same chance.
            BindActions(explores ? noPreference_.data() : QValues(online_, row), observations[row]);
            if (explores) (void)distribution_.Sample(random, actions[row]);
            else distribution_.Mode(actions[row]);
            logProbabilities[row] = 0.0;
            values[row] = QValues(online_, row)[static_cast<std::size_t>(actions[row][0])];
        }
    }

    void Learn(core::UpdateStatistics& statistics)
    {
        std::size_t const steps = settings_.Whole(core::DqnParameter::GradientSteps);
        std::size_t const targetEvery = settings_.Whole(core::DqnParameter::TargetEvery);
        std::size_t const minibatch = settings_.Whole(core::DqnParameter::Minibatch);
        if (probes_ != nullptr) probes_->Reset();
        Totals totals;
        batch_.resize(minibatch);
        targets_.resize(minibatch);
        for (std::size_t step = 0; step < steps; ++step)
        {
            graph::LearnerRandom random(random_);
            for (std::size_t& drawn : batch_)
                drawn = std::min(replay_.Size() - 1,
                    static_cast<std::size_t>(random.Uniform() * static_cast<double>(replay_.Size())));
            online_.ZeroGradients();
            for (std::size_t first = 0; first < minibatch; first += BatchRows)
            {
                std::size_t const rows = std::min(BatchRows, minibatch - first);
                ReadTargets(first, rows);
                AccumulateGradients(first, rows, step + 1 == steps, totals);
            }
            if (step + 1 == steps && probes_ != nullptr) probes_->ObserveGradients();
            double const maximum = settings_[core::DqnParameter::MaxGradientNorm];
            totals.norm += maximum > 0.0 ? optimizer_.ClipGradientNorm(maximum) : optimizer_.GradientNorm();
            optimizer_.Step();
            if (++gradientSteps_ % targetEvery == 0) CopyOnlineToTarget();
        }
        double const samples = static_cast<double>(steps) * static_cast<double>(minibatch);
        statistics.valueLoss = totals.loss / samples;
        statistics.valueMean = totals.value / samples;
        statistics.actorGradientNorm = totals.norm / static_cast<double>(steps);
        double const mean = totals.target / samples;
        double const variance = totals.targetSquares / samples - mean * mean;
        statistics.explainedVariance = variance > 0.0 ? 1.0 - totals.errorSquares / samples / variance : 0.0;
        if (!std::isfinite(statistics.valueLoss) || !std::isfinite(statistics.actorGradientNorm))
            throw std::runtime_error("PPOKit DQN: the update diverged (a loss is not finite)");
    }

    /**
     * @brief The return each step of the batch should be worth: its reward, plus the discounted
     *        value of the best action after it. The value is always the target network's; the
     *        action is chosen by the online network with double targets.
     */
    void ReadTargets(std::size_t first, std::size_t count)
    {
        std::size_t following = 0;
        for (std::size_t row = 0; row < count; ++row)
        {
            targets_[first + row] = replay_.Reward(batch_[first + row]);
            float const* const next = replay_.Following(batch_[first + row]);
            if (next == nullptr) continue;
            nextRows_[following] = next;
            nextOf_[following++] = first + row;
        }
        if (following == 0) return;
        bool const twice = settings_[core::DqnParameter::DoubleTargets] != 0.0;
        Bind(target_, targetInputs_, nextRows_.data(), following);
        if (twice) Bind(online_, onlineInputs_, nextRows_.data(), following);
        float const gamma = static_cast<float>(settings_[core::DqnParameter::Gamma]);
        for (std::size_t row = 0; row < following; ++row)
        {
            float const* const values = QValues(target_, row);
            std::size_t const action = Preferred(twice ? QValues(online_, row) : values, nextRows_[row]);
            targets_[nextOf_[row]] += gamma * values[action];
        }
    }

    struct Totals final
    {
        double loss = 0.0;
        double value = 0.0;
        double target = 0.0;
        double targetSquares = 0.0;
        double errorSquares = 0.0;
        double norm = 0.0;
    };

    /**
     * @brief Loss of the action taken: half the square of its error. With the Huber loss, straight
     *        beyond an error of 1: the gradient no longer grows with the error.
     */
    void AccumulateGradients(std::size_t first, std::size_t count, bool probed, Totals& totals)
    {
        for (std::size_t row = 0; row < count; ++row) nextRows_[row] = replay_.Observation(batch_[first + row]);
        Bind(online_, onlineInputs_, nextRows_.data(), count);
        if (probed && probes_ != nullptr) probes_->ObserveForward();
        std::fill(gradient_.begin(), gradient_.end(), 0.F);
        bool const squared = settings_.Loss() == core::DqnLoss::Squared;
        for (std::size_t row = 0; row < count; ++row)
        {
            std::size_t const action = replay_.Action(batch_[first + row]);
            double const value = QValues(online_, row)[action];
            double const target = targets_[first + row];
            double const error = value - target;
            double const size = std::abs(error);
            totals.loss += squared || size <= 1.0 ? 0.5 * error * error : size - 0.5;
            totals.value += value;
            totals.target += target;
            totals.targetSquares += target * target;
            totals.errorSquares += error * error;
            double const slope = squared ? error : std::clamp(error, -1.0, 1.0);
            gradient_[row * actions_ + action] = static_cast<float>(slope / static_cast<double>(batch_.size()));
        }
        online_.Backward(gradient_.data());
    }

    void CopyOnlineToTarget()
    {
        for (std::size_t tensor = 0; tensor < targetParameters_.size(); ++tensor)
            targetParameters_[tensor]->value = onlineParameters_[tensor]->value;
    }

    static void CopyValues(std::vector<graph::Parameter*> const& parameters, std::vector<std::vector<float>>& values)
    {
        values.resize(parameters.size());
        for (std::size_t tensor = 0; tensor < parameters.size(); ++tensor) values[tensor] = parameters[tensor]->value;
    }

    void Write(std::filesystem::path const& file, artifacts::ArtifactIdentity const& identity, artifacts::ArtifactKind kind)
    {
        artifacts::ArtifactHeader header;
        header.kind = kind;
        header.identity = identity;
        header.updates = updates_;
        header.seed = static_cast<std::uint32_t>(settings_.Whole(core::DqnParameter::Seed));
        header.created = artifacts::UtcNow();
        artifacts::WriteFileAtomically(
            file,
            [&](std::ostream& out) {
                out << artifacts::HeaderLine(header);
                // As every algorithm does: the tools read the policy in this section, in both files.
                graph::checkpoint::WriteTensors(out, "actor", onlineParameters_);
                if (kind != artifacts::ArtifactKind::Training) return;
                graph::checkpoint::WriteTensors(out, graph::checkpoint::DqnTargetLabel, targetParameters_);
                graph::checkpoint::WriteAdam(out, "dqn_adam", optimizer_.Save());
                // After a failed update: the generator of the last completed one, whose networks are saved.
                graph::checkpoint::WriteRandomState(out, updateFailed_ ? randomAtLastUpdate_ : random_);
                out << "dqn_steps\n" << gradientSteps_ << '\n';
            },
            artifacts::AtomicWriteOptions{}, "PPOKit DQN checkpoint");
    }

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
    ReplayMemory replay_;
    std::vector<Following> pending_;
    std::size_t collected_ = 0;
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
