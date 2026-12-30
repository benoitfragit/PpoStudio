// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/graph/graph_learner.hpp
 * @brief PPO learner on PPOKit block graphs: Gaussian, Bernoulli and categorical heads, any block wiring.
 * @details Same interface and same update as the rl_tools GaussianMlpLearner (Decide, Mean,
 * Value, Update, LogStd), so the collector, the evaluator and the examples use either one.
 * The networks are built at load time from graph.json (ppokit.graph/2):
 *
 * @code
 * auto const task = ppokit::schema::LoadTaskSchema("task.json");
 * auto const graphs = ppokit::schema::LoadBlockGraph("graph.json", task);
 * using Learner = ppokit::graph::GraphLearner<ObservationSize, ActionSize>;
 * Learner learner(ppokit::schema::BuildGraph(graphs.actor), ppokit::schema::BuildGraph(graphs.critic),
 *     ppokit::schema::MakePolicyLayout(graphs, task), settings);
 * @endcode
 *
 * One update: GAE, explained variance, advantage normalization, then `epochs` passes over
 * shuffled minibatches. For each learnable sample the clipped surrogate (ppokit/core) is
 * chained with the action distribution (heads::ActionDistribution) into the actor graph;
 * every sample trains the critic on the squared error to its value target. One Adam step
 * per minibatch for each network. Everything is reproducible from `settings.seed`.
 * Bernoulli actions are stored as 1 or 0 in the action vector, categorical ones as the
 * number of the chosen category. The learner knows no formula of any distribution: it
 * binds the head outputs to the action distribution and sends its gradients back.
 *
 * The rows of a minibatch go through the graphs in batches (ReserveBatch): the forward pass
 * of a batch, the losses of its rows, then its backward pass. A batch computes what its
 * rows compute one by one, bit for bit, so the number of rows of a batch changes the speed
 * of an update and nothing else: weights, optimizer states and statistics are the same.
 *
 * Components active only in some states (task.json "active", PolicyLayout::activities)
 * are decided from the observation: an inactive one draws no random number, is 0 in the
 * action and takes no part in the likelihood, the entropy or the gradients, at collection
 * and again at update time (the observation is stored, so the test gives the same answer).
 *
 * A Gaussian head may compute its log-std from the state (LogStdSettings): the learner then
 * reads it per sample and back-propagates its gradient into the actor.
 *
 * Shared blocks (PolicyLayout::sharedBlocks, network.json "share"): a critic block may use
 * the parameters of an actor block, as an actor-critic with a common trunk. The learner
 * then optimizes one loss, policy + value_coefficient * value, with one Adam over the
 * actor and the critic's own parameters at the actor's learning rate; the shared blocks
 * receive the gradients of both networks. A minibatch over the KL bound steps nothing.
 *
 * Memory (a gru block in the actor or the critic, Recurrent()): the learner holds the state
 * of each network for every environment. A decision starts from the state the previous one
 * left; StartEpisode clears it. The caller reports every collected step with RecordStep (the
 * rollout index of its transition and how it ended): the learner keeps the states the step
 * started from. An update then cuts each environment's steps into sequences of
 * SetSequenceLength() consecutive steps, shuffles the sequences, makes each minibatch of whole
 * sequences (about `minibatch` steps) and sends them through the graphs in time order: a
 * sequence starts from its recorded states, taken as constants, starts again from the
 * recorded (zero) states where an episode starts inside it, and the gradient goes back in
 * time inside the sequence. With unchanged weights this recomputes the log-probabilities and
 * values of the collection bit for bit. The states are not saved: a load clears them, and the
 * host starts new episodes after it. A graph without memory takes none of these paths.
 *
 * Optional stabilizations of training.json (all off by default, the update is then the
 * historical one bit for bit): value normalization and value clipping of the critic
 * (core::ValueNormalizer, core::EvaluateValueError), a KL-adaptive actor learning rate and an
 * entropy schedule (ppokit/core/ppo_schedules.hpp). The rate in force and the value statistics
 * are part of the training checkpoint, in sections after the generator that a checkpoint
 * without them does not have. With shared blocks (one Adam for both networks) the
 * KL-adaptive rate is refused: it would move the critic's rate with the actor's KL.
 *
 * With DrawPerEnvironment (training.json "random": "per_environment") the actions of each
 * environment are drawn from a generator of its own (ppokit/graph/environment_random.hpp), the
 * learner's initialises the weights and shuffles. Other learners made of the same project may
 * then play some of the environments for this one (ppokit/collection/agent_exchange.hpp).
 *
 * Checkpoints are versioned artifacts (ppokit/artifacts/artifact.hpp): SaveTraining keeps
 * everything a resume needs (the next update gives the same weights, bit for bit, as if
 * training had not stopped); SavePolicy keeps the actor. Loading refuses a checkpoint of
 * another task or network with a message saying what changed.
 */
#pragma once

#include "ppokit/artifacts/artifact.hpp"
#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/core/kl.hpp"
#include "ppokit/core/ppo_settings.hpp"
#include "ppokit/core/ppo_surrogate.hpp"
#include "ppokit/graph/adam.hpp"
#include "ppokit/graph/checkpoint_io.hpp"
#include "ppokit/graph/environment_random.hpp"
#include "ppokit/graph/graph.hpp"
#include "ppokit/graph/policy_layout.hpp"
#include "ppokit/graph/probes.hpp"
#include "ppokit/heads/action_distribution.hpp"
#include "ppokit/runtime/collector.hpp"
#include "ppokit/runtime/rollout.hpp"
#include "ppokit/runtime/ppo_update_engine.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <locale>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ppokit::collection {
class AgentExchange;
}

namespace ppokit::graph {

/**
 * @brief Random numbers of an action distribution on the learner's Mersenne Twister.
 * @details The Gaussian and Bernoulli draws are the standard distributions the learner has
 * always used, so a seed gives the same actions as before the distributions were shared.
 */
class LearnerRandom final
{
public:
    explicit LearnerRandom(std::mt19937& engine) noexcept : engine_(engine) {}

    double Normal(double mean, double deviation)
    {
        std::normal_distribution<double> distribution(mean, deviation);
        return distribution(engine_);
    }

    bool Bernoulli(double probability)
    {
        std::bernoulli_distribution distribution(probability);
        return distribution(engine_);
    }

    double Uniform() noexcept { return heads::UnitUniform<double>(engine_); }

private:
    std::mt19937& engine_;
};

/** @brief Dimension-independent graph PPO engine. All per-step storage is owned by the caller or preallocated. */
class GraphLearnerCore
{
public:

    /**
     * @param actor Graph with one output per head kind the layout uses, in the order
     *        Gaussian, Bernoulli, categorical.
     * @param critic Graph with one value output.
     * @param layout Action heads, input slices of both graphs and observation normalization.
     * @param settings PPO settings, validated here; their seed seeds the sampling.
     * @param observationSize, actionSize Values of one observation and of one action (positive).
     * @throws std::invalid_argument when the layout, the graphs and the sizes disagree.
     */
    GraphLearnerCore(Graph actor, Graph critic, PolicyLayout layout, core::PpoSettings const& settings,
        std::size_t observationSize, std::size_t actionSize)
        : observationSize_(RequirePositive(observationSize)), actionSize_(RequirePositive(actionSize)),
          settings_(core::ValidatePpoSettings(settings)), actor_(std::move(actor)), critic_(std::move(critic)),
          distribution_(std::move(layout.heads), actionSize_, observationSize_),
          actorInputs_(std::move(layout.actorInputs), observationSize_), criticReadsAction_(layout.CriticReadsAction()),
          criticInputs_(std::move(layout.criticInputs), observationSize_ + (criticReadsAction_ ? actionSize_ : 0)), rng_(settings.seed),
          valueNormalizer_(settings.valueNormalization), actorLearningRate_(settings.actorLearningRate),
          entropyCoefficient_(settings.entropyCoefficient),
          observationNormalizer_(std::move(layout.observationNormalization))
    {
        if (observationNormalizer_.Enabled() && observationNormalizer_.Size() != observationSize_)
        {
            throw std::invalid_argument("PPOKit graph learner: the observation normalization covers "
                + std::to_string(observationNormalizer_.Size()) + " values, the observation has "
                + std::to_string(observationSize_));
        }
        normalizedObservation_.assign(observationNormalizer_.Enabled() ? observationSize_ : 0, 0.F);
        actorStateSize_ = actor_.StateSize();
        criticStateSize_ = criticReadsAction_ ? 0 : critic_.StateSize();
        recurrent_ = actorStateSize_ != 0 || criticStateSize_ != 0;
        ReserveEnvironments(1);
        CheckLayout();
        TieSharedBlocks(layout.sharedBlocks);
        if (Joint() && settings_.learningRateSchedule == core::LearningRateSchedule::KlAdaptive)
        {
            throw std::invalid_argument("PPOKit graph learner: learning_rate_schedule \"kl_adaptive\" changes the "
                                        "actor's rate alone, and a critic that shares actor blocks is optimized with "
                                        "the actor (one Adam): use \"constant\"");
        }
        Initialize();
        randomAtLastUpdate_ = rng_;
        ReserveBatch(DefaultBatchRows);
        if (Joint())
        {
            jointOptimizer_ =
                std::make_unique<Adam>(JointParameters(), AdamFor(settings_, settings_.actorLearningRate));
            return;
        }
        actorOptimizer_ = std::make_unique<Adam>(actor_.Parameters(), AdamFor(settings_, settings_.actorLearningRate));
        criticOptimizer_ =
            std::make_unique<Adam>(critic_.Parameters(), AdamFor(settings_, settings_.criticLearningRate));
    }

    /**
     * @brief Storage for the states of `environments` environments collected together (one
     *        after construction): Value keeps the last value of each of them.
     * @throws std::invalid_argument for zero environments.
     */
    void ReserveEnvironments(std::size_t environments)
    {
        if (environments == 0)
        {
            throw std::invalid_argument("PPOKit graph learner: at least one environment is required");
        }
        valuedObservation_.assign(environments * observationSize_, 0.F);
        knownValue_.assign(environments, 0.0);
        valueKnown_.assign(environments, 0);
        actorState_.assign(environments * actorStateSize_, 0.F);
        decisionActorState_.assign(environments * actorStateSize_, 0.F);
        criticState_.assign(environments * criticStateSize_, 0.F);
        decisionCriticState_.assign(environments * criticStateSize_, 0.F);
        keptCriticState_.assign(environments * criticStateSize_, 0.F);
        if (environmentRandom_.Enabled())
        {
            DrawPerEnvironment();
        }
    }

    /**
     * @brief The actions of each environment are drawn from a generator of its own from now on, made
     *        from the seed, the updates and the environment. Before the first decision.
     */
    void DrawPerEnvironment() { environmentRandom_.Derive(settings_.seed, updates_, Environments()); }

    /** @brief The generators of the environments; none without DrawPerEnvironment. */
    EnvironmentGenerators const& EnvironmentRandom() const noexcept { return environmentRandom_; }

    /** @brief Environments whose states the learner follows (ReserveEnvironments). */
    std::size_t Environments() const noexcept { return knownValue_.size(); }

    /**
     * @brief Samples into actionSize values; observation contains observationSize values.
     * @param observation observationSize values.
     * @param action Receives the sampled action, actionSize values.
     * @param logProbability Receives the log-probability of the sampled action.
     * @param value Receives the critic value of the observation.
     * @param environment Environment the observation comes from (see Value).
     */
    void Decide(float const* observation, float* action, double& logProbability, double& value,
        std::size_t environment = 0)
    {
        // Before anything is drawn: a refused call leaves the sampling stream where it was.
        RequireEnvironment(environment);
        if (recurrent_)
        {
            DecideWithMemory(observation, action, logProbability, value, environment);
            return;
        }
        RunActor(observation);
        LearnerRandom random(SamplingGenerator(environment));
        logProbability = distribution_.Sample(random, action);
        value = KeptValue(observation, environment);
    }

    /**
     * @brief Deterministic action: Gaussian means, 1 where a Bernoulli logit is positive, the
     *        most likely category; 0 for the inactive components.
     * @param observation observationSize values.
     * @param action Receives actionSize values.
     * @param environment Environment the observation comes from: an actor with memory
     *        continues from the state of that environment's previous step (StartEpisode).
     */
    void Mean(float const* observation, float* action, std::size_t environment = 0)
    {
        if (actorStateSize_ != 0)
        {
            RunActorWithMemory(observation, environment);
        }
        else
        {
            RunActor(observation);
        }
        distribution_.Mode(action);
    }

    /** @brief True when the critic values an action (SAC): this learner then plays the policy, and only that. */
    bool CriticReadsAction() const noexcept { return criticReadsAction_; }

    /**
     * @brief Critic value of observationSize values; 0 when CriticReadsAction.
     * @details During collection the critic is asked twice for the same state: as the next
     * value of a step, then as the value of the following decision. The last answer is kept
     * and returned for the same observation (bit for bit) while the critic cannot have
     * changed: an update or a load forgets it. Once the critic graph has been handed out
     * (Critic), its parameters may change at any time without the learner knowing, so
     * nothing is kept any more and every call evaluates the critic.
     * @param observation observationSize values.
     * @param environment Environment the observation comes from: each one keeps its own last
     *        value, so environments collected together still value each state once.
     * @throws std::out_of_range for an environment beyond those reserved.
     */
    double Value(float const* observation, std::size_t environment = 0)
    {
        RequireEnvironment(environment);
        if (criticStateSize_ != 0)
        {
            return PeekValue(observation, environment);
        }
        return KeptValue(observation, environment);
    }

    /**
     * @brief Decide for the environments `0` to `count - 1` at once: what `count` calls of
     *        Decide, environment 0 first, write and leave behind, bit for bit.
     * @details One pass of the actor over all the observations, then the actions are drawn
     * environment after environment (the sampling stream is the one of the calls in turn),
     * then one pass of the critic over the observations whose value is not kept. Networks
     * with a memory decide in turn, as they always did.
     * @param observations, actions One buffer per environment, in environment order.
     * @param logProbabilities, values `count` values.
     * @param count Environments decided for, from 0 to `count - 1`.
     * @throws std::out_of_range for more environments than reserved; what Decide throws.
     */
    void DecideAll(float const* const* observations, float* const* actions, double* logProbabilities, double* values,
        std::size_t count)
    {
        if (count == 0)
        {
            return;
        }
        RequireEnvironment(count - 1);
        if (recurrent_ || count == 1)
        {
            for (std::size_t environment = 0; environment < count; ++environment)
            {
                Decide(observations[environment], actions[environment], logProbabilities[environment],
                    values[environment], environment);
            }
            return;
        }
        for (std::size_t first = 0; first < count; first += batchRows_)
        {
            std::size_t const rows = std::min(batchRows_, count - first);
            for (std::size_t row = 0; row < rows; ++row)
            {
                RequireFinite(observations[first + row]);
                networkObservations_[row] = NetworkRow(row, observations[first + row]);
            }
            actor_.Forward(actorInputs_.BindRows(networkObservations_.data(), rows), rows);
            RequireFiniteActorOutputs();
            for (std::size_t row = 0; row < rows; ++row)
            {
                BindDistribution(row, observations[first + row]);
                LearnerRandom random(SamplingGenerator(first + row));
                logProbabilities[first + row] = distribution_.Sample(random, actions[first + row]);
            }
        }
        ValueRows(nullptr, observations, values, count);
    }

    /**
     * @brief Value for `count` observations, each of one environment: what `count` calls of
     *        Value write and keep, bit for bit, with one pass of the critic over the
     *        observations whose value is not kept. A critic with a memory values them in turn.
     * @param environments The environment of each observation (each at most once).
     * @param observations One observation per entry.
     * @param values Receives `count` values.
     * @param count Number of observations.
     * @throws std::out_of_range for an environment beyond those reserved; what Value throws.
     */
    void ValueAll(std::uint32_t const* environments, float const* const* observations, double* values,
        std::size_t count)
    {
        for (std::size_t index = 0; index < count; ++index)
        {
            RequireEnvironment(environments[index]);
        }
        if (criticStateSize_ != 0)
        {
            for (std::size_t index = 0; index < count; ++index)
            {
                values[index] = PeekValue(observations[index], environments[index]);
            }
            return;
        }
        ValueRows(environments, observations, values, count);
    }

    /**
     * @brief Critic forward passes Value has run since construction.
     * @details Tells a kept value from an evaluation, for tests and measurements of the
     * collection: a state valued twice in a row counts once.
     */
    std::uint64_t CriticEvaluations() const noexcept { return criticEvaluations_; }

    /**
     * @brief Runs one PPO update on a full rollout, then empties it.
     * @details On failure the rollout stays full and the learner, in memory, is as before
     *          the call: trained weights, Adam states, value and observation statistics, kept
     *          values, update count and generator (after the draws of the rollout), so that a
     *          retry, or a later Update, trains as if nothing had happened; only the probes,
     *          measures of the update, are left empty. The learner then remembers the failure
     *          (UpdateFailed) until the next completed update or LoadTraining, and a
     *          SaveTraining meanwhile writes update N, the last completed one.
     * @throws std::invalid_argument for a rollout that is not full or not of the learner's
     *         sizes (nothing is attempted); std::runtime_error when a loss or optimizer step
     *         becomes non-finite, or what the advantages, the threads or an allocation throw.
     */
    template<typename Buffer>
    core::UpdateStatistics Update(Buffer& buffer)
    {
        if (!buffer.Full())
        {
            throw std::invalid_argument("PPOKit graph learner: an update requires a full rollout");
        }
        if (criticReadsAction_)
        {
            throw std::invalid_argument("PPOKit graph learner: PPO does not train a critic that reads the action "
                                        "(\"from\": \"action\" in network.json)");
        }
        if (buffer[0].observation.size() != observationSize_ || buffer[0].action.size() != actionSize_)
        {
            throw std::invalid_argument("PPOKit graph learner: rollout dimensions differ from the learner");
        }
        // The passes of the update may share its rows between the learner's threads (SetParallel).
        ParallelScope const threads(parallel_);
        core::UpdateStatistics statistics;
        runtime::PpoSampleCounts counts;
        try
        {
            // Before the first change: everything below is undone in one place (RollbackUpdate).
            BeginUpdate();
            statistics.explainedVariance = runtime::PpoUpdateEngine::Prepare(buffer, settings_.gamma,
                settings_.lambda, [](std::size_t) {});
            entropyCoefficient_ = core::ScheduledEntropyCoefficient(settings_.entropySchedule,
                settings_.entropyCoefficient, settings_.finalEntropyCoefficient, settings_.entropyScheduleUpdates,
                updates_);
            PublishValueTargets(buffer);
            updateEngine_.ResetOrder(buffer.Size());
            // The critic and the scale of its values change from the first minibatch on.
            ForgetKeptValues();
            ResetProbes();
            ResetStepMeasures();
            counts = recurrent_ ? TrainSequenceEpochs(buffer, statistics) : TrainEpochs(buffer, statistics);
            if (observationNormalizer_.Running())
            {
                statistics.normalizationKl = PublishObservationStatistics(buffer);
            }
        }
        catch (...)
        {
            RollbackUpdate();
            throw;
        }
        probing_ = false;
        runtime::PpoUpdateEngine::Finalize(statistics, counts);
        ReportStabilization(statistics, counts);
        buffer.Clear();
        recordedSteps_ = 0;
        statistics.updates = ++updates_;
        AdaptActorLearningRate(statistics, counts);
        randomAtLastUpdate_ = rng_;
        environmentRandom_.MarkUpdate();
        updateFailed_ = false;
        beforeUpdate_.Release();
        return statistics;
    }

    /**
     * @brief Threads the passes of the following updates may share their rows between
     *        (ppokit/graph/parallel.hpp); null, as after construction, for the calling thread alone.
     * @details They change the time an update takes and nothing it computes. They start at
     * the first pass large enough for them: a start-up that throws (memory) fails that update,
     * which is undone as any failed update. `threads` must outlive the learner or be
     * withdrawn (null) first.
     */
    void SetParallel(Parallel* threads) noexcept { parallel_ = threads; }

    /** @brief Actor learning rate the next update steps with (the schedule's when it adapts). */
    double ActorLearningRate() const noexcept { return actorLearningRate_; }

    /** @brief Statistics of the value targets (identity while fewer than two were seen). */
    core::ValueNormalizer const& ValueStatistics() const noexcept { return valueNormalizer_; }

    /** @brief The observation normalization the networks read through (task.json "normalize"). */
    core::ObservationNormalizer const& ObservationStatistics() const noexcept { return observationNormalizer_; }

    /** @brief True when the actor or the critic has a memory (a gru block): see RecordStep. */
    bool Recurrent() const noexcept { return recurrent_; }

    /** @brief Steps of a sequence after construction: enough to learn a short memory. */
    static constexpr std::size_t DefaultSequenceLength = 16;

    /**
     * @brief Consecutive steps an update of networks with memory learns through (training.json
     *        "sequence_length"); networks without memory do not use it.
     * @throws std::invalid_argument for zero steps.
     */
    void SetSequenceLength(std::size_t steps)
    {
        if (steps == 0)
        {
            throw std::invalid_argument("PPOKit graph learner: a sequence holds at least one step");
        }
        sequenceLength_ = steps;
        if (recurrent_)
        {
            ReserveBatch(batchRows_);
        }
    }

    /**
     * @brief Networks with memory: storage for the states of the `rows` steps of a rollout
     *        (the capacity of the buffer given to Update).
     */
    void ReserveRollout(std::size_t rows)
    {
        rolloutActorStates_.assign(rows * actorStateSize_, 0.F);
        rolloutCriticStates_.assign(rows * criticStateSize_, 0.F);
        rolloutRows_ = rows;
        recordedSteps_ = 0;
    }

    /**
     * @brief Networks with memory: reports the step that followed the last Decide of
     *        `environment`, once per collected step.
     * @param row Index in the rollout of the transition of that step.
     * @param environment Environment of that step.
     * @param end How the step ended: after the end of an episode the next decision of the
     *        environment starts from cleared states.
     * @throws std::out_of_range for a row beyond ReserveRollout or an unknown environment.
     */
    void RecordStep(std::size_t row, std::size_t environment, runtime::StepEnd end)
    {
        RequireEnvironment(environment);
        if (row >= rolloutRows_)
        {
            throw std::out_of_range("PPOKit graph learner: step " + std::to_string(row) + " of a rollout of "
                + std::to_string(rolloutRows_) + " (ReserveRollout)");
        }
        std::copy_n(decisionActorState_.data() + environment * actorStateSize_, actorStateSize_,
            rolloutActorStates_.data() + row * actorStateSize_);
        std::copy_n(decisionCriticState_.data() + environment * criticStateSize_, criticStateSize_,
            rolloutCriticStates_.data() + row * criticStateSize_);
        ++recordedSteps_;
        if (runtime::EndsEpisode(end))
        {
            StartEpisode(environment);
        }
    }

    /**
     * @brief The next decision of `environment` starts an episode: the memory of its networks
     *        is cleared (zero states). Nothing to do for networks without memory.
     * @throws std::out_of_range for an unknown environment.
     */
    void StartEpisode(std::size_t environment)
    {
        RequireEnvironment(environment);
        std::fill_n(actorState_.data() + environment * actorStateSize_, actorStateSize_, 0.F);
        std::fill_n(criticState_.data() + environment * criticStateSize_, criticStateSize_, 0.F);
        if (criticStateSize_ != 0)
        {
            // The value kept for this environment was computed from the state just cleared.
            valueKnown_[environment] = 0;
        }
    }

    /** @brief Every environment starts an episode (StartEpisode): after a load, or when the host resets them all. */
    void StartEpisodes()
    {
        for (std::size_t environment = 0; environment < Environments(); ++environment)
        {
            StartEpisode(environment);
        }
    }

    /**
     * @brief Log standard deviation of one Gaussian component (head order): the learned one,
     *        or, when it depends on the state, the one of the last actor forward pass.
     * @throws std::logic_error for a policy without Gaussian action, std::out_of_range for a
     *         component it does not have.
     */
    double LogStd(std::size_t component) const
    {
        if (gaussianHead_ == nullptr)
        {
            throw std::logic_error("PPOKit graph learner: a policy without Gaussian action has no log-std");
        }
        return gaussianHead_->CurrentLogStd(component);
    }

    /**
     * @brief The action distribution as the last actor forward pass bound it: valid after
     *        Mean or Decide, until the next call that runs the actor (Mean, Decide, Update,
     *        a load).
     * @details Read-only, for inspection tools (the decision X-ray): its Outputs() are the
     * means, log standard deviations and logits the last action was chosen from. Reading it
     * runs no network, draws no random number and moves no memory.
     * @return The distribution; before the first Mean or Decide its outputs are null.
     */
    heads::ActionDistribution<double> const& Distribution() const noexcept { return distribution_; }

    /** @brief True when critic blocks share actor parameters: one loss and one optimizer. */
    bool Joint() const noexcept { return !ties_.empty(); }

    /** @brief Rows of a batch after construction: enough to share the per-pass work, small enough for the cache. */
    static constexpr std::size_t DefaultBatchRows = 64;

    /**
     * @brief Rows an update sends through the graphs at once (at least one).
     * @details Allocates the storage of the batch; an update then allocates nothing. The
     * result of an update does not depend on it.
     */
    void ReserveBatch(std::size_t rows)
    {
        if (recurrent_)
        {
            // A pass holds whole sequences: at least one must fit.
            rows = std::max(rows, sequenceLength_);
        }
        ForgetKeptValues();
        // An update reads the gradients of the parameters only.
        actor_.SkipInputGradients();
        critic_.SkipInputGradients();
        actor_.Reserve(rows);
        critic_.Reserve(rows);
        actorInputs_.Reserve(rows);
        criticInputs_.Reserve(rows);
        batchRows_ = rows;
        batchIndices_.assign(rows, 0);
        batchObservations_.assign(rows, nullptr);
        networkObservations_.assign(rows, nullptr);
        normalizedBatch_.assign(observationNormalizer_.Enabled() ? rows * observationSize_ : 0, 0.F);
        rowLogProbabilities_.assign(2 * rows, 0.0);
        gaussianGradient_.assign(rows * distribution_.GaussianSize(), 0.F);
        bernoulliGradient_.assign(rows * distribution_.BernoulliSize(), 0.F);
        categoricalGradient_.assign(rows * distribution_.CategoricalLogits(), 0.F);
        valueGradient_.assign(rows, 0.F);
        actorStateRows_.assign(rows, nullptr);
        criticStateRows_.assign(rows, nullptr);
        PointOutputGradients();
    }

    /**
     * @brief Probes measured during the next updates (null: off, the default).
     * @details The probes must be this learner's ActorProbes() and CriticProbes(); they are
     * reset at the start of each update and fed during its last epoch.
     */
    void SetProbes(GraphProbes* actor, GraphProbes* critic) noexcept
    {
        actorProbes_ = actor;
        criticProbes_ = critic;
    }

    /**
     * @brief True from an Update that failed (and was undone) until the next completed
     *        Update or LoadTraining.
     */
    bool UpdateFailed() const noexcept { return updateFailed_; }

    /**
     * @brief Writes everything a resume needs, atomically: networks, Adam, random state, update count.
     * @details After a failed update (UpdateFailed) it writes update N, the last completed one,
     *          byte for byte what a save at N wrote: the weights, Adam states, statistics and
     *          update count in memory are those of update N (the failure undid the rest), and
     *          the generator written is the copy kept at update N, before the draws of the
     *          rollout the update could not learn from. The learner in memory is unchanged.
     * @param path Destination file, replaced atomically.
     * @param identity What these networks are (schema::ArtifactIdentityOf of the task and graph).
     */
    void SaveTraining(std::filesystem::path const& path, artifacts::ArtifactIdentity const& identity)
    {
        Write(path, identity, artifacts::ArtifactKind::Training);
    }

    /** @brief Writes the actor alone, for evaluation and inference. */
    void SavePolicy(std::filesystem::path const& path, artifacts::ArtifactIdentity const& identity)
    {
        Write(path, identity, artifacts::ArtifactKind::Policy);
    }

    /**
     * @brief Resumes from a training checkpoint.
     * @param path Training checkpoint written by SaveTraining.
     * @param expected Identity of the networks this learner was built from.
     * @return The header of the checkpoint, read with the bytes loaded (one opening of the file).
     * @throws artifacts::ArtifactMismatch for another task or network; std::runtime_error
     *         for a policy checkpoint or a damaged file. The learner is unchanged on failure.
     */
    artifacts::ArtifactHeader LoadTraining(
        std::filesystem::path const& path, artifacts::ArtifactIdentity const& expected)
    {
        ForgetKeptValues();
        artifacts::ArtifactHeader header = Read(path, expected, true);
        StartEpisodes();
        return header;
    }

    /**
     * @brief Loads the actor of a policy or training checkpoint; the critic and optimizers are
     *        unchanged, except the shared blocks, which are the actor's.
     * @return The header of the checkpoint, read with the bytes loaded (one opening of the file).
     */
    artifacts::ArtifactHeader LoadPolicy(
        std::filesystem::path const& path, artifacts::ArtifactIdentity const& expected)
    {
        ForgetKeptValues();
        artifacts::ArtifactHeader header = Read(path, expected, false);
        StartEpisodes();
        return header;
    }

    /**
     * @brief The actor learns nothing before update `updates` is made: the critic learns alone until then.
     * @throws std::invalid_argument when both networks share blocks: they learn together.
     */
    void HoldActor(std::uint64_t updates)
    {
        if (updates != 0 && Joint())
        {
            throw std::invalid_argument("PPOKit graph learner: the critic shares blocks with the actor (network.json \"share\"), so "
                                        "it cannot learn alone first: remove the sharing, or write \"critic_updates\": 0 in \"improve\" of training.json");
        }
        heldUpdates_ = updates;
    }
    /** @brief The Gaussian head of the actor; null without one. */
    HeadNode* GaussianHead() noexcept { return gaussianHead_; }
    heads::ActionHeads const& Heads() const noexcept { return distribution_.Heads(); }

    /** @brief Updates made, including those of a loaded training state. */
    std::uint64_t Updates() const noexcept { return updates_; }
    /**
     * @brief Probes of the actor blocks, for SetProbes.
     * @details Probes only read the graph. The learner builds them itself so that probing
     * does not hand out a graph the caller could change (see Critic).
     */
    GraphProbes ActorProbes() { return GraphProbes(actor_); }
    /** @brief Probes of the critic blocks, for SetProbes; the value kept by Value stays valid. */
    GraphProbes CriticProbes() { return GraphProbes(critic_); }

    /**
     * @brief Actor graph, for checkpoints, inspection and tests.
     * @details Changing it cannot change a value kept by Value: a critic that shares actor
     * blocks evaluates its own copies of them, which only an update or a load refresh, and
     * both forget the kept value.
     */
    Graph& Actor() noexcept { return actor_; }
    /**
     * @brief Critic graph, for checkpoints, inspection and tests.
     * @details The caller may keep the reference and change a parameter at any later time,
     * which the learner cannot see. From this call on Value therefore keeps nothing: every
     * call evaluates the critic (same values, one more forward pass per collected step).
     * Use CriticProbes to probe the critic without giving up the kept value.
     */
    Graph& Critic() noexcept
    {
        keepsValue_ = false;
        ForgetKeptValues();
        return critic_;
    }

private:
    /** @brief Shares the environments of a rollout between learners: it reads and fills what follows. */
    friend class collection::AgentExchange;

    /** @brief The snapshot of UpdatedValues an update is undone with. */
    using UpdatedState = runtime::UpdateSnapshot<std::mt19937, core::ValueNormalizer, core::ObservationNormalizer,
        double, std::vector<std::uint8_t>>;

    static std::size_t RequirePositive(std::size_t dimension)
    {
        if (dimension == 0)
        {
            throw std::invalid_argument("PPOKit graph learner: dimensions must be positive");
        }
        return dimension;
    }

    /** @brief Checks that heads, inputs and sizes describe the same policy, and locates each head output. */
    void CheckLayout()
    {
        bool const gaussian = distribution_.GaussianSize() != 0;
        bool const bernoulli = distribution_.BernoulliSize() != 0;
        bool const categorical = distribution_.CategoricalLogits() != 0;
        std::size_t const expectedOutputs = (gaussian ? 1 : 0) + (bernoulli ? 1 : 0) + (categorical ? 1 : 0);
        if (actor_.OutputCount() != expectedOutputs)
        {
            throw std::invalid_argument("PPOKit graph learner: the actor needs one output per head kind, Gaussian "
                                        "first, then Bernoulli, then categorical");
        }
        std::size_t output = 0;
        if (gaussian)
        {
            gaussianHead_ = RequireHead(output, HeadKind::Gaussian, distribution_.GaussianSize(), "Gaussian");
            ++output;
        }
        if (bernoulli)
        {
            bernoulliOutput_ = output;
            RequireHead(output, HeadKind::Bernoulli, distribution_.BernoulliSize(), "Bernoulli");
            ++output;
        }
        if (categorical)
        {
            categoricalOutput_ = output;
            RequireHead(output, HeadKind::Categorical, distribution_.CategoricalLogits(), "categorical");
        }
        RequireInputs(actor_, actorInputs_, "actor");
        RequireInputs(critic_, criticInputs_, "critic");
        if (critic_.OutputCount() != 1 || critic_.OutputShape() != Shape::Vector(1))
        {
            throw std::invalid_argument("PPOKit graph learner: the critic outputs one value");
        }
    }

    /** @brief Head node of actor output `output`, checked against its kind and number of outputs. */
    HeadNode* RequireHead(std::size_t output, HeadKind kind, std::size_t outputs, char const* name)
    {
        HeadNode* const head = dynamic_cast<HeadNode*>(&actor_.At(actor_.OutputId(output)));
        if (head == nullptr || head->Kind() != kind || head->OutputShape() != Shape::Vector(outputs))
        {
            throw std::invalid_argument(std::string("PPOKit graph learner: the ") + name + " head must give "
                + std::to_string(outputs) + " output(s)");
        }
        return head;
    }

    static void RequireInputs(Graph const& network, InputBinder const& inputs, char const* name)
    {
        bool matches = network.InputCount() == inputs.Slices().size();
        for (std::size_t input = 0; matches && input < inputs.Slices().size(); ++input)
        {
            matches = network.InputShape(input) == inputs.Slices()[input].shape;
        }
        if (!matches)
        {
            throw std::invalid_argument(std::string("PPOKit graph learner: the ") + name
                + " inputs differ from its layout slices");
        }
    }

    /** @brief Weights from the seed, then the initial log-std; the order is part of reproducibility. */
    void Initialize()
    {
        actor_.Initialize(rng_);
        critic_.Initialize(rng_);
        CopySharedValues();
        if (gaussianHead_ != nullptr && !gaussianHead_->StateDependentLogStd())
        {
            std::vector<float>& logStd = gaussianHead_->LogStd().value;
            std::fill(logStd.begin(), logStd.end(), static_cast<float>(settings_.initialLogStd));
        }
    }

    /** @brief The gradient of each actor output is the batch gradient of its head. */
    void PointOutputGradients()
    {
        outputGradients_.assign(actor_.OutputCount(), nullptr);
        if (!gaussianGradient_.empty())
        {
            outputGradients_[0] = gaussianGradient_.data();
        }
        if (!bernoulliGradient_.empty())
        {
            outputGradients_[bernoulliOutput_] = bernoulliGradient_.data();
        }
        if (!categoricalGradient_.empty())
        {
            outputGradients_[categoricalOutput_] = categoricalGradient_.data();
        }
    }

    /** @brief What the actions of `environment` are drawn from: its generator, or the learner's. */
    std::mt19937& SamplingGenerator(std::size_t environment) noexcept
    {
        return environmentRandom_.Enabled() ? environmentRandom_[environment] : rng_;
    }

    void RequireEnvironment(std::size_t environment) const
    {
        if (environment >= knownValue_.size())
        {
            RefuseEnvironment(environment);
        }
    }

    /** @brief Apart from the check, which runs at every step. */
    [[noreturn]] void RefuseEnvironment(std::size_t environment) const
    {
        throw std::out_of_range("PPOKit graph learner: environment " + std::to_string(environment) + " of "
            + std::to_string(knownValue_.size()));
    }

    /** @brief Value for a reserved environment: the one kept for this observation, or the critic's. */
    double KeptValue(float const* observation, std::size_t environment)
    {
        float* const valued = &valuedObservation_[environment * observationSize_];
        if (valueKnown_[environment] != 0
            && std::memcmp(observation, valued, observationSize_ * sizeof(float)) == 0)
        {
            return knownValue_[environment];
        }
        double const value = EvaluateCritic(observation);
        if (keepsValue_)
        {
            knownValue_[environment] = value;
            std::copy_n(observation, observationSize_, valued);
            valueKnown_[environment] = 1;
        }
        return value;
    }

    /**
     * @brief KeptValue for `count` observations at once: the values kept are read, the others
     *        come from passes of the critic over up to a batch of them, and are kept in turn.
     * @param environments The environment of each observation; null for `0 .. count - 1`.
     */
    void ValueRows(std::uint32_t const* environments, float const* const* observations, double* values,
        std::size_t count)
    {
        std::size_t next = 0;
        if (criticReadsAction_)
        {
            for (; next < count; ++next) values[next] = EvaluateCritic(observations[next]);
        }
        while (next < count)
        {
            // The observations of this pass: those whose value is not kept, up to a batch of them.
            std::size_t rows = 0;
            for (; next < count && rows < batchRows_; ++next)
            {
                std::size_t const environment = environments != nullptr ? environments[next] : next;
                float const* const observation = observations[next];
                if (valueKnown_[environment] != 0
                    && std::memcmp(observation, &valuedObservation_[environment * observationSize_],
                           observationSize_ * sizeof(float)) == 0)
                {
                    values[next] = knownValue_[environment];
                    continue;
                }
                RequireFinite(observation);
                batchIndices_[rows] = next;
                networkObservations_[rows] = NetworkRow(rows, observation);
                ++rows;
            }
            if (rows == 0)
            {
                continue;
            }
            float const* const outputs = critic_.Forward(criticInputs_.BindRows(networkObservations_.data(), rows), rows).values;
            for (std::size_t row = 0; row < rows; ++row)
            {
                std::size_t const index = batchIndices_[row];
                std::size_t const environment = environments != nullptr ? environments[index] : index;
                ++criticEvaluations_;
                double const value = RequireFiniteValue(valueNormalizer_.Denormalize(outputs[row]));
                values[index] = value;
                if (keepsValue_)
                {
                    knownValue_[environment] = value;
                    std::copy_n(observations[index], observationSize_, &valuedObservation_[environment * observationSize_]);
                    valueKnown_[environment] = 1;
                }
            }
        }
    }

    /** @brief The critic may have changed: no value kept by Value holds any more. */
    void ForgetKeptValues() noexcept { std::fill(valueKnown_.begin(), valueKnown_.end(), std::uint8_t{0}); }

    /** @brief Forward pass of the critic on one observation, checked and counted. */
    double EvaluateCritic(float const* observation)
    {
        RequireFinite(observation);
        if (criticReadsAction_) return 0.0;
        ++criticEvaluations_;
        // Collection, the GAE and the bootstrap read values in the environment's scale.
        return RequireFiniteValue(valueNormalizer_.Denormalize(critic_.Forward(criticInputs_.Bind(NetworkInput(observation))).values[0]));
    }

    static double RequireFiniteValue(double value)
    {
        if (!std::isfinite(value))
        {
            throw std::runtime_error("PPOKit graph learner: non-finite critic output");
        }
        return value;
    }

    void RequireFinite(float const* observation) const
    {
        for (std::size_t index = 0; index < observationSize_; ++index)
        {
            if (!std::isfinite(observation[index]))
            {
                throw std::invalid_argument("PPOKit graph learner: non-finite observation");
            }
        }
    }

    /** @brief Forward pass of the actor, then binds its head outputs and the observation to the action distribution. */
    void RunActor(float const* observation)
    {
        RequireFinite(observation);
        actor_.Forward(actorInputs_.Bind(NetworkInput(observation)));
        RequireFiniteActorOutputs();
        BindDistribution(0, observation);
    }

    /**
     * @brief Decide of networks with memory: each network starts from the state of
     *        `environment`, which then becomes the state after this step. The states the
     *        decision started from are kept for RecordStep.
     */
    void DecideWithMemory(float const* observation, float* action, double& logProbability, double& value,
        std::size_t environment)
    {
        std::copy_n(actorState_.data() + environment * actorStateSize_, actorStateSize_,
            decisionActorState_.data() + environment * actorStateSize_);
        std::copy_n(criticState_.data() + environment * criticStateSize_, criticStateSize_,
            decisionCriticState_.data() + environment * criticStateSize_);
        RunActorWithMemory(observation, environment);
        LearnerRandom random(SamplingGenerator(environment));
        logProbability = distribution_.Sample(random, action);
        value = criticStateSize_ != 0 ? AdvanceCritic(observation, environment) : KeptValue(observation, environment);
    }

    /** @brief RunActor from the actor state of `environment`, which takes the state after the step. */
    void RunActorWithMemory(float const* observation, std::size_t environment)
    {
        RequireEnvironment(environment);
        float* const state = actorState_.data() + environment * actorStateSize_;
        actorStateRows_[0] = state;
        actor_.BindStates(actorStateRows_.data());
        RunActor(observation);
        actor_.ReadStates(0, state);
    }

    /**
     * @brief Value of a critic with memory for an observation of `environment`, without
     *        moving its state: the value a step is bootstrapped on.
     * @details The value and the state the critic would move to are kept, as Value keeps
     * the value of a critic without memory: the decision that follows on the same
     * observation takes both (AdvanceCritic) instead of evaluating the critic again.
     */
    double PeekValue(float const* observation, std::size_t environment)
    {
        RequireEnvironment(environment);
        float* const valued = &valuedObservation_[environment * observationSize_];
        if (valueKnown_[environment] != 0
            && std::memcmp(observation, valued, observationSize_ * sizeof(float)) == 0)
        {
            return knownValue_[environment];
        }
        criticStateRows_[0] = criticState_.data() + environment * criticStateSize_;
        critic_.BindStates(criticStateRows_.data());
        double const value = EvaluateCritic(observation);
        if (keepsValue_)
        {
            knownValue_[environment] = value;
            std::copy_n(observation, observationSize_, valued);
            critic_.ReadStates(0, keptCriticState_.data() + environment * criticStateSize_);
            valueKnown_[environment] = 1;
        }
        return value;
    }

    /**
     * @brief Value of a critic with memory for the observation a decision is made on: the
     *        critic state of `environment` moves to the state after this step.
     */
    double AdvanceCritic(float const* observation, std::size_t environment)
    {
        float* const state = criticState_.data() + environment * criticStateSize_;
        float const* const valued = &valuedObservation_[environment * observationSize_];
        double value = 0.0;
        if (valueKnown_[environment] != 0
            && std::memcmp(observation, valued, observationSize_ * sizeof(float)) == 0)
        {
            // PeekValue already ran this step from this state: its value and its next state.
            value = knownValue_[environment];
            std::copy_n(keptCriticState_.data() + environment * criticStateSize_, criticStateSize_, state);
        }
        else
        {
            criticStateRows_[0] = state;
            critic_.BindStates(criticStateRows_.data());
            value = EvaluateCritic(observation);
            critic_.ReadStates(0, state);
        }
        // The state moved: what was kept for the state before no longer holds.
        valueKnown_[environment] = 0;
        return value;
    }

    /** @brief Checks the head outputs of every row of the last actor forward pass. */
    void RequireFiniteActorOutputs() const
    {
        for (std::size_t output = 0; output < actor_.OutputCount(); ++output)
        {
            Signal const head = actor_.Output(output);
            std::size_t const count = actor_.Rows() * actor_.OutputShape(output).width;
            for (std::size_t index = 0; index < count; ++index)
            {
                if (!std::isfinite(head.values[index]))
                {
                    throw std::runtime_error("PPOKit graph learner: non-finite actor output");
                }
            }
        }
    }

    /**
     * @brief Binds the head outputs of row `row` of the last actor forward pass, and the
     *        observation that row was computed from, to the action distribution.
     */
    void BindDistribution(std::size_t row, float const* observation)
    {
        heads::HeadOutputs outputs;
        if (gaussianHead_ != nullptr)
        {
            outputs.gaussianMeans = actor_.Output(0).values + row * distribution_.GaussianSize();
            outputs.gaussianLogStd = gaussianHead_->CurrentLogStdValues(row);
        }
        if (distribution_.BernoulliSize() != 0)
        {
            outputs.bernoulliLogits = actor_.Output(bernoulliOutput_).values + row * distribution_.BernoulliSize();
        }
        if (distribution_.CategoricalLogits() != 0)
        {
            outputs.categoricalLogits =
                actor_.Output(categoricalOutput_).values + row * distribution_.CategoricalLogits();
        }
        distribution_.Bind(outputs, observation);
    }

    /** @brief Shuffle and train each epoch, measuring block probes during the final pass. */
    template<typename Buffer>
    runtime::PpoSampleCounts TrainEpochs(Buffer const& buffer, core::UpdateStatistics& statistics)
    {
        return updateEngine_.RunEpochs(settings_.epochs, settings_.minibatch,
            [this](auto& order) { std::shuffle(order.begin(), order.end(), rng_); },
            [this](std::size_t epoch) {
                probing_ = epoch + 1 == settings_.epochs && (actorProbes_ != nullptr || criticProbes_ != nullptr);
            },
            [this, &buffer, &statistics](std::size_t start, std::size_t end) {
                return TrainMinibatch(buffer, start, end, statistics);
            },
            [](std::size_t) {});
    }

    /**
     * @brief One optimizer step of each network; returns the number of actor samples.
     * @details Each sample contributes its derivative divided by the number of samples of its
     * loss, so that the step size does not depend on the minibatch size.
     */
    template<typename Buffer>
    std::size_t TrainMinibatch(Buffer const& buffer, std::size_t start, std::size_t end,
        core::UpdateStatistics& statistics)
    {
        actor_.ZeroGradients();
        critic_.ZeroGradients();
        double const size = static_cast<double>(end - start);
        // The actor loss is a mean over the rows that train it, the critic loss over all rows:
        // a row that is not learnable must not dilute the policy gradient or the KL estimate.
        std::size_t const actorSamples = CountLearnable(buffer, start, end);
        double const actorSize = static_cast<double>(actorSamples);
        minibatchSampledKl_ = 0.0;
        // Batch after batch, in the order of the rows: every gradient accumulates as row by row.
        for (std::size_t batchStart = start; batchStart < end; batchStart += batchRows_)
        {
            std::size_t const batchEnd = std::min(end, batchStart + batchRows_);
            AccumulateActorBatch(buffer, batchStart, batchEnd, actorSize, statistics);
            AccumulateCriticBatch(buffer, batchStart, batchEnd, size, statistics);
        }
        return StepMinibatch(actorSamples, statistics);
    }

    /**
     * @brief The optimizer steps of a minibatch whose gradients are accumulated.
     * @param actorSamples Rows of the minibatch that train the actor.
     * @return `actorSamples`.
     */
    std::size_t StepMinibatch(std::size_t actorSamples, core::UpdateStatistics& statistics)
    {
        if (probing_)
        {
            ObserveProbeGradients();
        }
        // The KL guard: a minibatch that moved the policy too far does not step the actor
        // (nor, with shared blocks, anything: the loss is one).
        bool const actorAllowed = core::ActorStepAllowed(minibatchSampledKl_, settings_.targetKl);
        if (!actorAllowed)
        {
            ++statistics.actorKlSkips;
        }
        if (Joint())
        {
            if (actorAllowed)
            {
                StepJoint();
            }
            return actorSamples;
        }
        // Without any learnable row the actor has no gradient: stepping would only apply momentum.
        if (actorAllowed && actorSamples != 0 && !ActorHeld())
        {
            actorSteps_.Add(ClipGradients(*actorOptimizer_));
            actorOptimizer_->Step();
            ClampLogStd();
        }
        criticSteps_.Add(ClipGradients(*criticOptimizer_));
        criticOptimizer_->Step();
        return actorSamples;
    }

    bool ActorHeld() const noexcept { return updates_ < heldUpdates_; }

    /** @brief Rows of a minibatch that train the actor. */
    template<typename Buffer>
    std::size_t CountLearnable(Buffer const& buffer, std::size_t start, std::size_t end) const noexcept
    {
        std::size_t learnable = 0;
        for (std::size_t position = start; position < end; ++position)
        {
            learnable += buffer[updateEngine_.IndexAt(position)].learnable ? 1 : 0;
        }
        return learnable;
    }

    /** @brief The shared blocks sum both gradients, one Adam step, then the critic copies follow. */
    void StepJoint()
    {
        for (auto const& [actorParameter, criticParameter] : ties_)
        {
            for (std::size_t index = 0; index < actorParameter->gradient.size(); ++index)
            {
                actorParameter->gradient[index] += criticParameter->gradient[index];
            }
        }
        actorSteps_.Add(ClipGradients(*jointOptimizer_));
        jointOptimizer_->Step();
        ClampLogStd();
        CopySharedValues();
    }

    /**
     * @brief Applies max_gradient_norm to the tensors of one optimizer (one loss), if set.
     * @return The global norm of their gradients before clipping, for the update's statistics.
     */
    double ClipGradients(Adam& optimizer) const
    {
        if (settings_.maxGradientNorm > 0.0)
        {
            return optimizer.ClipGradientNorm(settings_.maxGradientNorm);
        }
        return optimizer.GradientNorm();
    }

    /**
     * @brief Gathers the rows at positions `start .. end` of the shuffled order as one batch.
     * @param learnableOnly Keep only the rows that train the actor.
     * @return The number of rows of the batch, their observations checked.
     */
    template<typename Buffer>
    std::size_t SelectBatch(Buffer const& buffer, std::size_t start, std::size_t end, bool learnableOnly)
    {
        std::size_t rows = 0;
        for (std::size_t position = start; position < end; ++position)
        {
            std::size_t const index = updateEngine_.IndexAt(position);
            auto const& transition = buffer[index];
            if (learnableOnly && !transition.learnable)
            {
                continue;
            }
            RequireFinite(transition.observation.data());
            batchIndices_[rows] = index;
            batchObservations_[rows] = transition.observation.data();
            networkObservations_[rows] = NetworkRow(rows, transition.observation.data());
            ++rows;
        }
        return rows;
    }

    /**
     * @brief Chains the clipped surrogate with the action distribution into the actor
     *        gradients, for the learnable rows at positions `start .. end`.
     * @param actorSamples Learnable rows of the minibatch: the actor loss is their mean.
     */
    template<typename Buffer>
    void AccumulateActorBatch(Buffer const& buffer, std::size_t start, std::size_t end, double actorSamples,
        core::UpdateStatistics& statistics)
    {
        std::size_t const rows = SelectBatch(buffer, start, end, true);
        if (rows == 0)
        {
            return;
        }
        actor_.Forward(actorInputs_.BindRows(networkObservations_.data(), rows), rows);
        RequireFiniteActorOutputs();
        if (probing_ && actorProbes_ != nullptr)
        {
            actorProbes_->ObserveForward();
        }
        for (std::size_t row = 0; row < rows; ++row)
        {
            AccumulateActorRow(buffer[batchIndices_[row]], row, actorSamples, statistics);
        }
        actor_.Backward(outputGradients_.data(), outputGradients_.size());
    }

    /**
     * @brief The clipped surrogate of one learnable transition, computed at row `row` of the
     *        last actor forward pass: its head gradients and its share of the statistics.
     * @param actorSamples Learnable rows of the minibatch: the actor loss is their mean.
     */
    template<typename Transition>
    void AccumulateActorRow(Transition const& transition, std::size_t row, double actorSamples,
        core::UpdateStatistics& statistics)
    {
        BindDistribution(row, transition.observation.data());
        double const logProbability = distribution_.LogProbability(transition.action.data());
        auto const surrogate = core::EvaluateClippedSurrogate(logProbability, transition.logProbability,
            transition.advantage, settings_.clip);
        if (!std::isfinite(surrogate.objective))
        {
            throw std::runtime_error("PPOKit graph learner: non-finite PPO objective");
        }
        double entropy = 0;
        distribution_.Differentiate(transition.action.data(), surrogate.logProbabilityGradient,
            entropyCoefficient_, actorSamples, entropy);
        SendHeadGradients(row);
        statistics.policyLoss += -surrogate.objective - entropyCoefficient_ * entropy;
        statistics.entropy += entropy;
        statistics.approximateKl += core::ApproximateKl(surrogate.logRatio);
        minibatchSampledKl_ += core::SampledKl(surrogate.guardLogRatio) / actorSamples;
        statistics.clipFraction += surrogate.outsideClipRange ? 1.0 : 0.0;
    }

    /**
     * @brief Copies the gradients of the action distribution into row `row` of the head
     *        gradients of the batch.
     * @details A learned log-std is a parameter: its gradient accumulates over the minibatch.
     * A log-std computed from the state takes the gradient of its row, which Backward
     * consumes (the head zeroed it during the forward pass).
     */
    void SendHeadGradients(std::size_t row)
    {
        std::size_t const gaussian = distribution_.GaussianSize();
        std::size_t const bernoulli = distribution_.BernoulliSize();
        std::size_t const categorical = distribution_.CategoricalLogits();
        if (gaussianHead_ != nullptr)
        {
            float* const logStdGradient = gaussianHead_->StateDependentLogStd()
                ? &gaussianHead_->LogStdGradient()[row * gaussian]
                : gaussianHead_->LogStd().gradient.data();
            for (std::size_t component = 0; component < gaussian; ++component)
            {
                gaussianGradient_[row * gaussian + component] =
                    static_cast<float>(distribution_.MeanGradients()[component]);
                logStdGradient[component] += static_cast<float>(distribution_.LogStdGradients()[component]);
            }
        }
        for (std::size_t component = 0; component < bernoulli; ++component)
        {
            bernoulliGradient_[row * bernoulli + component] =
                static_cast<float>(distribution_.BernoulliGradients()[component]);
        }
        for (std::size_t logit = 0; logit < categorical; ++logit)
        {
            categoricalGradient_[row * categorical + logit] =
                static_cast<float>(distribution_.CategoricalGradients()[logit]);
        }
    }

    /** @brief Gradient of (V(s) - target)^2, averaged over the minibatch, for the rows at positions `start .. end`. */
    template<typename Buffer>
    void AccumulateCriticBatch(Buffer const& buffer, std::size_t start, std::size_t end, double minibatchSize,
        core::UpdateStatistics& statistics)
    {
        std::size_t const rows = SelectBatch(buffer, start, end, false);
        std::vector<Signal> const& inputs = criticInputs_.BindRows(networkObservations_.data(), rows);
        float const* const values = critic_.Forward(inputs, rows).values;
        if (probing_ && criticProbes_ != nullptr)
        {
            criticProbes_->ObserveForward();
        }
        AccumulateValueErrors(buffer, values, rows, minibatchSize, statistics);
        critic_.Backward(valueGradient_.data());
    }

    /**
     * @brief Gradient of the squared error of the `rows` values of the last critic forward
     *        pass to the value targets of the batch rows, averaged over the minibatch.
     */
    template<typename Buffer>
    void AccumulateValueErrors(Buffer const& buffer, float const* values, std::size_t rows, double minibatchSize,
        core::UpdateStatistics& statistics)
    {
        // With shared blocks the value loss is weighted in the one loss; alone it has its own optimizer.
        double const weight = Joint() ? settings_.valueCoefficient : 1.0;
        for (std::size_t row = 0; row < rows; ++row)
        {
            auto const& transition = buffer[batchIndices_[row]];
            // The output, the target and the collection value, all in the critic's scale.
            core::ValueError<double> const error = core::EvaluateValueError(RequireFiniteValue(values[row]),
                valueNormalizer_.Normalize(transition.valueTarget), collectionScale_.Normalize(transition.value),
                settings_.valueClip);
            // The network takes a float: a finite double can overflow it.
            valueGradient_[row] = static_cast<float>(weight * error.gradient / minibatchSize);
            if (!std::isfinite(error.error) || !std::isfinite(valueGradient_[row]))
            {
                throw std::runtime_error("PPOKit graph learner: non-finite value error");
            }
            statistics.valueLoss += error.loss;
            clippedValues_ += error.clipped ? 1 : 0;
        }
    }

    /** @brief Steps of the rollout `sequence` holds: the index of its first row and their number. */
    struct SequenceRows final
    {
        std::size_t first = 0;
        std::size_t steps = 0;
    };

    /**
     * @brief Rows of sequence `sequence` of a rollout: the sequences of each stream cut its
     *        steps every SetSequenceLength() steps (the last one may be shorter); sequence
     *        numbers go stream after stream, then to the next stretch of time.
     */
    template<typename Buffer>
    SequenceRows RowsOf(Buffer const& buffer, std::size_t sequence) const noexcept
    {
        std::size_t const streams = buffer.Streams();
        std::size_t const steps = buffer.Size() / streams;
        std::size_t const firstStep = (sequence / streams) * sequenceLength_;
        return {firstStep * streams + sequence % streams, std::min(sequenceLength_, steps - firstStep)};
    }

    /**
     * @brief The epochs of networks with memory: shuffled sequences instead of shuffled rows,
     *        minibatches of whole sequences (about `minibatch` rows).
     * @throws std::logic_error when the steps of the rollout were not all reported (RecordStep).
     */
    template<typename Buffer>
    runtime::PpoSampleCounts TrainSequenceEpochs(Buffer const& buffer, core::UpdateStatistics& statistics)
    {
        if (recordedSteps_ != buffer.Size() || buffer.Size() > rolloutRows_)
        {
            throw std::logic_error("PPOKit graph learner: networks with memory need RecordStep after every step of "
                                   "the rollout (" + std::to_string(recordedSteps_) + " recorded for "
                + std::to_string(buffer.Size()) + " rows)");
        }
        std::size_t const streams = buffer.Streams();
        std::size_t const steps = buffer.Size() / streams;
        updateEngine_.ResetOrder(streams * ((steps + sequenceLength_ - 1) / sequenceLength_));
        std::size_t const sequencesPerMinibatch = std::max<std::size_t>(1, settings_.minibatch / sequenceLength_);
        sequenceRowsTrained_ = 0;
        runtime::PpoSampleCounts counts = updateEngine_.RunEpochs(settings_.epochs, sequencesPerMinibatch,
            [this](auto& order) { std::shuffle(order.begin(), order.end(), rng_); },
            [this](std::size_t epoch) {
                probing_ = epoch + 1 == settings_.epochs && (actorProbes_ != nullptr || criticProbes_ != nullptr);
            },
            [this, &buffer, &statistics](std::size_t start, std::size_t end) {
                return TrainSequenceMinibatch(buffer, start, end, statistics);
            },
            [](std::size_t) {});
        // The engine counted sequences: the value loss is a mean over rows.
        counts.critic = sequenceRowsTrained_;
        // The state pointers of the last pass must not outlive it.
        actor_.BindStates(nullptr);
        critic_.BindStates(nullptr);
        return counts;
    }

    /**
     * @brief One optimizer step of each network on the sequences at positions `start .. end`
     *        of the shuffled order; returns the number of actor samples.
     */
    template<typename Buffer>
    std::size_t TrainSequenceMinibatch(Buffer const& buffer, std::size_t start, std::size_t end,
        core::UpdateStatistics& statistics)
    {
        actor_.ZeroGradients();
        critic_.ZeroGradients();
        std::size_t rows = 0;
        std::size_t actorSamples = 0;
        for (std::size_t position = start; position < end; ++position)
        {
            SequenceRows const sequence = RowsOf(buffer, updateEngine_.IndexAt(position));
            rows += sequence.steps;
            for (std::size_t step = 0; step < sequence.steps; ++step)
            {
                actorSamples += buffer[sequence.first + step * buffer.Streams()].learnable ? 1 : 0;
            }
        }
        minibatchSampledKl_ = 0.0;
        // Pass after pass, each of whole sequences in the order of the minibatch: every
        // gradient accumulates as sequence by sequence.
        for (std::size_t position = start; position < end;)
        {
            std::size_t const passRows = SelectSequences(buffer, position, end);
            AccumulateActorSequences(buffer, passRows, static_cast<double>(actorSamples), statistics);
            AccumulateCriticSequences(buffer, passRows, static_cast<double>(rows), statistics);
        }
        sequenceRowsTrained_ += rows;
        return StepMinibatch(actorSamples, statistics);
    }

    /**
     * @brief Gathers as one pass the sequences from `position` on that fit in a batch, one
     *        after the other, each in time order, with the states their rows start from.
     * @param position Position of the first sequence in the shuffled order; moved past the
     *        sequences gathered.
     * @return The number of rows of the pass, their observations checked.
     */
    template<typename Buffer>
    std::size_t SelectSequences(Buffer const& buffer, std::size_t& position, std::size_t end)
    {
        std::size_t const streams = buffer.Streams();
        std::size_t rows = 0;
        for (; position < end; ++position)
        {
            SequenceRows const sequence = RowsOf(buffer, updateEngine_.IndexAt(position));
            if (rows + sequence.steps > batchRows_)
            {
                break;
            }
            for (std::size_t step = 0; step < sequence.steps; ++step)
            {
                std::size_t const index = sequence.first + step * streams;
                auto const& transition = buffer[index];
                RequireFinite(transition.observation.data());
                batchIndices_[rows] = index;
                batchObservations_[rows] = transition.observation.data();
                networkObservations_[rows] = NetworkRow(rows, transition.observation.data());
                // A row continues the row before it, except the first of a sequence and the
                // first of an episode, which start from the states recorded at collection.
                bool const starts = step == 0 || runtime::EndsEpisode(buffer[index - streams].end);
                actorStateRows_[rows] = starts ? rolloutActorStates_.data() + index * actorStateSize_ : nullptr;
                criticStateRows_[rows] = starts ? rolloutCriticStates_.data() + index * criticStateSize_ : nullptr;
                ++rows;
            }
        }
        return rows;
    }

    /**
     * @brief Actor pass of the sequences gathered by SelectSequences: every row goes through
     *        the actor (the memory of a row needs the rows before it); the learnable rows
     *        send their clipped surrogate back, the others no gradient.
     */
    template<typename Buffer>
    void AccumulateActorSequences(Buffer const& buffer, std::size_t rows, double actorSamples,
        core::UpdateStatistics& statistics)
    {
        actor_.BindStates(actorStateRows_.data());
        actor_.Forward(actorInputs_.BindRows(networkObservations_.data(), rows), rows);
        RequireFiniteActorOutputs();
        if (probing_ && actorProbes_ != nullptr)
        {
            actorProbes_->ObserveForward();
        }
        for (std::size_t row = 0; row < rows; ++row)
        {
            auto const& transition = buffer[batchIndices_[row]];
            if (transition.learnable)
            {
                AccumulateActorRow(transition, row, actorSamples, statistics);
            }
            else
            {
                ClearHeadGradients(row);
            }
        }
        actor_.Backward(outputGradients_.data(), outputGradients_.size());
    }

    /** @brief No gradient for row `row` of the heads: a row that does not train the actor. */
    void ClearHeadGradients(std::size_t row) noexcept
    {
        std::size_t const gaussian = distribution_.GaussianSize();
        std::size_t const bernoulli = distribution_.BernoulliSize();
        std::size_t const categorical = distribution_.CategoricalLogits();
        std::fill_n(gaussianGradient_.data() + row * gaussian, gaussian, 0.F);
        std::fill_n(bernoulliGradient_.data() + row * bernoulli, bernoulli, 0.F);
        std::fill_n(categoricalGradient_.data() + row * categorical, categorical, 0.F);
    }

    /** @brief Critic pass of the sequences gathered by SelectSequences: every row trains the critic. */
    template<typename Buffer>
    void AccumulateCriticSequences(Buffer const& buffer, std::size_t rows, double minibatchSize,
        core::UpdateStatistics& statistics)
    {
        critic_.BindStates(criticStateRows_.data());
        float const* const values = critic_.Forward(criticInputs_.BindRows(networkObservations_.data(), rows), rows).values;
        if (probing_ && criticProbes_ != nullptr)
        {
            criticProbes_->ObserveForward();
        }
        AccumulateValueErrors(buffer, values, rows, minibatchSize, statistics);
        critic_.Backward(valueGradient_.data());
    }

    /**
     * @brief The learner's own values an update changes besides the networks and their Adam
     *        states, in the order of UpdatedState: generator, value and observation
     *        statistics, entropy coefficient in force, values kept per environment.
     */
    UpdatedState::References UpdatedValues() noexcept
    {
        return {rng_, valueNormalizer_, observationNormalizer_, entropyCoefficient_, valueKnown_};
    }

    /**
     * @brief Takes what an update may change, before its first change: weights and Adam
     *        states (Adam::UpdateBackup), then UpdatedValues.
     * @throws std::bad_alloc at the first update (the copies take their size): the learner is
     *         then unchanged, and RollbackUpdate puts nothing back.
     */
    void BeginUpdate()
    {
        policyBackup_.Capture(Joint() ? *jointOptimizer_ : *actorOptimizer_);
        if (criticOptimizer_)
        {
            criticBackup_.Capture(*criticOptimizer_);
        }
        // Last: a snapshot that is restorable is complete, Adam states included.
        beforeUpdate_.Capture(UpdatedValues());
    }

    /**
     * @brief Undoes the update in progress, wherever it failed: what BeginUpdate took is put
     *        back, the probes are left empty, and the failure is remembered (UpdateFailed).
     */
    void RollbackUpdate() noexcept
    {
        probing_ = false;
        ResetProbes();
        updateFailed_ = true;
        if (!beforeUpdate_.Restore(UpdatedValues()))
        {
            return;
        }
        policyBackup_.Restore();
        criticBackup_.Restore();
        CopySharedValues();
        if (recurrent_)
        {
            // The state pointers of an interrupted pass must not outlive it.
            actor_.BindStates(nullptr);
            critic_.BindStates(nullptr);
        }
    }

    void ResetStepMeasures() noexcept
    {
        actorSteps_ = core::RunningMean{};
        criticSteps_ = core::RunningMean{};
        clippedValues_ = 0;
    }

    /**
     * @brief Value normalization: the targets of the rollout join the statistics before the
     *        first epoch, so that the critic learns, and the next collection reads, one scale.
     */
    template<typename Buffer>
    void PublishValueTargets(Buffer const& buffer)
    {
        if (!valueNormalizer_.Enabled())
        {
            return;
        }
        collectionScale_ = valueNormalizer_;
        for (std::size_t row = 0; row < buffer.Size(); ++row)
        {
            valueNormalizer_.Observe(buffer[row].valueTarget);
        }
        valueNormalizer_.Publish();
        if (!valueNormalizer_.Moments().Valid())
        {
            // A critic cannot learn in such a scale, and no checkpoint could be read back with it.
            throw std::runtime_error("PPOKit graph learner: non-finite statistics of the value targets "
                                     "(the rewards are too large)");
        }
    }

    /** @brief What the networks read for `observation`: itself, or its normalization (valid until the next call). */
    float const* NetworkInput(float const* observation) noexcept
    {
        if (!observationNormalizer_.Enabled())
        {
            return observation;
        }
        observationNormalizer_.Normalize(observation, normalizedObservation_.data());
        return normalizedObservation_.data();
    }

    /** @brief NetworkInput for row `row` of a batch pass (valid until that row is selected again). */
    float const* NetworkRow(std::size_t row, float const* observation) noexcept
    {
        if (!observationNormalizer_.Enabled())
        {
            return observation;
        }
        float* const normalized = normalizedBatch_.data() + row * observationSize_;
        observationNormalizer_.Normalize(observation, normalized);
        return normalized;
    }

    /**
     * @brief After an update: adds the observations of the rollout to the running statistics
     *        and publishes them; the next collection reads them.
     * @return The approximate KL, over the learnable rows, between the updated policy reading
     *         the statistics of the collection and the same policy reading the new ones (the
     *         estimator of approx_kl, on the actions taken). A network with memory starts each
     *         row from the state recorded at its collection.
     * @details On failure, Update's rollback puts back the statistics of the collection.
     */
    template<typename Buffer>
    double PublishObservationStatistics(Buffer const& buffer)
    {
        collectionNormalizer_ = observationNormalizer_;
        for (std::size_t index = 0; index < buffer.Size(); ++index)
        {
            observationNormalizer_.Observe(buffer[index].observation.data());
        }
        observationNormalizer_.Publish();
        double shift = 0.0;
        std::size_t samples = 0;
        for (std::size_t first = 0; first < buffer.Size();)
        {
            std::size_t rows = 0;
            for (; first < buffer.Size() && rows < batchRows_; ++first)
            {
                if (!buffer[first].learnable)
                {
                    continue;
                }
                batchIndices_[rows] = first;
                batchObservations_[rows] = buffer[first].observation.data();
                if (recurrent_)
                {
                    actorStateRows_[rows] = rolloutActorStates_.data() + first * actorStateSize_;
                }
                ++rows;
            }
            if (rows == 0)
            {
                continue;
            }
            ActorLogProbabilities(buffer, rows, collectionNormalizer_, 0);
            ActorLogProbabilities(buffer, rows, observationNormalizer_, rows);
            for (std::size_t row = 0; row < rows; ++row)
            {
                double const change = rowLogProbabilities_[rows + row] - rowLogProbabilities_[row];
                shift += std::expm1(change) - change;
            }
            samples += rows;
        }
        if (recurrent_)
        {
            actor_.BindStates(nullptr);
        }
        ForgetKeptValues();
        double const kl = samples == 0 ? 0.0 : shift / static_cast<double>(samples);
        if (!std::isfinite(kl))
        {
            throw std::runtime_error("PPOKit graph learner: non-finite policy shift of the observation statistics");
        }
        return kl;
    }

    /**
     * @brief Log-probability of the action of each selected row with the observations
     *        normalized by `normalizer`, into rowLogProbabilities_ from `at`.
     */
    template<typename Buffer>
    void ActorLogProbabilities(Buffer const& buffer, std::size_t rows, core::ObservationNormalizer const& normalizer,
        std::size_t at)
    {
        for (std::size_t row = 0; row < rows; ++row)
        {
            float* const normalized = normalizedBatch_.data() + row * observationSize_;
            normalizer.Normalize(batchObservations_[row], normalized);
            networkObservations_[row] = normalized;
        }
        if (recurrent_)
        {
            actor_.BindStates(actorStateRows_.data());
        }
        actor_.Forward(actorInputs_.BindRows(networkObservations_.data(), rows), rows);
        RequireFiniteActorOutputs();
        for (std::size_t row = 0; row < rows; ++row)
        {
            BindDistribution(row, batchObservations_[row]);
            rowLogProbabilities_[at + row] = distribution_.LogProbability(buffer[batchIndices_[row]].action.data());
        }
    }

    /** @brief The settings in force during the update and what the stabilizations measured. */
    void ReportStabilization(core::UpdateStatistics& statistics, runtime::PpoSampleCounts counts) const noexcept
    {
        statistics.actorGradientNorm = actorSteps_.Mean();
        statistics.criticGradientNorm = criticSteps_.Mean();
        statistics.actorLearningRate = actorLearningRate_;
        statistics.criticLearningRate = Joint() ? actorLearningRate_ : settings_.criticLearningRate;
        statistics.entropyCoefficient = entropyCoefficient_;
        statistics.valueClipFraction =
            counts.critic == 0 ? 0.0 : static_cast<double>(clippedValues_) / static_cast<double>(counts.critic);
        statistics.valueMean = valueNormalizer_.Mean();
        statistics.valueDeviation = valueNormalizer_.Deviation();
    }

    /**
     * @brief The KL-adaptive schedule: the rate of the next update from this update's mean KL
     *        (an update without actor sample, or that did not move the actor, keeps the rate).
     */
    void AdaptActorLearningRate(core::UpdateStatistics const& statistics, runtime::PpoSampleCounts counts)
    {
        if (settings_.learningRateSchedule != core::LearningRateSchedule::KlAdaptive || counts.actor == 0
            || updates_ <= heldUpdates_)
        {
            return;
        }
        SetActorLearningRate(core::AdaptLearningRate(actorLearningRate_,
            statistics.approximateKl + statistics.normalizationKl, settings_.targetKl,
            settings_.minimumActorLearningRate, settings_.maximumActorLearningRate));
    }

    void SetActorLearningRate(double rate) noexcept
    {
        actorLearningRate_ = rate;
        actorOptimizer_->SetLearningRate(rate);
    }

    /** @brief The sections after the generator: written only for what is in use. */
    void WriteStabilization(std::ostream& out) const
    {
        if (valueNormalizer_.Enabled())
        {
            checkpoint::WriteStatistics(out, "value_statistics", {valueNormalizer_.Moments()});
        }
        if (settings_.learningRateSchedule == core::LearningRateSchedule::KlAdaptive)
        {
            checkpoint::WriteNumber(out, "actor_learning_rate", actorLearningRate_);
        }
        if (environmentRandom_.Enabled())
        {
            checkpoint::WriteEnvironmentRandom(
                out, updateFailed_ ? environmentRandom_.AtLastUpdate() : environmentRandom_.Current());
        }
    }

    /** @brief What the optional sections of a training checkpoint hold, staged before anything is applied. */
    struct Stabilization final
    {
        std::optional<core::RunningMoments> valueStatistics;
        std::optional<double> actorLearningRate;
        std::vector<std::mt19937> environmentRandom;
    };

    /**
     * @brief Reads the optional sections that end a training checkpoint, then its end.
     * @details A checkpoint saved without value normalization is resumed with fresh statistics
     * (identity), and one saved without the adaptive schedule from actor_learning_rate. A
     * checkpoint whose critic learned normalized values is refused when the normalization is
     * off: its outputs would be read in the wrong scale. A saved rate is ignored when the
     * schedule is constant. Environments without a saved generator take a new one
     * (EnvironmentGenerators::Restore); saved generators nobody would draw from are refused.
     */
    Stabilization ReadStabilization(std::istream& in, std::string const& source) const
    {
        Stabilization read;
        while (std::optional<std::string> const label = checkpoint::ReadOptionalLabel(in))
        {
            if (*label == "value_statistics" && !read.valueStatistics)
            {
                read.valueStatistics = checkpoint::ReadStatisticsAfterLabel(in, "value_statistics", 1, source).front();
            }
            else if (*label == "actor_learning_rate" && !read.actorLearningRate)
            {
                read.actorLearningRate = checkpoint::ReadNumber(in, "actor_learning_rate", source);
            }
            else if (*label == "environment_rng" && read.environmentRandom.empty())
            {
                read.environmentRandom = checkpoint::ReadEnvironmentRandomAfterLabel(in, source);
            }
            else
            {
                throw std::runtime_error(source + ": damaged checkpoint: unexpected section '" + *label + "'");
            }
        }
        artifacts::RequirePayloadEnd(in, source);
        if (!read.environmentRandom.empty() && !environmentRandom_.Enabled())
        {
            checkpoint::RefuseEnvironmentRandom(source);
        }
        if (read.valueStatistics && !valueNormalizer_.Enabled())
        {
            throw std::runtime_error(source + ": its critic learned normalized values (value_normalization "
                                              "\"running\"); training.json no longer normalizes them");
        }
        return read;
    }

    /** @brief Statistics read with a model (nothing without running normalization). */
    void RestoreObservationStatistics(std::vector<core::RunningMoments> const& statistics, std::string const& source)
    {
        if (!observationNormalizer_.Running())
        {
            return;
        }
        try
        {
            observationNormalizer_.Restore(statistics);
        }
        catch (std::invalid_argument const& failure)
        {
            throw std::runtime_error(source + ": damaged checkpoint: " + failure.what());
        }
        ForgetKeptValues();
    }

    /** @brief Applies the sections ReadStabilization staged, once the seed and the updates are those of the checkpoint. */
    void ApplyStabilization(Stabilization const& read)
    {
        if (environmentRandom_.Enabled())
        {
            environmentRandom_.Restore(read.environmentRandom, settings_.seed, updates_, Environments());
        }
        valueNormalizer_.Restore(read.valueStatistics.value_or(core::RunningMoments{}));
        if (settings_.learningRateSchedule == core::LearningRateSchedule::KlAdaptive)
        {
            double const rate = read.actorLearningRate.value_or(settings_.actorLearningRate);
            SetActorLearningRate(std::clamp(rate, settings_.minimumActorLearningRate, settings_.maximumActorLearningRate));
        }
    }

    /**
     * @brief The generator a training checkpoint holds: rng_, or after a failed update
     *        (UpdateFailed) the copy kept at the last completed update (randomAtLastUpdate_).
     */
    std::mt19937 const& SavedGenerator() const noexcept { return updateFailed_ ? randomAtLastUpdate_ : rng_; }

    /** @brief Writes a checkpoint of `kind` atomically; a training one holds SavedGenerator(). */
    void Write(std::filesystem::path const& path, artifacts::ArtifactIdentity const& identity,
        artifacts::ArtifactKind kind)
    {
        artifacts::ArtifactHeader header;
        header.kind = kind;
        header.identity = identity;
        header.updates = updates_;
        header.seed = settings_.seed;
        header.created = artifacts::UtcNow();
        bool const training = kind == artifacts::ArtifactKind::Training;
        artifacts::WriteFileAtomically(
            path,
            [&](std::ostream& out) {
                out << artifacts::HeaderLine(header);
                checkpoint::WriteTensors(out, "actor", actor_.Parameters());
                if (observationNormalizer_.Running())
                {
                    // The policy reads its observations through them: they belong to the policy too.
                    checkpoint::WriteStatistics(out, "observation_statistics", observationNormalizer_.Moments());
                }
                if (!training)
                {
                    return;
                }
                checkpoint::WriteTensors(out, "critic", critic_.Parameters());
                if (Joint())
                {
                    checkpoint::WriteAdam(out, "adam", jointOptimizer_->Save());
                    checkpoint::WriteRandomState(out, SavedGenerator());
                    WriteStabilization(out);
                    return;
                }
                checkpoint::WriteAdam(out, "actor_adam", actorOptimizer_->Save());
                checkpoint::WriteAdam(out, "critic_adam", criticOptimizer_->Save());
                checkpoint::WriteRandomState(out, SavedGenerator());
                WriteStabilization(out);
            },
            artifacts::AtomicWriteOptions{}, "PPOKit graph learner checkpoint");
    }

    /** @brief Loads a checkpoint (all or nothing) and returns its header, read from the same stream. */
    artifacts::ArtifactHeader Read(
        std::filesystem::path const& path, artifacts::ArtifactIdentity const& expected, bool training)
    {
        std::string const source = path.filename().string();
        std::ifstream in(path, std::ios::binary);
        if (!in)
        {
            throw std::runtime_error(source + ": cannot open the checkpoint");
        }
        in.imbue(std::locale::classic());
        artifacts::ArtifactHeader const header = artifacts::ReadCompatibleHeader(in, expected, source, training);
        // Everything is read before anything is applied: a damaged file leaves the learner as it was.
        std::vector<Parameter*> const actorParameters = actor_.Parameters();
        checkpoint::Tensors const actor =
            checkpoint::ReadTensors(in, "actor", checkpoint::SizesOf(actorParameters), source);
        // Present exactly when the task normalizes with running statistics: the task's
        // "normalize" is part of the identity the header was checked against.
        std::vector<core::RunningMoments> const observationStatistics = observationNormalizer_.Running()
            ? checkpoint::ReadStatistics(in, "observation_statistics", observationNormalizer_.Moments().size(), source)
            : std::vector<core::RunningMoments>{};
        if (!training)
        {
            if (header.kind == artifacts::ArtifactKind::Policy)
            {
                artifacts::RequirePayloadEnd(in, source);
            }
            RestoreObservationStatistics(observationStatistics, source);
            checkpoint::Apply(actor, actorParameters);
            CopySharedValues();
            return header;
        }
        std::vector<Parameter*> const criticParameters = critic_.Parameters();
        checkpoint::Tensors const critic =
            checkpoint::ReadTensors(in, "critic", checkpoint::SizesOf(criticParameters), source);
        if (Joint())
        {
            Adam::State state = checkpoint::ReadAdam(in, "adam", JointParameters(), source);
            std::mt19937 const rng = checkpoint::ReadRandomState(in, source);
            Stabilization const stabilization = ReadStabilization(in, source);
            jointOptimizer_->ValidateState(state);
            RestoreObservationStatistics(observationStatistics, source);
            checkpoint::Apply(actor, actorParameters);
            checkpoint::Apply(critic, criticParameters);
            CopySharedValues();
            jointOptimizer_->Restore(std::move(state));
            RestoreGenerator(rng);
            settings_.seed = header.seed;
            updates_ = header.updates;
            ApplyStabilization(stabilization);
            return header;
        }
        Adam::State actorState = checkpoint::ReadAdam(in, "actor_adam", actorParameters, source);
        Adam::State criticState = checkpoint::ReadAdam(in, "critic_adam", criticParameters, source);
        std::mt19937 const rng = checkpoint::ReadRandomState(in, source);
        Stabilization const stabilization = ReadStabilization(in, source);
        actorOptimizer_->ValidateState(actorState);
        criticOptimizer_->ValidateState(criticState);
        RestoreObservationStatistics(observationStatistics, source);
        checkpoint::Apply(actor, actorParameters);
        checkpoint::Apply(critic, criticParameters);
        actorOptimizer_->Restore(std::move(actorState));
        criticOptimizer_->Restore(std::move(criticState));
        RestoreGenerator(rng);
        settings_.seed = header.seed;
        updates_ = header.updates;
        ApplyStabilization(stabilization);
        return header;
    }

    /**
     * @brief The generator of a training checkpoint, read at an update boundary
     *        (randomAtLastUpdate_ too); a failed update before it is forgotten.
     */
    void RestoreGenerator(std::mt19937 const& engine) noexcept
    {
        rng_ = engine;
        randomAtLastUpdate_ = engine;
        updateFailed_ = false;
    }

    /** @brief Parameters of one block, in the order the graph lists them. */
    static std::vector<Parameter*> BlockParameters(Graph& network, std::string const& name)
    {
        std::vector<Parameter*> parameters;
        network.At(network.Find(name)).CollectParameters(parameters);
        return parameters;
    }

    /**
     * @brief Pairs each parameter of a sharing critic block with its actor block's.
     * @throws std::invalid_argument when the two blocks do not have the same tensors, or the
     *         settings ask for two learning rates.
     */
    void TieSharedBlocks(std::vector<SharedBlock> const& shared)
    {
        for (SharedBlock const& block : shared)
        {
            std::vector<Parameter*> const critic = BlockParameters(critic_, block.critic);
            std::vector<Parameter*> const actor = BlockParameters(actor_, block.actor);
            bool same = critic.size() == actor.size() && !critic.empty();
            for (std::size_t index = 0; same && index < critic.size(); ++index)
            {
                same = critic[index]->value.size() == actor[index]->value.size();
            }
            if (!same)
            {
                throw std::invalid_argument("PPOKit graph learner: critic block '" + block.critic
                    + "' cannot share the parameters of actor block '" + block.actor + "' (other tensors)");
            }
            for (std::size_t index = 0; index < critic.size(); ++index)
            {
                ties_.emplace_back(actor[index], critic[index]);
            }
        }
        if (!ties_.empty() && settings_.criticLearningRate != settings_.actorLearningRate)
        {
            throw std::invalid_argument("PPOKit graph learner: a critic that shares actor blocks is optimized with "
                                        "the actor (one Adam): set critic_learning_rate to actor_learning_rate");
        }
    }

    /** @brief Actor parameters, then the critic's own (its shared copies are the actor's). */
    std::vector<Parameter*> JointParameters()
    {
        std::vector<Parameter*> parameters = actor_.Parameters();
        for (Parameter* parameter : critic_.Parameters())
        {
            bool const shared = std::any_of(ties_.begin(), ties_.end(),
                [parameter](std::pair<Parameter*, Parameter*> const& tie) { return tie.second == parameter; });
            if (!shared)
            {
                parameters.push_back(parameter);
            }
        }
        return parameters;
    }

    /** @brief The critic's copies of the shared blocks take the actor's values. */
    void CopySharedValues()
    {
        for (auto const& [actorParameter, criticParameter] : ties_)
        {
            criticParameter->value = actorParameter->value;
        }
    }

    void ResetProbes() noexcept
    {
        if (actorProbes_ != nullptr)
        {
            actorProbes_->Reset();
        }
        if (criticProbes_ != nullptr)
        {
            criticProbes_->Reset();
        }
    }

    /** @brief Gradient sizes of this minibatch, before the optimizer steps consume them. */
    void ObserveProbeGradients() noexcept
    {
        if (actorProbes_ != nullptr)
        {
            actorProbes_->ObserveGradients();
        }
        if (criticProbes_ != nullptr)
        {
            criticProbes_->ObserveGradients();
        }
    }

    /** @brief Keeps a learned log-std in its training bounds (a computed one is clamped by its head). */
    void ClampLogStd() noexcept
    {
        if (gaussianHead_ == nullptr || gaussianHead_->StateDependentLogStd())
        {
            return;
        }
        for (float& logStd : gaussianHead_->LogStd().value)
        {
            logStd = std::clamp(logStd, static_cast<float>(settings_.minimumLogStd),
                static_cast<float>(settings_.maximumLogStd));
        }
    }

    std::size_t observationSize_;
    std::size_t actionSize_;
    core::PpoSettings settings_;
    Graph actor_;
    Graph critic_;
    /** @brief Joint distribution of the action, bound by RunActor to the last actor forward pass. */
    heads::ActionDistribution<double> distribution_;
    InputBinder actorInputs_;
    bool criticReadsAction_ = false;
    InputBinder criticInputs_;
    HeadNode* gaussianHead_ = nullptr;
    /** @brief Index of the Bernoulli and categorical heads among the actor outputs. */
    std::size_t bernoulliOutput_ = 0;
    std::size_t categoricalOutput_ = 0;
    std::unique_ptr<Adam> actorOptimizer_;
    /** @brief HoldActor. */
    std::uint64_t heldUpdates_ = 0;
    std::unique_ptr<Adam> criticOptimizer_;
    /** @brief With shared blocks: (actor parameter, critic copy) pairs and the one optimizer. */
    std::vector<std::pair<Parameter*, Parameter*>> ties_;
    std::unique_ptr<Adam> jointOptimizer_;
    /** @brief Weights and Adam states before the update in progress (BeginUpdate). */
    Adam::UpdateBackup policyBackup_;
    Adam::UpdateBackup criticBackup_;
    /** @brief UpdatedValues before the update in progress (BeginUpdate), restorable until it completes. */
    UpdatedState beforeUpdate_;
    /** @brief Rows an update sends through the graphs at once (ReserveBatch). */
    std::size_t batchRows_ = 1;
    /** @brief Threads offered to the passes of an update (SetParallel); null for none. */
    Parallel* parallel_ = nullptr;
    /** @brief Rollout index and observation of each row of the batch being trained. */
    std::vector<std::size_t> batchIndices_;
    std::vector<float const*> batchObservations_;
    /** @brief What the networks read for each row of the batch: batchObservations_ or their normalization. */
    std::vector<float const*> networkObservations_;
    /** @brief Normalized observations: of one decision, and of each row of a batch (empty without normalization). */
    std::vector<float> normalizedObservation_;
    std::vector<float> normalizedBatch_;
    /** @brief Per row of a pass, twice: log-probabilities measured by PublishObservationStatistics. */
    std::vector<double> rowLogProbabilities_;
    /** @brief Gradient of each head output and of the value, one row per row of the batch. */
    std::vector<float> gaussianGradient_;
    std::vector<float> bernoulliGradient_;
    std::vector<float> categoricalGradient_;
    std::vector<float const*> outputGradients_;
    std::vector<float> valueGradient_;
    runtime::PpoUpdateEngine updateEngine_;
    /** @brief Per environment: the last observation valued by Value and its value, valid while valueKnown_. */
    std::vector<float> valuedObservation_;
    std::vector<double> knownValue_;
    std::vector<std::uint8_t> valueKnown_;
    /** @brief False once Critic() handed out the graph: its parameters may then change unseen. */
    bool keepsValue_ = true;
    std::uint64_t criticEvaluations_ = 0;
    std::mt19937 rng_;
    /**
     * @brief The generator as the last completed update (or the initialization, or the
     *        checkpoint read) left it. Never used to train: SaveTraining writes it after a failed
     *        update, so that what is published then is update N, byte for byte.
     */
    std::mt19937 randomAtLastUpdate_;
    /** @brief The generators of the environments (DrawPerEnvironment): no update moves them. */
    EnvironmentGenerators environmentRandom_;
    /** @brief The last Update failed and was undone (UpdateFailed). */
    bool updateFailed_ = false;
    std::uint64_t updates_ = 0;
    GraphProbes* actorProbes_ = nullptr;
    GraphProbes* criticProbes_ = nullptr;
    /** @brief True during the epoch the probes measure. */
    bool probing_ = false;
    /** @brief Sampled KL of the minibatch being accumulated, for the KL guard. */
    double minibatchSampledKl_ = 0.0;
    /** @brief Values of the states of the actor and of the critic (0: no memory), and whether either has some. */
    std::size_t actorStateSize_ = 0;
    std::size_t criticStateSize_ = 0;
    bool recurrent_ = false;
    /** @brief Steps of a sequence of an update of networks with memory. */
    std::size_t sequenceLength_ = DefaultSequenceLength;
    /** @brief Per environment: the states the next decision starts from, and those the last one started from. */
    std::vector<float> actorState_;
    std::vector<float> criticState_;
    std::vector<float> decisionActorState_;
    std::vector<float> decisionCriticState_;
    /** @brief Per environment: the state the critic moves to for the observation kept by PeekValue. */
    std::vector<float> keptCriticState_;
    /** @brief Per row of the rollout: the states its step started from (RecordStep). */
    std::vector<float> rolloutActorStates_;
    std::vector<float> rolloutCriticStates_;
    std::size_t rolloutRows_ = 0;
    /** @brief Steps reported by RecordStep since the last update. */
    std::size_t recordedSteps_ = 0;
    /** @brief Per row of a pass: the states it starts from, or null when it continues the row before it. */
    std::vector<float const*> actorStateRows_;
    std::vector<float const*> criticStateRows_;
    /** @brief Rows of the sequence minibatches trained by the update in progress. */
    std::size_t sequenceRowsTrained_ = 0;
    /** @brief Statistics of the critic's targets (training.json "value_normalization"). */
    core::ValueNormalizer valueNormalizer_;
    /** @brief The scale the critic had when it gave the values of the rollout: value_clip measures its move from them. */
    core::ValueNormalizer collectionScale_;
    /** @brief Actor learning rate in force (actor_learning_rate, or the KL-adaptive schedule's). */
    double actorLearningRate_;
    /** @brief Entropy coefficient of the update in progress (entropy_schedule). */
    double entropyCoefficient_;
    /** @brief What the networks read instead of the raw observation (task.json "normalize"). */
    core::ObservationNormalizer observationNormalizer_;
    /** @brief The statistics of the last collection, while PublishObservationStatistics measures the shift. */
    core::ObservationNormalizer collectionNormalizer_;
    /** @brief Gradient norms of the optimizer steps of the update in progress. */
    core::RunningMean actorSteps_;
    core::RunningMean criticSteps_;
    /** @brief Critic samples whose value clipping held them, in the update in progress. */
    std::size_t clippedValues_ = 0;
};

/**
 * @brief Source-compatible adapter for fixed-dimension collectors.
 * @details It delegates all learning, checkpoint and policy operations to the runtime-sized engine.
 */
template<std::size_t ObservationSize, std::size_t ActionSize>
class GraphLearner final : private GraphLearnerCore
{
public:
    using Observation = std::array<float, ObservationSize>;
    using Action = std::array<float, ActionSize>;
    using Buffer = runtime::RolloutBuffer<double, ObservationSize, ActionSize>;

    /**
     * @throws std::invalid_argument for networks with memory (a gru block): this adapter
     *         serves collectors that do not report their steps (GraphLearnerCore::RecordStep).
     */
    GraphLearner(Graph actor, Graph critic, PolicyLayout layout, core::PpoSettings const& settings)
        : GraphLearnerCore(std::move(actor), std::move(critic), std::move(layout), settings, ObservationSize, ActionSize)
    {
        if (Recurrent())
        {
            throw std::invalid_argument("PPOKit graph learner: networks with memory (gru) are trained by the "
                                        "runtime-sized learner (ppokit-run), which records the states of each step");
        }
    }

    runtime::PolicyDecision<double, ActionSize> Decide(Observation const& observation)
    {
        runtime::PolicyDecision<double, ActionSize> decision;
        GraphLearnerCore::Decide(observation.data(), decision.action.data(), decision.logProbability, decision.value);
        return decision;
    }

    Action Mean(Observation const& observation)
    {
        Action action{};
        GraphLearnerCore::Mean(observation.data(), action.data());
        return action;
    }

    double Value(Observation const& observation) { return GraphLearnerCore::Value(observation.data()); }
    core::UpdateStatistics Update(Buffer& buffer) { return GraphLearnerCore::Update(buffer); }

    using GraphLearnerCore::Actor;
    using GraphLearnerCore::Critic;
    using GraphLearnerCore::ActorProbes;
    using GraphLearnerCore::CriticProbes;
    using GraphLearnerCore::CriticEvaluations;
    using GraphLearnerCore::Joint;
    using GraphLearnerCore::DrawPerEnvironment;
    using GraphLearnerCore::ReserveBatch;
    using GraphLearnerCore::SetParallel;
    using GraphLearnerCore::LogStd;
    using GraphLearnerCore::Distribution;
    using GraphLearnerCore::SetProbes;
    using GraphLearnerCore::SaveTraining;
    using GraphLearnerCore::UpdateFailed;
    using GraphLearnerCore::SavePolicy;
    using GraphLearnerCore::LoadTraining;
    using GraphLearnerCore::LoadPolicy;
    using GraphLearnerCore::Updates;
    using GraphLearnerCore::ActorLearningRate;
    using GraphLearnerCore::ValueStatistics;
    using GraphLearnerCore::ObservationStatistics;
};

} // namespace ppokit::graph
