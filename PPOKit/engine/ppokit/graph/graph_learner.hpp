// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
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
#include "ppokit/core/kl.hpp"
#include "ppokit/core/ppo_settings.hpp"
#include "ppokit/core/ppo_surrogate.hpp"
#include "ppokit/graph/adam.hpp"
#include "ppokit/graph/dynamic_range_node.hpp"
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
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iosfwd>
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
        std::size_t observationSize, std::size_t actionSize);

    /**
     * @brief Storage for the states of `environments` environments collected together (one
     *        after construction): Value keeps the last value of each of them.
     * @throws std::invalid_argument for zero environments.
     */
    void ReserveEnvironments(std::size_t environments);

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
        std::size_t environment = 0);

    /**
     * @brief Deterministic action: Gaussian means, 1 where a Bernoulli logit is positive, the
     *        most likely category; 0 for the inactive components.
     * @param observation observationSize values.
     * @param action Receives actionSize values.
     * @param environment Environment the observation comes from: an actor with memory
     *        continues from the state of that environment's previous step (StartEpisode).
     */
    void Mean(float const* observation, float* action, std::size_t environment = 0);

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
    double Value(float const* observation, std::size_t environment = 0);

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
        std::size_t count);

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
        std::size_t count);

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
    void SetSequenceLength(std::size_t steps);

    /**
     * @brief Networks with memory: storage for the states of the `rows` steps of a rollout
     *        (the capacity of the buffer given to Update).
     */
    void ReserveRollout(std::size_t rows);

    /**
     * @brief Networks with memory: reports the step that followed the last Decide of
     *        `environment`, once per collected step.
     * @param row Index in the rollout of the transition of that step.
     * @param environment Environment of that step.
     * @param end How the step ended: after the end of an episode the next decision of the
     *        environment starts from cleared states.
     * @throws std::out_of_range for a row beyond ReserveRollout or an unknown environment.
     */
    void RecordStep(std::size_t row, std::size_t environment, runtime::StepEnd end);

    /**
     * @brief The next decision of `environment` starts an episode: the memory of its networks
     *        is cleared (zero states). Nothing to do for networks without memory.
     * @throws std::out_of_range for an unknown environment.
     */
    void StartEpisode(std::size_t environment);

    /** @brief Every environment starts an episode (StartEpisode): after a load, or when the host resets them all. */
    void StartEpisodes();

    /**
     * @brief Log standard deviation of one Gaussian component (head order): the learned one,
     *        or, when it depends on the state, the one of the last actor forward pass.
     * @throws std::logic_error for a policy without Gaussian action, std::out_of_range for a
     *         component it does not have.
     */
    double LogStd(std::size_t component) const;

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

    /** @brief Default pass size, reduced for large convolutions and raised to fit a recurrent sequence. */
    static constexpr std::size_t DefaultBatchRows = 64;

    /**
     * @brief Rows an update sends through the graphs at once (at least one).
     * @details Allocates the storage of the batch; an update then allocates nothing. The
     * result of an update does not depend on it.
     */
    void ReserveBatch(std::size_t rows);

    /**
     * @brief Probes measured during the next updates (null: off, the default).
     * @details The probes must be this learner's ActorProbes() and CriticProbes(); they are
     * reset at the start of each update and fed during its last epoch.
     */
    void SetProbes(GraphProbes* actor, GraphProbes* critic) noexcept;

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
    void SaveTraining(std::filesystem::path const& path, artifacts::ArtifactIdentity const& identity);

    /** @brief Writes the actor alone, for evaluation and inference. */
    void SavePolicy(std::filesystem::path const& path, artifacts::ArtifactIdentity const& identity);

    /**
     * @brief Resumes from a training checkpoint.
     * @param path Training checkpoint written by SaveTraining.
     * @param expected Identity of the networks this learner was built from.
     * @return The header of the checkpoint, read with the bytes loaded (one opening of the file).
     * @throws artifacts::ArtifactMismatch for another task or network; std::runtime_error
     *         for a policy checkpoint or a damaged file. The learner is unchanged on failure.
     */
    artifacts::ArtifactHeader LoadTraining(
        std::filesystem::path const& path, artifacts::ArtifactIdentity const& expected);

    /**
     * @brief Loads the actor of a policy or training checkpoint; the critic and optimizers are
     *        unchanged, except the shared blocks, which are the actor's.
     * @return The header of the checkpoint, read with the bytes loaded (one opening of the file).
     */
    artifacts::ArtifactHeader LoadPolicy(
        std::filesystem::path const& path, artifacts::ArtifactIdentity const& expected);

    /**
     * @brief The actor learns nothing before update `updates` is made: the critic learns alone until then.
     * @throws std::invalid_argument when both networks share blocks: they learn together.
     */
    void HoldActor(std::uint64_t updates);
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
    Graph& Critic() noexcept;
    /** @brief Permanently release training storage for a learner opened only to play a policy. */
    void PrepareForInference() noexcept
    {
        actor_.PrepareForInference();
        critic_.PrepareForInference();
    }

private:
    /** @brief Shares the environments of a rollout between learners: it reads and fills what follows. */
    friend class collection::AgentExchange;

    /** @brief The snapshot of UpdatedValues an update is undone with. */
    using UpdatedState = runtime::UpdateSnapshot<std::mt19937, core::ValueNormalizer, core::ObservationNormalizer,
        double, std::vector<std::uint8_t>>;

    static std::size_t RequirePositive(std::size_t dimension);

    /** @brief Checks that heads, inputs and sizes describe the same policy, and locates each head output. */
    void CheckLayout();

    /** @brief Head node of actor output `output`, checked against its kind and number of outputs. */
    HeadNode* RequireHead(std::size_t output, HeadKind kind, std::size_t outputs, char const* name);

    static void RequireInputs(Graph const& network, InputBinder const& inputs, char const* name);

    /** @brief Weights from the seed, then the initial log-std; the order is part of reproducibility. */
    void Initialize();

    /** @brief The gradient of each actor output is the batch gradient of its head. */
    void PointOutputGradients();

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
    [[noreturn]] void RefuseEnvironment(std::size_t environment) const;

    /** @brief Value for a reserved environment: the one kept for this observation, or the critic's. */
    double KeptValue(float const* observation, std::size_t environment);

    /**
     * @brief KeptValue for `count` observations at once: the values kept are read, the others
     *        come from passes of the critic over up to a batch of them, and are kept in turn.
     * @param environments The environment of each observation; null for `0 .. count - 1`.
     */
    void ValueRows(std::uint32_t const* environments, float const* const* observations, double* values,
        std::size_t count);

    /** @brief Names the environment whose observation a block refuses: a batch is a part of them only. */
    [[noreturn]] static void RefuseEnvironment(RefusedRow const& refused, std::size_t environment);

    /** @brief The critic may have changed: no value kept by Value holds any more. */
    void ForgetKeptValues() noexcept { std::fill(valueKnown_.begin(), valueKnown_.end(), std::uint8_t{0}); }

    /** @brief Forward pass of the critic on one observation, checked and counted. */
    double EvaluateCritic(float const* observation);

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
    void RunActor(float const* observation);

    /**
     * @brief Decide of networks with memory: each network starts from the state of
     *        `environment`, which then becomes the state after this step. The states the
     *        decision started from are kept for RecordStep.
     */
    void DecideWithMemory(float const* observation, float* action, double& logProbability, double& value,
        std::size_t environment);

    /** @brief RunActor from the actor state of `environment`, which takes the state after the step. */
    void RunActorWithMemory(float const* observation, std::size_t environment);

    /**
     * @brief Value of a critic with memory for an observation of `environment`, without
     *        moving its state: the value a step is bootstrapped on.
     * @details The value and the state the critic would move to are kept, as Value keeps
     * the value of a critic without memory: the decision that follows on the same
     * observation takes both (AdvanceCritic) instead of evaluating the critic again.
     */
    double PeekValue(float const* observation, std::size_t environment);

    /**
     * @brief Value of a critic with memory for the observation a decision is made on: the
     *        critic state of `environment` moves to the state after this step.
     */
    double AdvanceCritic(float const* observation, std::size_t environment);

    /** @brief Checks the head outputs of every row of the last actor forward pass. */
    void RequireFiniteActorOutputs() const;

    /**
     * @brief Binds the head outputs of row `row` of the last actor forward pass, and the
     *        observation that row was computed from, to the action distribution.
     */
    void BindDistribution(std::size_t row, float const* observation);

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
    std::size_t StepMinibatch(std::size_t actorSamples, core::UpdateStatistics& statistics);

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
    void StepJoint();

    /**
     * @brief Applies max_gradient_norm to the tensors of one optimizer (one loss), if set.
     * @return The global norm of their gradients before clipping, for the update's statistics.
     */
    double ClipGradients(Adam& optimizer) const;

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
    void SendHeadGradients(std::size_t row);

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
    void ClearHeadGradients(std::size_t row) noexcept;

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
    UpdatedState::References UpdatedValues() noexcept;

    /**
     * @brief Takes what an update may change, before its first change: weights and Adam
     *        states (Adam::UpdateBackup), then UpdatedValues.
     * @throws std::bad_alloc at the first update (the copies take their size): the learner is
     *         then unchanged, and RollbackUpdate puts nothing back.
     */
    void BeginUpdate();

    /**
     * @brief Undoes the update in progress, wherever it failed: what BeginUpdate took is put
     *        back, the probes are left empty, and the failure is remembered (UpdateFailed).
     */
    void RollbackUpdate() noexcept;

    void ResetStepMeasures() noexcept;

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
    void ReportStabilization(core::UpdateStatistics& statistics, runtime::PpoSampleCounts counts) const noexcept;

    /**
     * @brief The KL-adaptive schedule: the rate of the next update from this update's mean KL
     *        (an update without actor sample, or that did not move the actor, keeps the rate).
     */
    void AdaptActorLearningRate(core::UpdateStatistics const& statistics, runtime::PpoSampleCounts counts);

    void SetActorLearningRate(double rate) noexcept;

    /** @brief The sections after the generator: written only for what is in use. */
    void WriteStabilization(std::ostream& out) const;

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
    Stabilization ReadStabilization(std::istream& in, std::string const& source) const;

    /** @brief Statistics read with a model (nothing without running normalization). */
    void RestoreObservationStatistics(std::vector<core::RunningMoments> const& statistics, std::string const& source);

    /** @brief Applies the sections ReadStabilization staged, once the seed and the updates are those of the checkpoint. */
    void ApplyStabilization(Stabilization const& read);

    /**
     * @brief The generator a training checkpoint holds: rng_, or after a failed update
     *        (UpdateFailed) the copy kept at the last completed update (randomAtLastUpdate_).
     */
    std::mt19937 const& SavedGenerator() const noexcept { return updateFailed_ ? randomAtLastUpdate_ : rng_; }

    /** @brief Writes a checkpoint of `kind` atomically; a training one holds SavedGenerator(). */
    void Write(std::filesystem::path const& path, artifacts::ArtifactIdentity const& identity,
        artifacts::ArtifactKind kind);

    /** @brief Loads a checkpoint (all or nothing) and returns its header, read from the same stream. */
    artifacts::ArtifactHeader Read(
        std::filesystem::path const& path, artifacts::ArtifactIdentity const& expected, bool training);

    /**
     * @brief The generator of a training checkpoint, read at an update boundary
     *        (randomAtLastUpdate_ too); a failed update before it is forgotten.
     */
    void RestoreGenerator(std::mt19937 const& engine) noexcept;

    /** @brief Parameters of one block, in the order the graph lists them. */
    static std::vector<Parameter*> BlockParameters(Graph& network, std::string const& name);

    /**
     * @brief Pairs each parameter of a sharing critic block with its actor block's.
     * @throws std::invalid_argument when the two blocks do not have the same tensors, or the
     *         settings ask for two learning rates.
     */
    void TieSharedBlocks(std::vector<SharedBlock> const& shared);

    /** @brief Actor parameters, then the critic's own (its shared copies are the actor's). */
    std::vector<Parameter*> JointParameters();

    /** @brief The critic's copies of the shared blocks take the actor's values. */
    void CopySharedValues();

    void ResetProbes() noexcept;

    /** @brief Gradient sizes of this minibatch, before the optimizer steps consume them. */
    void ObserveProbeGradients() noexcept;

    /** @brief Keeps a learned log-std in its training bounds (a computed one is clamped by its head). */
    void ClampLogStd() noexcept;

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
