// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Actor and critic block graphs for the hosted MAPPO trainer.
 * @details Implements the Models interface of ppokit::runtime::HostedTrainer with PPOKit
 * graphs (ppokit.graph/2): the actor reads the observation and ends in its action heads
 * (a Gaussian head by default; Bernoulli and categorical heads with heads::ActionHeads),
 * the critic reads the centralized critic input of task.json and ends in a value. Each
 * network has its own Adam; the log-std of the Gaussian head is clamped after each step.
 *
 * @code
 * auto const task = ppokit::schema::LoadTaskSchema("task.json");
 * auto const graphs = ppokit::schema::LoadBlockGraph("graph.json", task);
 * ppokit::graph::TeamGraphModels models(ppokit::schema::BuildGraph(graphs.actor),
 *     ppokit::schema::BuildGraph(graphs.critic), ppokit::schema::MakeInputSlices(graphs.actor, "actor", task),
 *     ppokit::schema::MakeCriticInputSlices(graphs.critic, task), settings, observationSize, criticSize,
 *     actionSize);
 * @endcode
 *
 * The rows the trainer passes go through the graphs in batches, the padding rows left out. A
 * batch computes what its rows compute one by one, bit for bit (ppokit/graph/graph.hpp), so the
 * batches change the speed and nothing else. A graph holds its last batch, a whole minibatch
 * unless that takes too much memory (HeldRows): a training backward differentiates the batch
 * the training forward left there, when the graph still holds it, and runs it again when not.
 * It is held as long as the weights are the same (ForgetPasses) and serves only for the same
 * rows, compared bit for bit. Not thread-safe.
 *
 * An actor with a memory (GRU or LSTM, ActorStateSize() above zero) is run from states the
 * caller holds, one per row: ActorMeansFromStates and ActorMeansAndFeaturesFromStates for the
 * steps of a collection or of a policy (every row starts from its state and the states after
 * the step are returned), ActorForwardSequences for training (the rows of a sequence continue
 * one another and the gradient goes back in time inside it; a batch then holds whole
 * sequences, see ReserveSequences). The critic uses the same convention independently,
 * starting from its own states for each member, including those that no longer act.
 */
#pragma once

#include "ppokit/core/ppo_settings.hpp"
#include "ppokit/graph/adam.hpp"
#include "ppokit/graph/environment_random.hpp"
#include "ppokit/graph/graph.hpp"
#include "ppokit/graph/policy_layout.hpp"
#include "ppokit/graph/probes.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <vector>

namespace ppokit::graph {

/** @brief Learning rates and mean gradient norms of the optimizer steps of a team update. */
struct TeamOptimizerReport final
{
    double actorLearningRate = 0.0;
    double criticLearningRate = 0.0;
    /** @brief Mean global L2 norm of the gradients before clipping, over the steps of the update. */
    double actorGradientNorm = 0.0;
    double criticGradientNorm = 0.0;
};

class TeamGraphModels final
{
public:
    /**
     * @param actor Actor graph, shared by every agent.
     * @param critic Centralized critic graph.
     * @param actorInputs Observation slices bound to the actor inputs.
     * @param criticInputs Critic-input slices bound to the critic inputs.
     * @param settings Learning rates, Adam arithmetic, initial log-std and its bounds, and the
     *        seed of the weights.
     * @param observationSize, criticSize, actionSize Values of one agent's observation,
     *        centralized critic input and action (task.json).
     * @throws std::invalid_argument when the graphs do not fit the sizes.
     */
    TeamGraphModels(Graph actor, Graph critic, std::vector<InputSlice> actorInputs,
        std::vector<InputSlice> criticInputs, core::PpoSettings const& settings, std::size_t observationSize,
        std::size_t criticSize, std::size_t actionSize);

    /**
     * @param actor Actor graph, shared by every agent.
     * @param critic Centralized critic graph.
     * @param actorInputs Observation slices bound to the actor inputs.
     * @param criticInputs Critic-input slices bound to the critic inputs.
     * @param settings As in the constructor above.
     * @param observationSize, criticSize, actionSize As in the constructor above.
     * @param heads Action component of each actor head output, for actions that are not all
     *        Gaussian: the actor then has one head per family used, in the order Gaussian,
     *        Bernoulli, categorical.
     */
    TeamGraphModels(Graph actor, Graph critic, std::vector<InputSlice> actorInputs,
        std::vector<InputSlice> criticInputs, core::PpoSettings const& settings, std::size_t observationSize,
        std::size_t criticSize, std::size_t actionSize, heads::ActionHeads heads);

    /** @brief Default pass size before accounting for convolution storage. */
    static constexpr std::size_t BatchRows = 64;
    /** @brief Node outputs of a minibatch that a graph takes whole (HeldRows): some 30 MiB with its other buffers. */
    static constexpr std::size_t HeldValues = std::size_t{1} << 20;

    std::size_t ObservationSize() const noexcept { return observationSize_; }
    std::size_t CriticSize() const noexcept { return criticSize_; }
    std::size_t ActionSize() const noexcept { return actionSize_; }
    /** @brief Values of one actor row: the outputs of every head, one head after the other. */
    std::size_t OutputSize() const noexcept { return outputSize_; }
    /** @brief Action component of each actor head output. */
    heads::ActionHeads const& Heads() const noexcept { return heads_; }

    /** @brief Passes the graphs ran, for tests and measurements: a pass that was still held is not counted again. */
    std::uint64_t Passes() const noexcept { return passes_; }
    /**
     * @brief The weights change, or may: the graphs hold no pass any more.
     * @details The one place that forgets. The steps, a rollback and new storage call it, and so does every accessor
     * that hands out the weights (Actor, Critic and their optimizers: a load goes through them). What a pass reads
     * besides the weights (rows, states, normalization) needs no call: it is compared (Run).
     */
    void ForgetPasses() noexcept { actorHolds_ = criticHolds_ = 0; }

    /** @brief Learned log standard deviation of a Gaussian component (head order). */
    float LogStd(std::size_t component) const { return head_->LogStd().value.at(component); }

    /**
     * @brief True when the actor must not run the rows of agents that do not act: the caller gives a null
     *        observation for them.
     * @details A dynamic range refuses limits that are not in order, and nothing says what a destroyed agent
     * holds (a rollout keeps zeros). The other actors run these rows, as before: nobody reads their outputs.
     */
    bool SkipsInactiveRows() const noexcept { return skipsInactiveRows_; }

    /** @brief Actor outputs of each row (the means when every action is Gaussian); a null row gives zeros. */
    void ActorMeans(float const* const* observations, std::size_t rows, float* means);

    /**
     * @brief ActorMeans, also copying the output of actor node `node` (a vector of `width`
     *        values) of each row into `features`, row after row; a null row gives zeros.
     * @details The learner asks for the rows of a step twice, when it observes them and when it acts on them: a pass
     * still held serves both.
     */
    void ActorMeansAndFeatures(float const* const* observations, std::size_t rows, float* means, NodeId node,
        std::size_t width, float* features);

    void CriticValues(float const* const* inputs, std::size_t rows, float* values);

    /** @brief Values and optional next states of independent critic steps, one state per non-null input. */
    void CriticValuesFromStates(float const* const* inputs, float const* const* states, std::size_t rows,
        float* values, float* nextStates);

    void ActorForward(float const* const* observations, std::size_t rows, float* means);

    /** @brief Values of the state an actor with memory carries from a step to the next (0: no memory). */
    std::size_t ActorStateSize() const noexcept { return actor_.StateSize(); }
    std::size_t CriticStateSize() const noexcept { return critic_.StateSize(); }

    /**
     * @brief Storage for either network to train on whole sequences of up to
     *        `length` rows. Call it once, before the first pass.
     * @throws std::invalid_argument for an empty sequence.
     */
    void ReserveSequences(std::size_t length);

    /**
     * @brief ActorMeans of an actor with memory: each non-null row starts from its state.
     * @param observations One observation per row; a null row has no agent.
     * @param rows Number of rows.
     * @param means Receives OutputSize() actor outputs per row.
     * @param states One pointer per row: the ActorStateSize() values the row starts from
     *        (ignored for a null row).
     * @param nextStates Receives the state after the step of each non-null row, row after row
     *        (`rows * ActorStateSize()` values; the rows of null observations are left as they are).
     */
    void ActorMeansFromStates(float const* const* observations, float const* const* states, std::size_t rows,
        float* means, float* nextStates);

    /**
     * @brief ActorMeansFromStates, also copying the output of actor node `node` (a vector of
     *        `width` values) of each row into `features`, row after row; a null row gives zeros.
     * @details As ActorMeansAndFeatures, a pass still held serves again.
     */
    void ActorMeansAndFeaturesFromStates(float const* const* observations, float const* const* states,
        std::size_t rows, float* means, float* nextStates, NodeId node, std::size_t width, float* features);

    /**
     * @brief Training forward of an actor with memory on sequences: the rows in time order,
     *        one sequence after the other, then the padding (null observations).
     * @param observations The rows in time order, one sequence after the other, then null padding rows. With
     *        SkipsInactiveRows(), a null row that has a state is no padding but a step where the agent did not act: it
     *        is left out, and the row after it starts from its own state.
     * @param rows Number of rows, padding included.
     * @param means Receives OutputSize() actor outputs per row.
     * @param states One pointer per row: a row with a state starts a sequence from it (taken
     *        as a constant), a row with a null state continues the row before it.
     * @throws std::invalid_argument when the first row or one after a row left out has no state, a sequence is longer
     *         than ReserveSequences allowed, or a row follows the padding.
     */
    void ActorForwardSequences(float const* const* observations, float const* const* states, std::size_t rows,
        float* means);

    /**
     * @brief Backpropagates d loss / d output of every remembered row, adds d loss / d log-std
     *        of the Gaussian head, one Adam step.
     */
    void ActorBackwardAndStep(float const* meanGradients, float const* logStdGradients);

    /** Replays the remembered minibatch, without recording probes, clipping or stepping Adam.
     *  The following real backward starts by clearing all parameter gradients again. */
    void ProbeActorGradient(float const* derivatives, float const* logStd);

private:
    void ActorGradient(float const* meanGradients, float const* logStdGradients, GraphProbes* probes);

public:
    void CriticForward(float const* const* inputs, std::size_t rows, float* values);

    /** @brief As ActorForwardSequences for the centralized critic. Only padding rows have null inputs. */
    void CriticForwardSequences(float const* const* inputs, float const* const* states, std::size_t rows,
        float* values);

    void CriticBackwardAndStep(float const* valueGradients);

    /**
     * @brief Remembers the weights and the optimizer states of both networks, before the first
     *        minibatch of an update. The buffers are reused: no allocation after the first call.
     */
    void BeginUpdate();

    /** @brief Learning rates in force and gradient norms of the steps since BeginUpdate. */
    TeamOptimizerReport Optimization() const noexcept;

    /** @brief Actor step size of the following updates (the KL-adaptive schedule); the critic's is kept. */
    void SetActorLearningRate(double rate) noexcept { actorOptimizer_->SetLearningRate(rate); }

    /**
     * @brief Puts back what BeginUpdate remembered: an update interrupted by an exception then
     *        leaves the actor, the critic, the log standard deviations and both optimizers as
     *        they were. Does nothing without a BeginUpdate since the last call.
     */
    void RollbackUpdate() noexcept;

    /**
     * @brief Probes fed by every training row and step (null: off, the default).
     * @details The trainer does not tell the models about epochs, so the probes see every
     * epoch of an update; reset them before the update to probe.
     */
    void SetProbes(GraphProbes* actor, GraphProbes* critic) noexcept;

    /**
     * @brief The graphs, for checkpoints, probes and tests.
     * @details The caller may write their weights: the passes they hold are forgotten. One that keeps the graph or a
     * Parameter and writes a weight later calls ForgetPasses.
     */
    Graph& Actor() noexcept;
    Graph& Critic() noexcept;
    /**
     * @brief The actor reads its observations through `spec` (task.json "normalize", see
     *        ppokit/core/observation_normalizer.hpp); call before any pass.
     * @throws std::invalid_argument for a spec of another observation size.
     */
    void NormalizeObservations(core::ObservationNormalizationSpec spec);

    /** @brief The normalization the actor reads through (published statistics). */
    core::ObservationNormalizer const& ObservationStatistics() const noexcept { return observationNormalizer_; }

    /** @brief Statistics loaded with a model. @throws std::invalid_argument for impossible ones. */
    void RestoreObservationStatistics(std::vector<core::RunningMoments> const& moments);

    /**
     * @brief Update boundary, after BeginUpdate: adds `rows` observations (null ones skipped)
     *        to the running statistics and publishes them; RollbackUpdate restores those of
     *        the collection.
     */
    void PublishObservationStatistics(float const* const* rows, std::size_t count);

    /** @brief Optimizers, for checkpoints; as Actor and Critic, whose weights they step. */
    Adam& ActorOptimizer() noexcept;
    Adam& CriticOptimizer() noexcept;

private:
    /**
     * @brief Checks that the actor ends in one head per action family, in the order Gaussian,
     *        Bernoulli, categorical, each with the outputs its components need.
     */
    void RequireHeads();

    /** @brief Storage of the batches, once: the graphs, their inputs and the gathered gradients. */
    void ReserveBatches();

    /** @brief Storage of the actor for batches of `rows` rows, and of the rows gathered for either network. */
    void ReserveActor(std::size_t rows);

    /**
     * @brief Rows of the batches of `network`: a whole minibatch, which then goes forward once, or BatchRows when what its
     *        nodes keep would exceed HeldValues. Large convolution buffers can further reduce either size.
     */
    std::size_t HeldRows(Graph const& network) const noexcept;

    /** @brief Whether Run may leave the pass its graph holds as it is, when it would read the same again. */
    enum class Reuse : std::uint8_t
    {
        No,
        SamePass,
    };

    /**
     * @brief Runs `network` on the `batch` rows gathered in batchRows_, unless it holds that very pass and `reuse`
     *        allows to keep it: then its outputs and all that its backward needs are already there.
     * @param states What each row starts from (batchStates_). Null for a network without memory.
     */
    void Run(Graph& network, InputBinder& inputs, std::size_t batch, float const* const* states, Reuse reuse);

    /** @brief Copy the initial states and sequence boundaries independently for each graph's held pass. */
    struct HeldStates final
    {
        void Reserve(std::size_t rows, std::size_t width);
        void Keep(float const* const* states, std::size_t batch, std::size_t width) noexcept;
        bool Matches(float const* const* states, std::size_t batch, std::size_t width) const noexcept;

        std::vector<float> values;
        std::vector<std::uint8_t> starts;
    };

    /**
     * @brief Forward pass of the next batch of `rows`: its non-null rows from `next` on, as
     *        many as the network reserved.
     * @param next First row to read; moved past the rows this batch read, null ones included.
     * @return The rows of the batch (none when only null rows were left); batchSlots_ tells
     *         which of `rows` each one is.
     */
    std::size_t ForwardBatch(Graph& network, InputBinder& inputs, float const* const* rows, std::size_t count,
        std::size_t& next, Reuse reuse = Reuse::No, float const* const* states = nullptr);

    /**
     * @brief Applies max_gradient_norm to one optimizer's tensors, if set.
     * @return The global norm of their gradients before clipping.
     */
    double ClipGradients(Adam& optimizer) const;

    /** @brief A null row (padding) gives zeros. */
    static void ZeroNullRows(float const* const* rows, std::size_t count, float* outputs, std::size_t width) noexcept;

    /** @brief Copies the outputs of every actor head for row `row` of the last batch, one head after the other. */
    void CopyActorOutputs(std::size_t row, float* outputs) const;

    /** @brief Backward of the remembered actor rows with the gradients of their heads; a batch not held runs again. */
    void BackpropagateActor(float const* gradients, GraphProbes* probes);

    /**
     * @brief The steps of an actor with memory: batches of non-null rows, each row from its
     *        state; means, states after the step and, with `node`, the output of that node.
     */
    void RunActorFromStates(float const* const* observations, float const* const* states, std::size_t rows,
        float* means, float* nextStates, NodeId const* node, std::size_t width, float* features);

    /** @brief Sequences that fit a batch, then only padding. Only the actor may skip inactive rows. */
    void RequireSequences(float const* const* inputs, float const* const* states, std::size_t rows,
        bool skipInactive) const;

    /**
     * @brief Forward pass of the next batch of the remembered sequences: whole sequences from
     *        row `next` on, as many as fit; the padding ends the rows.
     * @param next First row to read; moved past the rows of this batch (past the padding when
     *        no sequence is left).
     * @return The rows of the batch; batchSlots_ tells which remembered row each one is.
     */
    std::size_t ForwardSequenceBatch(Graph& network, std::size_t& next, Reuse reuse = Reuse::No);

    /** @brief Backward of the remembered critic rows with their value gradients; a batch not held runs again. */
    void BackpropagateCritic(float const* gradients);

    /** @brief Storage of the normalized rows of a batch (none without normalization). */
    void ReserveNormalizedRows();

    /** @brief What the actor reads for the `batch` rows of batchRows_: themselves, or their normalization. */
    float const* const* ActorBatch(std::size_t batch) noexcept;

    static void Remember(std::vector<float const*>& remembered, float const* const* rows, std::size_t count);

    core::PpoSettings settings_;
    std::size_t observationSize_;
    std::size_t criticSize_;
    std::size_t actionSize_;
    heads::ActionHeads heads_;
    Graph actor_;
    Graph critic_;
    InputBinder actorInputs_;
    InputBinder criticInputs_;
    /** @brief The Gaussian head, which owns the learned log standard deviations (null without one). */
    HeadNode* head_ = nullptr;
    /** @brief The actor has a dynamic range (SkipsInactiveRows). */
    bool skipsInactiveRows_ = false;
    /** @brief Number of outputs of each actor head, in graph output order, and their total. */
    std::vector<std::size_t> headWidths_;
    std::size_t outputSize_ = 0;
    /** @brief Rows of the batch in the graphs, and which row of the caller each one is. */
    std::vector<float const*> batchRows_;
    std::vector<std::size_t> batchSlots_;
    /** @brief Gradients of the batch being backpropagated: per actor head, and of the value. */
    std::vector<std::vector<float>> batchHeadGradients_;
    std::vector<float> batchValueGradients_;
    /** @brief The batch gradient of each head, as Graph::Backward takes them. */
    std::vector<float const*> headGradients_;
    std::unique_ptr<Adam> actorOptimizer_;
    std::unique_ptr<Adam> criticOptimizer_;
    /** @brief Gradient norms of the optimizer steps since BeginUpdate. */
    core::RunningMean actorSteps_;
    core::RunningMean criticSteps_;
    /** @brief Weights and optimizer states before the update in progress (BeginUpdate). */
    Adam::UpdateBackup actorBackup_;
    Adam::UpdateBackup criticBackup_;
    std::vector<float const*> actorRows_;
    std::vector<float const*> criticRows_;
    /** @brief The state each remembered row starts from (null: it continues the row before). */
    std::vector<float const*> actorStates_;
    std::vector<float const*> criticStates_;
    /** @brief Scratch space for the states of the batch being gathered. */
    std::vector<float const*> batchStates_;
    /** @brief Rows of the pass each graph holds, 0 for none (ForgetPasses). Its InputBinder still has what it read. */
    std::size_t actorHolds_ = 0;
    std::size_t criticHolds_ = 0;
    HeldStates heldActor_;
    HeldStates heldCritic_;
    std::uint64_t passes_ = 0;
    /** @brief Maximum steps of a single training sequence (ReserveSequences). */
    std::size_t sequenceLength_ = 0;
    GraphProbes* actorProbes_ = nullptr;
    GraphProbes* criticProbes_ = nullptr;
    /** @brief What the actor reads instead of the raw observation, and the statistics of the last collection. */
    core::ObservationNormalizer observationNormalizer_;
    core::ObservationNormalizer collectionNormalizer_;
    /** @brief True once the update in progress published new statistics (RollbackUpdate undoes it). */
    bool published_ = false;
    /** @brief Normalized rows of the batch in the actor. */
    std::vector<float> normalizedBatch_;
    std::vector<float const*> normalizedRows_;
};

/**
 * @brief Random interface of HostedTrainer on std::mt19937.
 * @details One generator shuffles and draws the actions. With generators per environment
 * (Environments().Derive), it only shuffles, and the actions of a row are drawn from the
 * generator of its environment (SelectRow).
 */
class StandardTeamRandom final
{
public:
    explicit StandardTeamRandom(std::uint32_t seed) : engine_(seed) {}

    /** @brief The generator, for checkpoints. */
    std::mt19937& Engine() noexcept { return engine_; }

    /** @brief The generators of the environments; none unless the owner makes them. */
    EnvironmentGenerators& Environments() noexcept { return environments_; }
    EnvironmentGenerators const& Environments() const noexcept { return environments_; }

    /** @brief The next draws are those of agent row `row`, of `rows` rows shared equally between the environments. */
    void SelectRow(std::size_t row, std::size_t rows) noexcept
    {
        selected_ = environments_.Enabled() ? row / (rows / environments_.Size()) : 0;
    }

    void Shuffle(std::vector<std::size_t>& order) { std::shuffle(order.begin(), order.end(), engine_); }

    float Normal(float mean, float deviation)
    {
        std::normal_distribution<float> distribution(mean, deviation);
        return distribution(Drawing());
    }

    /** @brief A draw in [0, 1), for Bernoulli and categorical actions. */
    float Uniform() noexcept { return heads::UnitUniform<float>(Drawing()); }

private:
    std::mt19937& Drawing() noexcept { return environments_.Enabled() ? environments_[selected_] : engine_; }

    std::mt19937 engine_;
    EnvironmentGenerators environments_;
    /** @brief Environment of the row the next draws are for (SelectRow). */
    std::size_t selected_ = 0;
};

} // namespace ppokit::graph
