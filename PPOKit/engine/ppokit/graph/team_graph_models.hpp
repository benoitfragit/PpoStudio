// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/graph/team_graph_models.hpp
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
 * An actor with a memory (a gru block, ActorStateSize() above zero) is run from states the
 * caller holds, one per row: ActorMeansFromStates and ActorMeansAndFeaturesFromStates for the
 * steps of a collection or of a policy (every row starts from its state and the states after
 * the step are returned), ActorForwardSequences for training (the rows of a sequence continue
 * one another and the gradient goes back in time inside it; a batch then holds whole
 * sequences, see ReserveSequences). An actor without memory takes none of these paths.
 */
#pragma once

#include "ppokit/core/ppo_settings.hpp"
#include "ppokit/graph/adam.hpp"
#include "ppokit/graph/environment_random.hpp"
#include "ppokit/graph/graph.hpp"
#include "ppokit/graph/policy_layout.hpp"
#include "ppokit/graph/probes.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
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
        std::size_t criticSize, std::size_t actionSize)
        : TeamGraphModels(std::move(actor), std::move(critic), std::move(actorInputs), std::move(criticInputs),
              settings, observationSize, criticSize, actionSize, heads::GaussianActionHeads(actionSize))
    {
    }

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
        std::size_t criticSize, std::size_t actionSize, heads::ActionHeads heads)
        : settings_(core::ValidatePpoSettings(settings)), observationSize_(observationSize),
          criticSize_(criticSize), actionSize_(actionSize), heads_(std::move(heads)), actor_(std::move(actor)),
          critic_(std::move(critic)), actorInputs_(std::move(actorInputs), observationSize),
          criticInputs_(std::move(criticInputs), criticSize)
    {
        RequireHeads();
        if (critic_.OutputCount() != 1 || critic_.OutputShape() != Shape::Vector(1))
        {
            throw std::invalid_argument("PPOKit team models: the critic outputs one value");
        }
        ReserveBatches();
        std::mt19937 rng(settings_.seed);
        actor_.Initialize(rng);
        critic_.Initialize(rng);
        if (head_ != nullptr)
        {
            std::fill(head_->LogStd().value.begin(), head_->LogStd().value.end(),
                static_cast<float>(settings_.initialLogStd));
        }
        actorOptimizer_ = std::make_unique<Adam>(actor_.Parameters(), AdamFor(settings_, settings_.actorLearningRate));
        criticOptimizer_ =
            std::make_unique<Adam>(critic_.Parameters(), AdamFor(settings_, settings_.criticLearningRate));
    }

    /** @brief Rows the graphs run at once at least: enough to share the per-pass work. */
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

    /** @brief Actor outputs of each row (the means when every action is Gaussian); a null row gives zeros. */
    void ActorMeans(float const* const* observations, std::size_t rows, float* means)
    {
        std::size_t next = 0;
        while (next < rows)
        {
            std::size_t const batch = ForwardBatch(actor_, actorInputs_, observations, rows, next);
            for (std::size_t row = 0; row < batch; ++row)
            {
                CopyActorOutputs(row, means + batchSlots_[row] * outputSize_);
            }
        }
        ZeroNullRows(observations, rows, means, outputSize_);
    }

    /**
     * @brief ActorMeans, also copying the output of actor node `node` (a vector of `width`
     *        values) of each row into `features`, row after row; a null row gives zeros.
     * @details The learner asks for the rows of a step twice, when it observes them and when it acts on them: a pass
     * still held serves both.
     */
    void ActorMeansAndFeatures(float const* const* observations, std::size_t rows, float* means, NodeId node,
        std::size_t width, float* features)
    {
        std::size_t next = 0;
        while (next < rows)
        {
            std::size_t const batch =
                ForwardBatch(actor_, actorInputs_, observations, rows, next, Reuse::SamePass);
            float const* const captured = actor_.OutputOf(node).values;
            for (std::size_t row = 0; row < batch; ++row)
            {
                CopyActorOutputs(row, means + batchSlots_[row] * outputSize_);
                std::copy(captured + row * width, captured + (row + 1) * width, features + batchSlots_[row] * width);
            }
        }
        ZeroNullRows(observations, rows, means, outputSize_);
        ZeroNullRows(observations, rows, features, width);
    }

    void CriticValues(float const* const* inputs, std::size_t rows, float* values)
    {
        std::size_t next = 0;
        while (next < rows)
        {
            std::size_t const batch = ForwardBatch(critic_, criticInputs_, inputs, rows, next);
            float const* const result = critic_.Output(0).values;
            for (std::size_t row = 0; row < batch; ++row)
            {
                values[batchSlots_[row]] = result[row];
            }
        }
        ZeroNullRows(inputs, rows, values, 1);
    }

    void ActorForward(float const* const* observations, std::size_t rows, float* means)
    {
        Remember(actorRows_, observations, rows);
        ActorMeans(observations, rows, means);
    }

    /** @brief Values of the state an actor with memory carries from a step to the next (0: no memory). */
    std::size_t ActorStateSize() const noexcept { return actor_.StateSize(); }

    /**
     * @brief Actors with memory: storage for training batches of whole sequences of up to
     *        `length` rows (ActorForwardSequences). Call it once, before the first pass.
     * @throws std::invalid_argument for an empty sequence.
     */
    void ReserveSequences(std::size_t length)
    {
        if (length == 0)
        {
            throw std::invalid_argument("PPOKit team models: a sequence holds at least one step");
        }
        sequenceRows_ = std::max(HeldRows(actor_), length);
        ReserveActor(sequenceRows_);
    }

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
        float* means, float* nextStates)
    {
        RunActorFromStates(observations, states, rows, means, nextStates, nullptr, 0, nullptr);
    }

    /**
     * @brief ActorMeansFromStates, also copying the output of actor node `node` (a vector of
     *        `width` values) of each row into `features`, row after row; a null row gives zeros.
     * @details As ActorMeansAndFeatures, a pass still held serves again.
     */
    void ActorMeansAndFeaturesFromStates(float const* const* observations, float const* const* states,
        std::size_t rows, float* means, float* nextStates, NodeId node, std::size_t width, float* features)
    {
        RunActorFromStates(observations, states, rows, means, nextStates, &node, width, features);
        ZeroNullRows(observations, rows, features, width);
    }

    /**
     * @brief Training forward of an actor with memory on sequences: the rows in time order,
     *        one sequence after the other, then the padding (null observations).
     * @param observations The rows in time order, one sequence after the other, then null padding rows.
     * @param rows Number of rows, padding included.
     * @param means Receives OutputSize() actor outputs per row.
     * @param states One pointer per row: a row with a state starts a sequence from it (taken
     *        as a constant), a row with a null state continues the row before it.
     * @throws std::invalid_argument when the first row has no state, a sequence is longer
     *         than ReserveSequences allowed, or a row follows the padding.
     */
    void ActorForwardSequences(float const* const* observations, float const* const* states, std::size_t rows,
        float* means)
    {
        RequireSequences(observations, states, rows);
        Remember(actorRows_, observations, rows);
        Remember(actorStates_, states, rows);
        std::size_t next = 0;
        while (next < rows)
        {
            std::size_t const batch = ForwardSequenceBatch(next);
            for (std::size_t row = 0; row < batch; ++row)
            {
                CopyActorOutputs(row, means + batchSlots_[row] * outputSize_);
            }
        }
        ZeroNullRows(observations, rows, means, outputSize_);
    }

    /**
     * @brief Backpropagates d loss / d output of every remembered row, adds d loss / d log-std
     *        of the Gaussian head, one Adam step.
     */
    void ActorBackwardAndStep(float const* meanGradients, float const* logStdGradients)
    {
        ActorGradient(meanGradients, logStdGradients, actorProbes_);
        if (actorProbes_ != nullptr) actorProbes_->ObserveGradients();
        actorSteps_.Add(ClipGradients(*actorOptimizer_));
        ForgetPasses();
        actorOptimizer_->Step();
        if (head_ == nullptr)
        {
            return;
        }
        for (float& value : head_->LogStd().value)
        {
            value = std::clamp(value, static_cast<float>(settings_.minimumLogStd),
                static_cast<float>(settings_.maximumLogStd));
        }
    }

    /** Replays the remembered minibatch, without recording probes, clipping or stepping Adam.
     *  The following real backward starts by clearing all parameter gradients again. */
    void ProbeActorGradient(float const* derivatives, float const* logStd)
    {
        ActorGradient(derivatives, logStd, nullptr);
    }

private:
    void ActorGradient(float const* meanGradients, float const* logStdGradients, GraphProbes* probes)
    {
        actor_.ZeroGradients();
        BackpropagateActor(meanGradients, probes);
        if (head_ != nullptr)
        {
            std::vector<float>& logStd = head_->LogStd().gradient;
            for (std::size_t component = 0; component < logStd.size(); ++component)
            {
                logStd[component] += logStdGradients[component];
            }
        }
    }

public:
    void CriticForward(float const* const* inputs, std::size_t rows, float* values)
    {
        Remember(criticRows_, inputs, rows);
        CriticValues(inputs, rows, values);
    }

    void CriticBackwardAndStep(float const* valueGradients)
    {
        critic_.ZeroGradients();
        BackpropagateCritic(valueGradients);
        if (criticProbes_ != nullptr)
        {
            criticProbes_->ObserveGradients();
        }
        criticSteps_.Add(ClipGradients(*criticOptimizer_));
        ForgetPasses();
        criticOptimizer_->Step();
    }

    /**
     * @brief Remembers the weights and the optimizer states of both networks, before the first
     *        minibatch of an update. The buffers are reused: no allocation after the first call.
     */
    void BeginUpdate()
    {
        actorBackup_.Capture(*actorOptimizer_);
        criticBackup_.Capture(*criticOptimizer_);
        actorSteps_ = core::RunningMean{};
        criticSteps_ = core::RunningMean{};
        if (observationNormalizer_.Running())
        {
            // The statistics the rollout was collected with (same sizes: no allocation).
            collectionNormalizer_ = observationNormalizer_;
        }
        published_ = false;
    }

    /** @brief Learning rates in force and gradient norms of the steps since BeginUpdate. */
    TeamOptimizerReport Optimization() const noexcept
    {
        return {actorOptimizer_->LearningRate(), criticOptimizer_->LearningRate(), actorSteps_.Mean(),
            criticSteps_.Mean()};
    }

    /** @brief Actor step size of the following updates (the KL-adaptive schedule); the critic's is kept. */
    void SetActorLearningRate(double rate) noexcept { actorOptimizer_->SetLearningRate(rate); }

    /**
     * @brief Puts back what BeginUpdate remembered: an update interrupted by an exception then
     *        leaves the actor, the critic, the log standard deviations and both optimizers as
     *        they were. Does nothing without a BeginUpdate since the last call.
     */
    void RollbackUpdate() noexcept
    {
        ForgetPasses();
        actorBackup_.Restore();
        criticBackup_.Restore();
        if (published_)
        {
            std::swap(observationNormalizer_, collectionNormalizer_);
            published_ = false;
        }
    }

    /**
     * @brief Probes fed by every training row and step (null: off, the default).
     * @details The trainer does not tell the models about epochs, so the probes see every
     * epoch of an update; reset them before the update to probe.
     */
    void SetProbes(GraphProbes* actor, GraphProbes* critic) noexcept
    {
        actorProbes_ = actor;
        criticProbes_ = critic;
    }

    /**
     * @brief The graphs, for checkpoints, probes and tests.
     * @details The caller may write their weights: the passes they hold are forgotten. One that keeps the graph or a
     * Parameter and writes a weight later calls ForgetPasses.
     */
    Graph& Actor() noexcept
    {
        ForgetPasses();
        return actor_;
    }
    Graph& Critic() noexcept
    {
        ForgetPasses();
        return critic_;
    }
    /**
     * @brief The actor reads its observations through `spec` (task.json "normalize", see
     *        ppokit/core/observation_normalizer.hpp); call before any pass.
     * @throws std::invalid_argument for a spec of another observation size, or running
     *         statistics with an actor with memory (their policy shift is not measured).
     */
    void NormalizeObservations(core::ObservationNormalizationSpec spec)
    {
        core::ObservationNormalizer normalizer(std::move(spec));
        if (normalizer.Enabled() && normalizer.Size() != observationSize_)
        {
            throw std::invalid_argument("PPOKit team models: the observation normalization does not fit the observation");
        }
        if (normalizer.Running() && actor_.StateSize() != 0)
        {
            throw std::invalid_argument("PPOKit team models: running observation statistics are not supported with an "
                                        "actor with memory; use \"fixed\"");
        }
        observationNormalizer_ = std::move(normalizer);
        collectionNormalizer_ = observationNormalizer_;
        ReserveNormalizedRows();
    }

    /** @brief The normalization the actor reads through (published statistics). */
    core::ObservationNormalizer const& ObservationStatistics() const noexcept { return observationNormalizer_; }

    /** @brief Statistics loaded with a model. @throws std::invalid_argument for impossible ones. */
    void RestoreObservationStatistics(std::vector<core::RunningMoments> const& moments)
    {
        observationNormalizer_.Restore(moments);
        collectionNormalizer_ = observationNormalizer_;
    }

    /**
     * @brief Update boundary, after BeginUpdate: adds `rows` observations (null ones skipped)
     *        to the running statistics and publishes them; RollbackUpdate restores those of
     *        the collection.
     */
    void PublishObservationStatistics(float const* const* rows, std::size_t count)
    {
        published_ = true;
        for (std::size_t row = 0; row < count; ++row)
        {
            if (rows[row] != nullptr)
            {
                observationNormalizer_.Observe(rows[row]);
            }
        }
        observationNormalizer_.Publish();
    }

    /** @brief Optimizers, for checkpoints; as Actor and Critic, whose weights they step. */
    Adam& ActorOptimizer() noexcept
    {
        ForgetPasses();
        return *actorOptimizer_;
    }
    Adam& CriticOptimizer() noexcept
    {
        ForgetPasses();
        return *criticOptimizer_;
    }

private:
    /**
     * @brief Checks that the actor ends in one head per action family, in the order Gaussian,
     *        Bernoulli, categorical, each with the outputs its components need.
     */
    void RequireHeads()
    {
        heads::ActionDistribution<float> const distribution(heads_, actionSize_, observationSize_);
        struct Family final
        {
            HeadKind kind;
            std::size_t outputs;
            char const* name;
        };
        Family const families[] = {{HeadKind::Gaussian, distribution.GaussianSize(), "Gaussian"},
            {HeadKind::Bernoulli, distribution.BernoulliSize(), "Bernoulli"},
            {HeadKind::Categorical, distribution.CategoricalLogits(), "categorical"}};
        std::size_t output = 0;
        for (Family const& family : families)
        {
            if (family.outputs == 0)
            {
                continue;
            }
            HeadNode* const head =
                output < actor_.OutputCount() ? dynamic_cast<HeadNode*>(&actor_.At(actor_.OutputId(output))) : nullptr;
            if (head == nullptr || head->Kind() != family.kind || head->OutputShape() != Shape::Vector(family.outputs))
            {
                throw std::invalid_argument(std::string("PPOKit team models: the actor must end in one ")
                    + family.name + " head of " + std::to_string(family.outputs) + " outputs");
            }
            if (family.kind == HeadKind::Gaussian)
            {
                head_ = head;
            }
            headWidths_.push_back(family.outputs);
            ++output;
        }
        if (output != actor_.OutputCount())
        {
            throw std::invalid_argument("PPOKit team models: the actor has a head without any action");
        }
        if (head_ != nullptr && head_->StateDependentLogStd())
        {
            throw std::invalid_argument("PPOKit team models: the log-std of the Gaussian head is learned "
                                        "(\"log_std\": \"state\" is for single-agent learners)");
        }
        outputSize_ = distribution.OutputSize();
    }

    /** @brief Storage of the batches, once: the graphs, their inputs and the gathered gradients. */
    void ReserveBatches()
    {
        // An update reads the gradients of the parameters only.
        actor_.SkipInputGradients();
        critic_.SkipInputGradients();
        std::size_t const rows = HeldRows(critic_);
        critic_.Reserve(rows);
        criticInputs_.Reserve(rows);
        batchValueGradients_.assign(rows, 0.F);
        batchHeadGradients_.resize(headWidths_.size());
        headGradients_.assign(headWidths_.size(), nullptr);
        ReserveActor(HeldRows(actor_));
    }

    /** @brief Storage of the actor for batches of `rows` rows, and of the rows gathered for either network. */
    void ReserveActor(std::size_t rows)
    {
        ForgetPasses();
        actor_.Reserve(rows);
        actorInputs_.Reserve(rows);
        std::size_t const gathered = std::max(rows, critic_.ReservedRows());
        batchRows_.assign(gathered, nullptr);
        ReserveNormalizedRows();
        batchSlots_.assign(gathered, 0);
        batchStates_.assign(rows, nullptr);
        heldStates_.assign(rows * actor_.StateSize(), 0.F);
        heldStarts_.assign(rows, 0);
        for (std::size_t head = 0; head < headWidths_.size(); ++head)
        {
            batchHeadGradients_[head].assign(rows * headWidths_[head], 0.F);
            headGradients_[head] = batchHeadGradients_[head].data();
        }
    }

    /**
     * @brief Rows of the batches of `network`: a whole minibatch, which then goes forward once, or BatchRows when the
     *        outputs of its nodes would exceed HeldValues (thousands of rows, or convolutions).
     */
    std::size_t HeldRows(Graph const& network) const noexcept
    {
        return settings_.minibatch <= HeldValues / network.RowSize() ? std::max(BatchRows, settings_.minibatch)
                                                                     : BatchRows;
    }

    /** @brief Whether Run may leave the pass its graph holds as it is, when it would read the same again. */
    enum class Reuse : std::uint8_t
    {
        No,
        SamePass,
    };

    /**
     * @brief Runs `network` on the `batch` rows gathered in batchRows_, unless it holds that very pass and `reuse`
     *        allows to keep it: then its outputs and all that its backward needs are already there.
     * @param states Actor with memory: what each row starts from (batchStates_). Null for a network without.
     */
    void Run(Graph& network, InputBinder& inputs, std::size_t batch, float const* const* states, Reuse reuse)
    {
        bool const actor = &network == &actor_;
        std::size_t& holds = actor ? actorHolds_ : criticHolds_;
        float const* const* const rows = actor ? ActorBatch(batch) : batchRows_.data();
        if (reuse == Reuse::SamePass && holds == batch && inputs.Holds(rows, batch)
            && (states == nullptr || HoldsStates(batch)))
        {
            return;
        }
        // A pass that throws leaves nothing to hold.
        holds = 0;
        if (states != nullptr)
        {
            network.BindStates(states);
            KeepStates(batch);
        }
        network.Forward(inputs.BindRows(rows, batch), batch);
        ++passes_;
        // An actor with memory given no states started from those of an earlier call: nothing to compare them with.
        holds = states != nullptr || network.StateSize() == 0 ? batch : 0;
    }

    /** @brief Copies what each row of batchStates_ starts from: a state, or (null) the row before it. */
    void KeepStates(std::size_t batch) noexcept
    {
        std::size_t const size = actor_.StateSize();
        for (std::size_t row = 0; row < batch; ++row)
        {
            heldStarts_[row] = batchStates_[row] != nullptr ? 1 : 0;
            if (batchStates_[row] != nullptr)
            {
                std::copy_n(batchStates_[row], size, &heldStates_[row * size]);
            }
        }
    }

    /** @brief Whether each row of batchStates_ starts from what KeepStates copied, bit for bit. */
    bool HoldsStates(std::size_t batch) const noexcept
    {
        std::size_t const size = actor_.StateSize();
        for (std::size_t row = 0; row < batch; ++row)
        {
            bool const starts = batchStates_[row] != nullptr;
            if (starts != (heldStarts_[row] != 0)
                || (starts && std::memcmp(batchStates_[row], &heldStates_[row * size], size * sizeof(float)) != 0))
            {
                return false;
            }
        }
        return true;
    }

    /**
     * @brief Forward pass of the next batch of `rows`: its non-null rows from `next` on, as
     *        many as the network reserved.
     * @param next First row to read; moved past the rows this batch read, null ones included.
     * @return The rows of the batch (none when only null rows were left); batchSlots_ tells
     *         which of `rows` each one is.
     */
    std::size_t ForwardBatch(Graph& network, InputBinder& inputs, float const* const* rows, std::size_t count,
        std::size_t& next, Reuse reuse = Reuse::No)
    {
        std::size_t batch = 0;
        for (; next < count && batch < network.ReservedRows(); ++next)
        {
            if (rows[next] != nullptr)
            {
                batchRows_[batch] = rows[next];
                batchSlots_[batch] = next;
                ++batch;
            }
        }
        if (batch != 0)
        {
            Run(network, inputs, batch, nullptr, reuse);
        }
        return batch;
    }

    /**
     * @brief Applies max_gradient_norm to one optimizer's tensors, if set.
     * @return The global norm of their gradients before clipping.
     */
    double ClipGradients(Adam& optimizer) const
    {
        if (settings_.maxGradientNorm > 0.0)
        {
            return optimizer.ClipGradientNorm(settings_.maxGradientNorm);
        }
        return optimizer.GradientNorm();
    }

    /** @brief A null row (padding) gives zeros. */
    static void ZeroNullRows(float const* const* rows, std::size_t count, float* outputs, std::size_t width) noexcept
    {
        for (std::size_t row = 0; row < count; ++row)
        {
            if (rows[row] == nullptr)
            {
                std::fill(outputs + row * width, outputs + (row + 1) * width, 0.F);
            }
        }
    }

    /** @brief Copies the outputs of every actor head for row `row` of the last batch, one head after the other. */
    void CopyActorOutputs(std::size_t row, float* outputs) const
    {
        for (std::size_t head = 0; head < headWidths_.size(); ++head)
        {
            float const* const values = actor_.Output(head).values + row * headWidths_[head];
            outputs = std::copy(values, values + headWidths_[head], outputs);
        }
    }

    /** @brief Backward of the remembered actor rows with the gradients of their heads; a batch not held runs again. */
    void BackpropagateActor(float const* gradients, GraphProbes* probes)
    {
        // The rows remembered by ActorForwardSequences run again as whole sequences.
        bool const sequences = !actorStates_.empty();
        std::size_t next = 0;
        while (next < actorRows_.size())
        {
            std::size_t const batch = sequences
                ? ForwardSequenceBatch(next, Reuse::SamePass)
                : ForwardBatch(actor_, actorInputs_, actorRows_.data(), actorRows_.size(), next, Reuse::SamePass);
            if (batch == 0)
            {
                continue;
            }
            if (probes != nullptr) probes->ObserveForward();
            for (std::size_t row = 0; row < batch; ++row)
            {
                float const* headGradient = gradients + batchSlots_[row] * outputSize_;
                for (std::size_t head = 0; head < headWidths_.size(); ++head)
                {
                    std::copy(headGradient, headGradient + headWidths_[head],
                        &batchHeadGradients_[head][row * headWidths_[head]]);
                    headGradient += headWidths_[head];
                }
            }
            actor_.Backward(headGradients_.data(), headGradients_.size());
        }
    }

    /**
     * @brief The steps of an actor with memory: batches of non-null rows, each row from its
     *        state; means, states after the step and, with `node`, the output of that node.
     */
    void RunActorFromStates(float const* const* observations, float const* const* states, std::size_t rows,
        float* means, float* nextStates, NodeId const* node, std::size_t width, float* features)
    {
        std::size_t const stateSize = actor_.StateSize();
        std::size_t next = 0;
        while (next < rows)
        {
            std::size_t batch = 0;
            for (; next < rows && batch < actor_.ReservedRows(); ++next)
            {
                if (observations[next] != nullptr)
                {
                    batchRows_[batch] = observations[next];
                    batchStates_[batch] = states[next];
                    batchSlots_[batch] = next;
                    ++batch;
                }
            }
            if (batch == 0)
            {
                continue;
            }
            Run(actor_, actorInputs_, batch, batchStates_.data(), node == nullptr ? Reuse::No : Reuse::SamePass);
            float const* const captured = node == nullptr ? nullptr : actor_.OutputOf(*node).values;
            for (std::size_t row = 0; row < batch; ++row)
            {
                std::size_t const slot = batchSlots_[row];
                CopyActorOutputs(row, means + slot * outputSize_);
                actor_.ReadStates(row, nextStates + slot * stateSize);
                if (captured != nullptr)
                {
                    std::copy(captured + row * width, captured + (row + 1) * width, features + slot * width);
                }
            }
        }
        ZeroNullRows(observations, rows, means, outputSize_);
    }

    /** @brief Checks the rows of ActorForwardSequences: sequences that fit a batch, then only padding. */
    void RequireSequences(float const* const* observations, float const* const* states, std::size_t rows) const
    {
        if (sequenceRows_ == 0)
        {
            throw std::invalid_argument("PPOKit team models: sequences need ReserveSequences first");
        }
        std::size_t length = 0;
        bool padding = false;
        for (std::size_t row = 0; row < rows; ++row)
        {
            if (observations[row] == nullptr)
            {
                padding = true;
                continue;
            }
            length = states[row] != nullptr ? 1 : length + 1;
            if (padding || (row == 0 && states[row] == nullptr) || length > sequenceRows_)
            {
                throw std::invalid_argument("PPOKit team models: the rows of an actor with memory are whole "
                                            "sequences of at most " + std::to_string(sequenceRows_)
                    + " steps, each starting from a state, followed by the padding");
            }
        }
    }

    /**
     * @brief Forward pass of the next batch of the remembered sequences: whole sequences from
     *        row `next` on, as many as fit; the padding ends the rows.
     * @param next First row to read; moved past the rows of this batch (past the padding when
     *        no sequence is left).
     * @return The rows of the batch; batchSlots_ tells which remembered row each one is.
     */
    std::size_t ForwardSequenceBatch(std::size_t& next, Reuse reuse = Reuse::No)
    {
        std::size_t const count = actorRows_.size();
        std::size_t batch = 0;
        while (next < count && actorRows_[next] != nullptr)
        {
            std::size_t last = next + 1;
            while (last < count && actorRows_[last] != nullptr && actorStates_[last] == nullptr)
            {
                ++last;
            }
            if (batch + (last - next) > sequenceRows_)
            {
                break;
            }
            for (; next < last; ++next)
            {
                batchRows_[batch] = actorRows_[next];
                batchStates_[batch] = actorStates_[next];
                batchSlots_[batch] = next;
                ++batch;
            }
        }
        if (batch == 0)
        {
            // Only the padding is left (RequireSequences checked that every sequence fits).
            next = count;
            return 0;
        }
        Run(actor_, actorInputs_, batch, batchStates_.data(), reuse);
        return batch;
    }

    /** @brief Backward of the remembered critic rows with their value gradients; a batch not held runs again. */
    void BackpropagateCritic(float const* gradients)
    {
        std::size_t next = 0;
        while (next < criticRows_.size())
        {
            std::size_t const batch =
                ForwardBatch(critic_, criticInputs_, criticRows_.data(), criticRows_.size(), next, Reuse::SamePass);
            if (batch == 0)
            {
                continue;
            }
            if (criticProbes_ != nullptr)
            {
                criticProbes_->ObserveForward();
            }
            for (std::size_t row = 0; row < batch; ++row)
            {
                batchValueGradients_[row] = gradients[batchSlots_[row]];
            }
            critic_.Backward(batchValueGradients_.data());
        }
    }

    /** @brief Storage of the normalized rows of a batch (none without normalization). */
    void ReserveNormalizedRows()
    {
        bool const normalized = observationNormalizer_.Enabled();
        normalizedBatch_.assign(normalized ? batchRows_.size() * observationSize_ : 0, 0.F);
        normalizedRows_.assign(normalized ? batchRows_.size() : 0, nullptr);
    }

    /** @brief What the actor reads for the `batch` rows of batchRows_: themselves, or their normalization. */
    float const* const* ActorBatch(std::size_t batch) noexcept
    {
        if (!observationNormalizer_.Enabled())
        {
            return batchRows_.data();
        }
        for (std::size_t row = 0; row < batch; ++row)
        {
            float* const normalized = normalizedBatch_.data() + row * observationSize_;
            observationNormalizer_.Normalize(batchRows_[row], normalized);
            normalizedRows_[row] = normalized;
        }
        return normalizedRows_.data();
    }

    static void Remember(std::vector<float const*>& remembered, float const* const* rows, std::size_t count)
    {
        remembered.assign(rows, rows + count);
    }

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
    /** @brief Actor with memory: the state each remembered row starts from (null: it continues the row before). */
    std::vector<float const*> actorStates_;
    /** @brief Actor with memory: the state of each row of the batch in the graph. */
    std::vector<float const*> batchStates_;
    /** @brief Rows of the pass each graph holds, 0 for none (ForgetPasses). Its InputBinder still has what it read. */
    std::size_t actorHolds_ = 0;
    std::size_t criticHolds_ = 0;
    /** @brief Actor with memory: what the rows of its pass started from (KeepStates). */
    std::vector<float> heldStates_;
    std::vector<std::uint8_t> heldStarts_;
    std::uint64_t passes_ = 0;
    /** @brief Rows of a batch of sequences (ReserveSequences); 0 without sequences. */
    std::size_t sequenceRows_ = 0;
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
