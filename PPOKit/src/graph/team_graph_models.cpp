// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Actor and critic block graphs of a team: their passes, batch after batch, and their optimizer steps.
 */
#include "ppokit/graph/team_graph_models.hpp"

#include "ppokit/graph/dynamic_range_node.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace ppokit::graph {

TeamGraphModels::TeamGraphModels(Graph actor, Graph critic, std::vector<InputSlice> actorInputs,
    std::vector<InputSlice> criticInputs, core::PpoSettings const& settings, std::size_t observationSize,
    std::size_t criticSize, std::size_t actionSize)
    : TeamGraphModels(std::move(actor), std::move(critic), std::move(actorInputs), std::move(criticInputs),
          settings, observationSize, criticSize, actionSize, heads::GaussianActionHeads(actionSize))
{
}

TeamGraphModels::TeamGraphModels(Graph actor, Graph critic, std::vector<InputSlice> actorInputs,
    std::vector<InputSlice> criticInputs, core::PpoSettings const& settings, std::size_t observationSize,
    std::size_t criticSize, std::size_t actionSize, heads::ActionHeads heads)
    : settings_(core::ValidatePpoSettings(settings)), observationSize_(observationSize),
      criticSize_(criticSize), actionSize_(actionSize), heads_(std::move(heads)), actor_(std::move(actor)),
      critic_(std::move(critic)), actorInputs_(std::move(actorInputs), observationSize),
      criticInputs_(std::move(criticInputs), criticSize)
{
    RequireHeads();
    for (NodeId node = 0; node < actor_.NodeCount(); ++node)
    {
        skipsInactiveRows_ = skipsInactiveRows_ || dynamic_cast<DynamicRangeNode*>(&actor_.At(node)) != nullptr;
    }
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

void TeamGraphModels::ActorMeans(float const* const* observations, std::size_t rows, float* means)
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

void TeamGraphModels::ActorMeansAndFeatures(float const* const* observations, std::size_t rows, float* means,
    NodeId node, std::size_t width, float* features)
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

void TeamGraphModels::CriticValues(float const* const* inputs, std::size_t rows, float* values)
{
    CriticValuesFromStates(inputs, nullptr, rows, values, nullptr);
}

void TeamGraphModels::CriticValuesFromStates(float const* const* inputs, float const* const* states,
    std::size_t rows, float* values, float* nextStates)
{
    std::size_t next = 0;
    while (next < rows)
    {
        std::size_t const batch = ForwardBatch(critic_, criticInputs_, inputs, rows, next, Reuse::No, states);
        float const* const result = critic_.Output(0).values;
        for (std::size_t row = 0; row < batch; ++row)
        {
            std::size_t const slot = batchSlots_[row];
            values[slot] = result[row];
            if (nextStates != nullptr)
            {
                critic_.ReadStates(row, nextStates + slot * CriticStateSize());
            }
        }
    }
    ZeroNullRows(inputs, rows, values, 1);
}

void TeamGraphModels::ActorForward(float const* const* observations, std::size_t rows, float* means)
{
    actorStates_.clear();
    Remember(actorRows_, observations, rows);
    ActorMeans(observations, rows, means);
}

void TeamGraphModels::ReserveSequences(std::size_t length)
{
    if (length == 0)
    {
        throw std::invalid_argument("PPOKit team models: a sequence holds at least one step");
    }
    sequenceLength_ = length;
    if (CriticStateSize() != 0 && length > critic_.ReservedRows())
    {
        critic_.Reserve(length);
        criticInputs_.Reserve(length);
        batchValueGradients_.resize(length);
    }
    ReserveActor(std::max(HeldRows(actor_), ActorStateSize() == 0 ? std::size_t{0} : length));
}

void TeamGraphModels::ActorMeansFromStates(float const* const* observations, float const* const* states,
    std::size_t rows, float* means, float* nextStates)
{
    RunActorFromStates(observations, states, rows, means, nextStates, nullptr, 0, nullptr);
}

void TeamGraphModels::ActorMeansAndFeaturesFromStates(float const* const* observations, float const* const* states,
    std::size_t rows, float* means, float* nextStates, NodeId node, std::size_t width, float* features)
{
    RunActorFromStates(observations, states, rows, means, nextStates, &node, width, features);
    ZeroNullRows(observations, rows, features, width);
}

void TeamGraphModels::ActorForwardSequences(float const* const* observations, float const* const* states,
    std::size_t rows, float* means)
{
    RequireSequences(observations, states, rows, skipsInactiveRows_);
    Remember(actorRows_, observations, rows);
    Remember(actorStates_, states, rows);
    std::size_t next = 0;
    while (next < rows)
    {
        std::size_t const batch = ForwardSequenceBatch(actor_, next);
        for (std::size_t row = 0; row < batch; ++row)
        {
            CopyActorOutputs(row, means + batchSlots_[row] * outputSize_);
        }
    }
    ZeroNullRows(observations, rows, means, outputSize_);
}

void TeamGraphModels::ActorBackwardAndStep(float const* meanGradients, float const* logStdGradients)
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

void TeamGraphModels::ProbeActorGradient(float const* derivatives, float const* logStd)
{
    ActorGradient(derivatives, logStd, nullptr);
}

void TeamGraphModels::ActorGradient(float const* meanGradients, float const* logStdGradients, GraphProbes* probes)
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

void TeamGraphModels::CriticForward(float const* const* inputs, std::size_t rows, float* values)
{
    criticStates_.clear();
    Remember(criticRows_, inputs, rows);
    CriticValues(inputs, rows, values);
}

void TeamGraphModels::CriticForwardSequences(float const* const* inputs, float const* const* states,
    std::size_t rows, float* values)
{
    RequireSequences(inputs, states, rows, false);
    Remember(criticRows_, inputs, rows);
    Remember(criticStates_, states, rows);
    std::size_t next = 0;
    while (next < rows)
    {
        std::size_t const batch = ForwardSequenceBatch(critic_, next);
        float const* const result = critic_.Output(0).values;
        for (std::size_t row = 0; row < batch; ++row)
        {
            values[batchSlots_[row]] = result[row];
        }
    }
    ZeroNullRows(inputs, rows, values, 1);
}

void TeamGraphModels::CriticBackwardAndStep(float const* valueGradients)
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

void TeamGraphModels::BeginUpdate()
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

TeamOptimizerReport TeamGraphModels::Optimization() const noexcept
{
    return {actorOptimizer_->LearningRate(), criticOptimizer_->LearningRate(), actorSteps_.Mean(),
        criticSteps_.Mean()};
}

void TeamGraphModels::RollbackUpdate() noexcept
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

void TeamGraphModels::SetProbes(GraphProbes* actor, GraphProbes* critic) noexcept
{
    actorProbes_ = actor;
    criticProbes_ = critic;
}

Graph& TeamGraphModels::Actor() noexcept
{
    ForgetPasses();
    return actor_;
}

Graph& TeamGraphModels::Critic() noexcept
{
    ForgetPasses();
    return critic_;
}

void TeamGraphModels::NormalizeObservations(core::ObservationNormalizationSpec spec)
{
    core::ObservationNormalizer normalizer(std::move(spec));
    if (normalizer.Enabled() && normalizer.Size() != observationSize_)
    {
        throw std::invalid_argument("PPOKit team models: the observation normalization does not fit the observation");
    }
    observationNormalizer_ = std::move(normalizer);
    collectionNormalizer_ = observationNormalizer_;
    ReserveNormalizedRows();
}

void TeamGraphModels::RestoreObservationStatistics(std::vector<core::RunningMoments> const& moments)
{
    observationNormalizer_.Restore(moments);
    collectionNormalizer_ = observationNormalizer_;
}

void TeamGraphModels::PublishObservationStatistics(float const* const* rows, std::size_t count)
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

Adam& TeamGraphModels::ActorOptimizer() noexcept
{
    ForgetPasses();
    return *actorOptimizer_;
}

Adam& TeamGraphModels::CriticOptimizer() noexcept
{
    ForgetPasses();
    return *criticOptimizer_;
}

void TeamGraphModels::RequireHeads()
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

void TeamGraphModels::ReserveBatches()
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

void TeamGraphModels::ReserveActor(std::size_t rows)
{
    ForgetPasses();
    actor_.Reserve(rows);
    actorInputs_.Reserve(rows);
    std::size_t const gathered = std::max(rows, critic_.ReservedRows());
    batchRows_.assign(gathered, nullptr);
    ReserveNormalizedRows();
    batchSlots_.assign(gathered, 0);
    batchStates_.assign(gathered, nullptr);
    heldActor_.Reserve(rows, ActorStateSize());
    heldCritic_.Reserve(critic_.ReservedRows(), CriticStateSize());
    for (std::size_t head = 0; head < headWidths_.size(); ++head)
    {
        batchHeadGradients_[head].assign(rows * headWidths_[head], 0.F);
        headGradients_[head] = batchHeadGradients_[head].data();
    }
}

std::size_t TeamGraphModels::HeldRows(Graph const& network) const noexcept
{
    std::size_t const rows = settings_.minibatch <= HeldValues / network.RowSize()
        ? std::max(BatchRows, settings_.minibatch) : BatchRows;
    return network.ConvolutionPassRows(rows);
}

void TeamGraphModels::Run(Graph& network, InputBinder& inputs, std::size_t batch, float const* const* states,
    Reuse reuse)
{
    bool const actor = &network == &actor_;
    std::size_t& holds = actor ? actorHolds_ : criticHolds_;
    HeldStates& held = actor ? heldActor_ : heldCritic_;
    float const* const* const rows = actor ? ActorBatch(batch) : batchRows_.data();
    if (reuse == Reuse::SamePass && holds == batch && inputs.Holds(rows, batch)
        && (network.StateSize() == 0 || (states != nullptr && held.Matches(states, batch, network.StateSize()))))
    {
        return;
    }
    // A pass that throws leaves nothing to hold.
    holds = 0;
    if (network.StateSize() != 0)
    {
        network.BindStates(states);
        if (states != nullptr) held.Keep(states, batch, network.StateSize());
    }
    try
    {
        network.Forward(inputs.BindRows(rows, batch), batch);
    }
    catch (RefusedRow const& refused)
    {
        // The batch leaves out the null rows: the caller knows its own ones.
        std::size_t const slot = batchSlots_[refused.Row()];
        throw refused.At(slot, "row " + std::to_string(slot));
    }
    ++passes_;
    // A pass with implicit zero states has no explicit sequence boundaries to compare.
    holds = states != nullptr || network.StateSize() == 0 ? batch : 0;
}

void TeamGraphModels::HeldStates::Reserve(std::size_t rows, std::size_t width)
{
    values.assign(detail::CheckedProduct(rows, width), 0.F);
    starts.assign(width == 0 ? 0 : rows, 0);
}

void TeamGraphModels::HeldStates::Keep(float const* const* states, std::size_t batch, std::size_t width) noexcept
{
    for (std::size_t row = 0; row < batch; ++row)
    {
        starts[row] = states[row] != nullptr ? 1 : 0;
        if (states[row] != nullptr)
        {
            std::copy_n(states[row], width, &values[row * width]);
        }
    }
}

bool TeamGraphModels::HeldStates::Matches(float const* const* states, std::size_t batch,
    std::size_t width) const noexcept
{
    for (std::size_t row = 0; row < batch; ++row)
    {
        bool const begins = states[row] != nullptr;
        if (begins != (starts[row] != 0)
            || (begins && std::memcmp(states[row], &values[row * width], width * sizeof(float)) != 0))
        {
            return false;
        }
    }
    return true;
}

std::size_t TeamGraphModels::ForwardBatch(Graph& network, InputBinder& inputs, float const* const* rows,
    std::size_t count, std::size_t& next, Reuse reuse, float const* const* states)
{
    std::size_t batch = 0;
    for (; next < count && batch < network.ReservedRows(); ++next)
    {
        if (rows[next] != nullptr)
        {
            if (states != nullptr)
            {
                if (states[next] == nullptr)
                {
                    throw std::invalid_argument("PPOKit team models: an independent step needs its own state");
                }
                batchStates_[batch] = states[next];
            }
            batchRows_[batch] = rows[next];
            batchSlots_[batch] = next;
            ++batch;
        }
    }
    if (batch != 0)
    {
        Run(network, inputs, batch, states == nullptr ? nullptr : batchStates_.data(), reuse);
    }
    return batch;
}

double TeamGraphModels::ClipGradients(Adam& optimizer) const
{
    if (settings_.maxGradientNorm > 0.0)
    {
        return optimizer.ClipGradientNorm(settings_.maxGradientNorm);
    }
    return optimizer.GradientNorm();
}

void TeamGraphModels::ZeroNullRows(float const* const* rows, std::size_t count, float* outputs,
    std::size_t width) noexcept
{
    for (std::size_t row = 0; row < count; ++row)
    {
        if (rows[row] == nullptr)
        {
            std::fill(outputs + row * width, outputs + (row + 1) * width, 0.F);
        }
    }
}

void TeamGraphModels::CopyActorOutputs(std::size_t row, float* outputs) const
{
    for (std::size_t head = 0; head < headWidths_.size(); ++head)
    {
        float const* const values = actor_.Output(head).values + row * headWidths_[head];
        outputs = std::copy(values, values + headWidths_[head], outputs);
    }
}

void TeamGraphModels::BackpropagateActor(float const* gradients, GraphProbes* probes)
{
    // The rows remembered by ActorForwardSequences run again as whole sequences.
    bool const sequences = !actorStates_.empty();
    std::size_t next = 0;
    while (next < actorRows_.size())
    {
        std::size_t const batch = sequences
            ? ForwardSequenceBatch(actor_, next, Reuse::SamePass)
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

void TeamGraphModels::RunActorFromStates(float const* const* observations, float const* const* states, std::size_t rows,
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

void TeamGraphModels::RequireSequences(float const* const* inputs, float const* const* states,
    std::size_t rows, bool skipInactive) const
{
    if (sequenceLength_ == 0 || states == nullptr)
    {
        throw std::invalid_argument("PPOKit team models: sequences need initial states and ReserveSequences first");
    }
    std::size_t length = 0;
    bool padding = false;
    for (std::size_t row = 0; row < rows; ++row)
    {
        if (inputs[row] == nullptr)
        {
            // With a state, a step that SkipsInactiveRows() leaves out: the next row cannot continue it.
            padding = padding || states[row] == nullptr || !skipInactive;
            length = 0;
            continue;
        }
        bool const continuesNothing = states[row] == nullptr && length == 0;
        length = states[row] != nullptr ? 1 : length + 1;
        if (padding || continuesNothing || length > sequenceLength_)
        {
            throw std::invalid_argument("PPOKit team models: rows with memory are whole "
                                        "sequences of at most " + std::to_string(sequenceLength_)
                + " steps, each starting from a state, followed by the padding");
        }
    }
}

std::size_t TeamGraphModels::ForwardSequenceBatch(Graph& network, std::size_t& next, Reuse reuse)
{
    bool const actor = &network == &actor_;
    auto const& rows = actor ? actorRows_ : criticRows_;
    auto const& states = actor ? actorStates_ : criticStates_;
    std::size_t const count = rows.size();
    std::size_t batch = 0;
    while (next < count && (rows[next] != nullptr || states[next] != nullptr))
    {
        if (rows[next] == nullptr)
        {
            // A step where the agent did not act (RequireSequences).
            ++next;
            continue;
        }
        std::size_t last = next + 1;
        while (last < count && rows[last] != nullptr && states[last] == nullptr)
        {
            ++last;
        }
        if (last - next > network.ReservedRows() - batch)
        {
            break;
        }
        for (; next < last; ++next)
        {
            batchRows_[batch] = rows[next];
            batchStates_[batch] = states[next];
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
    Run(network, actor ? actorInputs_ : criticInputs_, batch, batchStates_.data(), reuse);
    return batch;
}

void TeamGraphModels::BackpropagateCritic(float const* gradients)
{
    std::size_t next = 0;
    while (next < criticRows_.size())
    {
        std::size_t const batch = criticStates_.empty()
            ? ForwardBatch(critic_, criticInputs_, criticRows_.data(), criticRows_.size(), next, Reuse::SamePass)
            : ForwardSequenceBatch(critic_, next, Reuse::SamePass);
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

void TeamGraphModels::ReserveNormalizedRows()
{
    bool const normalized = observationNormalizer_.Enabled();
    normalizedBatch_.assign(normalized ? actor_.ReservedRows() * observationSize_ : 0, 0.F);
    normalizedRows_.assign(normalized ? actor_.ReservedRows() : 0, nullptr);
}

float const* const* TeamGraphModels::ActorBatch(std::size_t batch) noexcept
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

void TeamGraphModels::Remember(std::vector<float const*>& remembered, float const* const* rows, std::size_t count)
{
    remembered.assign(rows, rows + count);
}

} // namespace ppokit::graph
