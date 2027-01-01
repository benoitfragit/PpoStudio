// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief PPO learner on block graphs: the actions and the values of a collection, with or without memory.
 */
#include "ppokit/graph/graph_learner.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace ppokit::graph {

void GraphLearnerCore::Decide(float const* observation, float* action, double& logProbability, double& value,
    std::size_t environment)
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

void GraphLearnerCore::Mean(float const* observation, float* action, std::size_t environment)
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

double GraphLearnerCore::Value(float const* observation, std::size_t environment)
{
    RequireEnvironment(environment);
    if (criticStateSize_ != 0)
    {
        return PeekValue(observation, environment);
    }
    return KeptValue(observation, environment);
}

void GraphLearnerCore::DecideAll(float const* const* observations, float* const* actions, double* logProbabilities,
    double* values, std::size_t count)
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
        try
        {
            actor_.Forward(actorInputs_.BindRows(networkObservations_.data(), rows), rows);
        }
        catch (RefusedRow const& refused)
        {
            RefuseEnvironment(refused, first + refused.Row());
        }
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

void GraphLearnerCore::ValueAll(std::uint32_t const* environments, float const* const* observations, double* values,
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

void GraphLearnerCore::RecordStep(std::size_t row, std::size_t environment, runtime::StepEnd end)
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

void GraphLearnerCore::StartEpisode(std::size_t environment)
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

void GraphLearnerCore::StartEpisodes()
{
    for (std::size_t environment = 0; environment < Environments(); ++environment)
    {
        StartEpisode(environment);
    }
}

double GraphLearnerCore::LogStd(std::size_t component) const
{
    if (gaussianHead_ == nullptr)
    {
        throw std::logic_error("PPOKit graph learner: a policy without Gaussian action has no log-std");
    }
    return gaussianHead_->CurrentLogStd(component);
}

void GraphLearnerCore::RefuseEnvironment(std::size_t environment) const
{
    throw std::out_of_range("PPOKit graph learner: environment " + std::to_string(environment) + " of "
        + std::to_string(knownValue_.size()));
}

double GraphLearnerCore::KeptValue(float const* observation, std::size_t environment)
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

void GraphLearnerCore::ValueRows(std::uint32_t const* environments, float const* const* observations, double* values,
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
        float const* outputs = nullptr;
        try
        {
            outputs = critic_.Forward(criticInputs_.BindRows(networkObservations_.data(), rows), rows).values;
        }
        catch (RefusedRow const& refused)
        {
            std::size_t const index = batchIndices_[refused.Row()];
            RefuseEnvironment(refused, environments != nullptr ? environments[index] : index);
        }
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

void GraphLearnerCore::RefuseEnvironment(RefusedRow const& refused, std::size_t environment)
{
    throw refused.At(environment, "environment " + std::to_string(environment));
}

double GraphLearnerCore::EvaluateCritic(float const* observation)
{
    RequireFinite(observation);
    if (criticReadsAction_) return 0.0;
    ++criticEvaluations_;
    // Collection, the GAE and the bootstrap read values in the environment's scale.
    return RequireFiniteValue(valueNormalizer_.Denormalize(critic_.Forward(criticInputs_.Bind(NetworkInput(observation))).values[0]));
}

void GraphLearnerCore::RunActor(float const* observation)
{
    RequireFinite(observation);
    actor_.Forward(actorInputs_.Bind(NetworkInput(observation)));
    RequireFiniteActorOutputs();
    BindDistribution(0, observation);
}

void GraphLearnerCore::DecideWithMemory(float const* observation, float* action, double& logProbability, double& value,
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

void GraphLearnerCore::RunActorWithMemory(float const* observation, std::size_t environment)
{
    RequireEnvironment(environment);
    float* const state = actorState_.data() + environment * actorStateSize_;
    actorStateRows_[0] = state;
    actor_.BindStates(actorStateRows_.data());
    RunActor(observation);
    actor_.ReadStates(0, state);
}

double GraphLearnerCore::PeekValue(float const* observation, std::size_t environment)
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

double GraphLearnerCore::AdvanceCritic(float const* observation, std::size_t environment)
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

void GraphLearnerCore::RequireFiniteActorOutputs() const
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

void GraphLearnerCore::BindDistribution(std::size_t row, float const* observation)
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

} // namespace ppokit::graph
