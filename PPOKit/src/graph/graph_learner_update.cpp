// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief PPO learner on block graphs: the parts of an update that do not read the rollout. The others are templates
 *        of the header.
 */
#include "ppokit/graph/graph_learner.hpp"

#include <algorithm>

namespace ppokit::graph {

std::size_t GraphLearnerCore::StepMinibatch(std::size_t actorSamples, core::UpdateStatistics& statistics)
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

void GraphLearnerCore::StepJoint()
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

double GraphLearnerCore::ClipGradients(Adam& optimizer) const
{
    if (settings_.maxGradientNorm > 0.0)
    {
        return optimizer.ClipGradientNorm(settings_.maxGradientNorm);
    }
    return optimizer.GradientNorm();
}

void GraphLearnerCore::SendHeadGradients(std::size_t row)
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

void GraphLearnerCore::ClearHeadGradients(std::size_t row) noexcept
{
    std::size_t const gaussian = distribution_.GaussianSize();
    std::size_t const bernoulli = distribution_.BernoulliSize();
    std::size_t const categorical = distribution_.CategoricalLogits();
    std::fill_n(gaussianGradient_.data() + row * gaussian, gaussian, 0.F);
    std::fill_n(bernoulliGradient_.data() + row * bernoulli, bernoulli, 0.F);
    std::fill_n(categoricalGradient_.data() + row * categorical, categorical, 0.F);
}

GraphLearnerCore::UpdatedState::References GraphLearnerCore::UpdatedValues() noexcept
{
    return {rng_, valueNormalizer_, observationNormalizer_, entropyCoefficient_, valueKnown_};
}

void GraphLearnerCore::BeginUpdate()
{
    policyBackup_.Capture(Joint() ? *jointOptimizer_ : *actorOptimizer_);
    if (criticOptimizer_)
    {
        criticBackup_.Capture(*criticOptimizer_);
    }
    // Last: a snapshot that is restorable is complete, Adam states included.
    beforeUpdate_.Capture(UpdatedValues());
}

void GraphLearnerCore::RollbackUpdate() noexcept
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

void GraphLearnerCore::ResetStepMeasures() noexcept
{
    actorSteps_ = core::RunningMean{};
    criticSteps_ = core::RunningMean{};
    clippedValues_ = 0;
}

void GraphLearnerCore::ReportStabilization(core::UpdateStatistics& statistics,
    runtime::PpoSampleCounts counts) const noexcept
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

void GraphLearnerCore::AdaptActorLearningRate(core::UpdateStatistics const& statistics, runtime::PpoSampleCounts counts)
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

void GraphLearnerCore::SetActorLearningRate(double rate) noexcept
{
    actorLearningRate_ = rate;
    actorOptimizer_->SetLearningRate(rate);
}

void GraphLearnerCore::ResetProbes() noexcept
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

void GraphLearnerCore::ObserveProbeGradients() noexcept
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

void GraphLearnerCore::ClampLogStd() noexcept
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

} // namespace ppokit::graph
