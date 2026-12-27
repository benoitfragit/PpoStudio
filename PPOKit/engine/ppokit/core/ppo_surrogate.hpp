// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/core/ppo_surrogate.hpp
 * @brief Clipped PPO surrogate of one sample and its derivative with respect to log pi.
 * @details PPO maximizes, for each collected sample,
 *
 *     objective = min(r * A, clip(r, 1 - epsilon, 1 + epsilon) * A),  r = pi_new(a|s) / pi_old(a|s)
 *
 * where A is the (normalized) advantage. The clipping removes any incentive to
 * move the policy further than epsilon from the collection policy in one update.
 * The learner minimizes `-objective`; its derivative with respect to
 * log pi_new is `-A * r` where the unclipped term is the minimum, and 0 where
 * the clipped term is (the sample then no longer pushes the policy).
 * Chain it with the head gradients (for instance GaussianAxisLogDensityGradient)
 * to obtain the derivatives of the actor outputs.
 */
#pragma once

#include <algorithm>
#include <cmath>

namespace ppokit::core {

/**
 * @brief Default bound of |log r| before exponentiation.
 * @details exp(20) ~ 4.9e8 is finite even in single precision; the bound keeps the exponential finite. Outside
 * this numerical guard the implemented objective is constant for either sign of A.
 */
template<typename Scalar>
inline constexpr Scalar DefaultMaximumAbsoluteLogRatio = Scalar(20);

/** @brief Values of the clipped surrogate for one sample. */
template<typename Scalar>
struct ClippedSurrogate final
{
    /** @brief log r after bounding to +/- maximumAbsoluteLogRatio. */
    Scalar logRatio;
    /** @brief log r that the KL guard reads: not bounded below, so that a policy that left an action far behind shows. */
    Scalar guardLogRatio;
    /** @brief r = exp(logRatio). */
    Scalar ratio;
    /** @brief min(r A, clip(r) A); the loss to minimize is -objective. */
    Scalar objective;
    /** @brief d(-objective) / d log pi_new: -A r while unclipped, else 0. */
    Scalar logProbabilityGradient;
    /** @brief True when |r - 1| > epsilon (counted by the clip-fraction diagnostic). */
    bool outsideClipRange;
};

/**
 * @brief Evaluates the clipped surrogate of one sample.
 * @param logProbability log pi_new(a|s) under the policy being optimized.
 * @param oldLogProbability log pi_old(a|s) recorded at collection time.
 * @param advantage Advantage estimate of the sample.
 * @param clip PPO epsilon, typically 0.1 to 0.3.
 * @param maximumAbsoluteLogRatio Overflow guard on |log r|.
 */
template<typename Scalar>
ClippedSurrogate<Scalar> EvaluateClippedSurrogate(Scalar logProbability, Scalar oldLogProbability,
    Scalar advantage, Scalar clip,
    Scalar maximumAbsoluteLogRatio = DefaultMaximumAbsoluteLogRatio<Scalar>) noexcept
{
    ClippedSurrogate<Scalar> result{};
    Scalar const rawLogRatio = logProbability - oldLogProbability;
    result.logRatio = std::clamp(rawLogRatio, -maximumAbsoluteLogRatio, maximumAbsoluteLogRatio);
    // Only the exponential needs the lower bound. Above, the bound stays: one action that became
    // far more likely must not hide, in the mean of the minibatch, those that became unlikely.
    result.guardLogRatio = std::min(rawLogRatio, maximumAbsoluteLogRatio);
    result.ratio = std::exp(result.logRatio);
    Scalar const clippedRatio = std::clamp(result.ratio, Scalar(1) - clip, Scalar(1) + clip);
    Scalar const unclippedTerm = result.ratio * advantage;
    Scalar const clippedTerm = clippedRatio * advantage;
    result.objective = std::min(unclippedTerm, clippedTerm);
    bool const differentiableRatio = rawLogRatio == result.logRatio;
    result.logProbabilityGradient = differentiableRatio && unclippedTerm <= clippedTerm ? -advantage * result.ratio : Scalar(0);
    result.outsideClipRange = std::abs(result.ratio - Scalar(1)) > clip;
    return result;
}

/** @brief Squared value error of one sample, possibly clipped, and its derivative. */
template<typename Scalar>
struct ValueError final
{
    /** @brief v - target, unclipped: a learner refuses a non-finite one. */
    Scalar error{};
    /** @brief The loss term of the sample. */
    Scalar loss{};
    /** @brief Its derivative with respect to the critic output. */
    Scalar gradient{};
    /** @brief The clipped term was the larger one: the sample no longer pulls the critic. */
    bool clipped = false;
};

/**
 * @brief Squared error of a critic output to its target, with the optional value clipping of
 *        PPO2 (Dhariwal et al., OpenAI Baselines; training.json "value_clip").
 * @details Without clipping (`clip` 0) the loss is (v - target)^2. With it, the loss is
 *
 *     max((v - target)^2, (v_old + clamp(v - v_old, -clip, clip) - target)^2)
 *
 * where v_old is the critic's value at collection, in the same scale as v and the target
 * (normalized when value normalization is on). The clipped term is larger only when v left
 * [v_old - clip, v_old + clip]; its derivative is then 0.
 * @param value Critic output v.
 * @param target Regression target.
 * @param oldValue v_old; ignored without clipping.
 * @param clip Half-width of the trust region; 0 turns the clipping off.
 */
template<typename Scalar>
ValueError<Scalar> EvaluateValueError(Scalar value, Scalar target, Scalar oldValue, Scalar clip) noexcept
{
    Scalar const error = value - target;
    ValueError<Scalar> result{error, error * error, Scalar(2) * error, false};
    // Inside the clip range the clipped term is the value itself: decided on the range, not by
    // rebuilding old + (value - old), whose rounding could make it differ from the value.
    if (clip <= Scalar(0) || std::abs(value - oldValue) <= clip)
    {
        return result;
    }
    Scalar const clippedError = oldValue + std::clamp(value - oldValue, -clip, clip) - target;
    Scalar const clippedLoss = clippedError * clippedError;
    if (clippedLoss > result.loss)
    {
        result = {error, clippedLoss, Scalar(0), true};
    }
    return result;
}

} // namespace ppokit::core
