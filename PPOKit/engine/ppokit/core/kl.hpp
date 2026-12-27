// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/core/kl.hpp
 * @brief KL estimates of a PPO minibatch and the guard that skips an actor step.
 * @details Two estimates of KL(old || new) per sample, from the log ratio
 * log r = log pi_new(a|s) - log pi_old(a|s):
 * - sampled: -log r, noisy, can be slightly negative. log r is not bounded below (a sample
 *   whose action became very unlikely counts in full) and at most +20 above
 *   (ClippedSurrogate::guardLogRatio);
 * - approximate: r - 1 - log r, always non-negative (log r bounded to +/-20), computed as
 *   expm1(log r) - log r so that r close to 1 does not cancel. In double it keeps five
 *   digits down to |log r| of 1e-10, well below what a float log-probability resolves; in
 *   float the last subtraction still cancels, so a learner in float evaluates it in double.
 *   A log r that is NaN gives NaN: an invalid ratio is never reported as a KL of zero.
 * Learners report approximate KL. The guard skips the actor step of a minibatch whose
 * sampled KL reaches KlSkipFactor x target. A separate critic can still step; a joint
 * actor-critic optimizer skips the whole minibatch step. Earlier steps are not undone.
 */
#pragma once

#include <algorithm>
#include <cmath>

namespace ppokit::core {

/** @brief The actor step is skipped when the sampled minibatch KL reaches this multiple of the target. */
inline constexpr double KlSkipFactor = 1.5;
/** @brief Bound of |log r| in the approximate KL, so one sample cannot overflow it. */
inline constexpr double MaximumKlLogRatio = 20.0;

/** @brief Sampled KL term of one sample: -log r. */
template<typename Scalar>
constexpr Scalar SampledKl(Scalar logRatio) noexcept
{
    return -logRatio;
}

/**
 * @brief Approximate KL term of one sample: r - 1 - log r, never negative.
 * @return At most exp(20) - 21, about 4.9e8; NaN for a NaN log r.
 */
template<typename Scalar>
Scalar ApproximateKl(Scalar logRatio) noexcept
{
    if (std::isnan(logRatio))
    {
        // std::max below would turn it into 0, the value of an unchanged policy.
        return logRatio;
    }
    Scalar const bounded = std::clamp(logRatio, Scalar(-MaximumKlLogRatio), Scalar(MaximumKlLogRatio));
    return std::max(Scalar(0), std::expm1(bounded) - bounded);
}

/**
 * @brief Whether the actor may step after a minibatch of mean sampled KL `sampledKl`.
 * @param sampledKl Mean of SampledKl (negative log-ratio) over the minibatch actor samples.
 * @param targetKl Target KL; 0 turns the guard off.
 */
template<typename Scalar>
constexpr bool ActorStepAllowed(Scalar sampledKl, Scalar targetKl) noexcept
{
    return targetKl <= Scalar(0) || sampledKl < Scalar(KlSkipFactor) * targetKl;
}

} // namespace ppokit::core
