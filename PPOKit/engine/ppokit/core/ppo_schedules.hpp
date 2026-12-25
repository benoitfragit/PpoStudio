// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/core/ppo_schedules.hpp
 * @brief Optional schedules of a PPO run (training.json): the actor learning rate adapted to
 *        the measured KL, and a decreasing entropy coefficient. Shared by PPO and MAPPO.
 * @details Both are off by default ("constant"): the learners then use actor_learning_rate
 * and entropy_coefficient as they always did.
 *
 * KL-adaptive actor learning rate (learning_rate_schedule "kl_adaptive", as rl_games' adaptive
 * scheduler and the PPO of Schulman et al. 2017, section 4, with the step size in place of
 * the penalty): after each update, its mean approximate KL is compared with target_kl:
 *
 *     KL > 2 x target   -> rate / 1.5
 *     KL < target / 2   -> rate x 1.5
 *     otherwise         -> unchanged
 *
 * then kept within [minimum_actor_learning_rate, maximum_actor_learning_rate]. The KL is the
 * mean over every actor sample of the update, a representative measure, not one minibatch.
 * The rate in force is part of the training state (a resumed run continues from it). The KL
 * guard of core/kl.hpp is unchanged: a minibatch beyond 1.5 x target still skips its actor
 * step. The critic's rate never follows the actor's KL.
 *
 * Entropy schedule (entropy_schedule "linear" or "exponential"): the coefficient goes from
 * entropy_coefficient to final_entropy_coefficient over entropy_schedule_updates updates,
 * then stays there. It depends only on the number of updates made, so a resumed run takes
 * the same coefficient as an uninterrupted one.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace ppokit::core {

/** @brief How the actor learning rate evolves (training.json "learning_rate_schedule"). */
enum class LearningRateSchedule : std::uint8_t
{
    /** @brief actor_learning_rate for the whole run (historical behaviour). */
    Constant,
    /** @brief Divided or multiplied by KlRateFactor after each update, from its KL. */
    KlAdaptive,
};

/** @brief How the entropy coefficient evolves (training.json "entropy_schedule"). */
enum class EntropySchedule : std::uint8_t
{
    /** @brief entropy_coefficient for the whole run (historical behaviour). */
    Constant,
    /** @brief Straight line to final_entropy_coefficient. */
    Linear,
    /** @brief Geometric decay to final_entropy_coefficient (both must be positive). */
    Exponential,
};

/** @brief Factor by which the KL-adaptive schedule changes the rate. */
inline constexpr double KlRateFactor = 1.5;
/** @brief Above this multiple of the target, the rate is lowered. */
inline constexpr double KlRateHighRatio = 2.0;
/** @brief Below this multiple of the target, the rate is raised. */
inline constexpr double KlRateLowRatio = 0.5;

/**
 * @brief The actor rate for the next update, from the KL the last one measured.
 * @param rate Rate of the update just made.
 * @param kl Its mean approximate KL; a NaN (no actor sample) keeps the rate.
 * @param targetKl Positive target.
 * @param minimum, maximum Bounds of the rate.
 */
inline double AdaptLearningRate(double rate, double kl, double targetKl, double minimum, double maximum) noexcept
{
    double next = rate;
    if (kl > KlRateHighRatio * targetKl)
    {
        next = rate / KlRateFactor;
    }
    else if (kl < KlRateLowRatio * targetKl)
    {
        next = rate * KlRateFactor;
    }
    return std::clamp(next, minimum, maximum);
}

/**
 * @brief Entropy coefficient of an update.
 * @param schedule Constant, Linear or Exponential (training.json "entropy_schedule").
 * @param initial Coefficient of the first update.
 * @param final Coefficient reached after `span` updates.
 * @param updates Updates made before this one.
 * @param span Updates over which the coefficient moves from `initial` to `final` (positive).
 */
inline double ScheduledEntropyCoefficient(EntropySchedule schedule, double initial, double final, std::size_t span,
    std::uint64_t updates) noexcept
{
    if (schedule == EntropySchedule::Constant || span == 0)
    {
        return initial;
    }
    if (updates >= span)
    {
        return final;
    }
    double const progress = static_cast<double>(updates) / static_cast<double>(span);
    if (schedule == EntropySchedule::Linear)
    {
        return initial + (final - initial) * progress;
    }
    return initial * std::pow(final / initial, progress);
}

} // namespace ppokit::core
