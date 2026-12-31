// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The settings and the statistics of a hosted MAPPO update, as plain values: the journal needs them, not the trainer.
 */
#pragma once

#include "ppokit/core/ppo_schedules.hpp"
#include "ppokit/core/value_normalizer.hpp"

#include <cstddef>
#include <cstdint>

namespace ppokit::runtime {

/** @brief PPO hyper-parameters of a hosted MAPPO update, in the scalar of the rollout. */
struct TeamPpoSettings final
{
    /** @brief Discount factor: weight of future rewards. */
    float gamma = 0.99F;
    /** @brief GAE bias/variance trade-off. */
    float lambda = 0.95F;
    /** @brief PPO clipping range epsilon. */
    float clip = 0.2F;
    /** @brief Weight of the entropy bonus of the action distribution. */
    float entropyCoefficient = 0.F;
    /** @brief Sampled KL target; zero disables the actor-step guard. */
    float targetKl = 0.F;
    /** @brief Entropy coefficient schedule (core/ppo_schedules.hpp); Constant by default. */
    core::EntropySchedule entropySchedule = core::EntropySchedule::Constant;
    float finalEntropyCoefficient = 0.F;
    std::size_t entropyScheduleUpdates = 1000;
    /** @brief Scale of the critic's targets (core/value_normalizer.hpp); None by default. */
    core::ValueNormalization valueNormalization = core::ValueNormalization::None;
    /** @brief Half-width of the value clipping, in the critic's scale; 0 turns it off. */
    float valueClip = 0.F;
    /** @brief Passes over each rollout. */
    std::size_t epochs = 4;
    /** @brief Rows per minibatch (the models' batch size). */
    std::size_t minibatch = 64;
};

/** @brief Diagnostics of one hosted update; means over the optimized samples. */
struct TeamUpdateStatistics final
{
    std::uint64_t update = 0;
    float policyLoss = 0.F;
    float valueLoss = 0.F;
    float entropy = 0.F;
    float approximateKl = 0.F;
    float clipFraction = 0.F;
    /** @brief Critic quality before the update (1 is perfect). */
    float explainedVariance = 0.F;
    /** @brief Mean |advantage| of the available rows, before normalization. */
    float advantageAbsMean = 0.F;
    /** @brief Sums of |gradient| sent to the networks (scale of the updates). */
    float actorDerivativeL1 = 0.F;
    float criticDerivativeL1 = 0.F;
    float logStdGradientL1 = 0.F;
    /** @brief Mean standard deviation of the Gaussian actions after the update. */
    float actionStdMean = 0.F;
    std::size_t learnableRows = 0;
    std::size_t criticRows = 0;
    /** @brief Minibatches whose actor step was skipped by the KL guard. */
    std::size_t actorKlSkips = 0;
    /** @brief Entropy coefficient the update used (the schedule's). */
    float entropyCoefficient = 0.F;
    /** @brief Fraction of the critic rows whose value clipping held them (0 without value clipping). */
    float valueClipFraction = 0.F;
    /** @brief Mean and deviation of the value targets after the update (0 and 1 without value normalization). */
    float valueMean = 0.F;
    float valueDeviation = 1.F;
    /** @brief Policy shift caused by publishing new observation statistics (0 without running normalization). */
    float normalizationKl = 0.F;
};

} // namespace ppokit::runtime
