// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/core/value_normalizer.hpp
 * @brief Normalization of the critic's regression targets (training.json "value_normalization"),
 *        shared by the PPO and MAPPO learners.
 * @details With "running", the critic learns the return in a normalized scale: its output v
 * stands for the value mean + deviation x v. Everything outside the critic keeps the
 * environment's scale:
 * - collection, GAE and the bootstrap read Denormalize(v): rewards are never rescaled, and
 *   the advantages and the explained variance are those of the historical learner;
 * - the critic loss compares v with Normalize(target), and an optional value clipping
 *   bounds v around Normalize(V_old): both in the same normalized scale.
 * The statistics are the mean and variance of every value target seen (core::RunningMoments).
 * They change only at one deterministic point of each update, after the GAE and before the
 * first epoch (Publish), so that the critic is trained, and then read during the following
 * collection, with the same statistics. Not to be confused with the advantage normalization
 * (per rollout, for the actor) or a reward scaling (none: the rewards stay as they are).
 *
 * With fewer than two targets the statistics are the identity (mean 0, deviation 1): a fresh
 * run starts as the historical one, and a run resumed from a checkpoint saved without value
 * normalization reads its critic's outputs unchanged until the first update.
 *
 * The weights of the critic are not rescaled when the statistics move (PopArt, van Hasselt
 * et al., 2016): with Adam its exact form would also have to transform the optimizer's
 * moments, which PPOKit does not do; the move is small once many targets have been seen.
 * See guides/training-stability.md on the website.
 */
#pragma once

#include "ppokit/core/running_moments.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace ppokit::core {

/** @brief How the critic's targets are scaled (training.json "value_normalization"). */
enum class ValueNormalization : std::uint8_t
{
    /** @brief The critic regresses the raw returns (historical behaviour). */
    None,
    /** @brief The critic regresses returns normalized by their running mean and deviation. */
    Running,
};

/** @brief Running statistics of the value targets and the two conversions they define. */
class ValueNormalizer final
{
public:
    /** @brief Added to the variance before its square root, so that a constant target stays finite. */
    static constexpr double VarianceEpsilon = 1e-8;

    explicit ValueNormalizer(ValueNormalization mode = ValueNormalization::None) noexcept : mode_(mode) {}

    bool Enabled() const noexcept { return mode_ == ValueNormalization::Running; }
    ValueNormalization Mode() const noexcept { return mode_; }

    /** @brief The value in the environment's scale of a critic output. */
    double Denormalize(double output) const noexcept { return Enabled() ? mean_ + deviation_ * output : output; }

    /** @brief A value of the environment's scale in the critic's scale. */
    double Normalize(double value) const noexcept { return Enabled() ? (value - mean_) / deviation_ : value; }

    /** @brief Deviation the critic's scale is divided by (1 when disabled). */
    double Deviation() const noexcept { return deviation_; }
    double Mean() const noexcept { return mean_; }

    /** @brief Counts a value target for the next Publish; ignored when disabled. */
    void Observe(double target) noexcept
    {
        if (Enabled())
        {
            pending_.Add(target);
        }
    }

    /** @brief Adds the observed targets to the statistics, which the conversions then use. */
    void Publish() noexcept
    {
        moments_.Merge(pending_);
        pending_ = RunningMoments{};
        Refresh();
    }

    /** @brief Forgets the targets observed since the last Publish (an update that failed). */
    void DiscardPending() noexcept { pending_ = RunningMoments{}; }

    /** @brief The statistics published so far, for a checkpoint. */
    RunningMoments const& Moments() const noexcept { return moments_; }

    /**
     * @brief Statistics read from a checkpoint.
     * @throws std::invalid_argument for statistics no stream of values can have.
     */
    void Restore(RunningMoments const& moments)
    {
        if (!moments.Valid())
        {
            throw std::invalid_argument("PPOKit value normalization: invalid saved statistics");
        }
        moments_ = moments;
        pending_ = RunningMoments{};
        Refresh();
    }

private:
    void Refresh() noexcept
    {
        if (moments_.count < 2.0)
        {
            mean_ = 0.0;
            deviation_ = 1.0;
            return;
        }
        mean_ = moments_.mean;
        deviation_ = std::sqrt(moments_.Variance() + VarianceEpsilon);
    }

    ValueNormalization mode_;
    RunningMoments moments_;
    RunningMoments pending_;
    double mean_ = 0.0;
    double deviation_ = 1.0;
};

} // namespace ppokit::core
