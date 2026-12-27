// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/runtime/advantages.hpp
 * @brief Advantage normalization and explained variance shared by every PPOKit rollout.
 * @details Rows are any transition type with `advantage`, `value`, `valueTarget` (of type
 * Row::ScalarType) and `learnable`. RolloutBuffer (one trajectory stream) and TeamRollout
 * (synchronized agents) both use these functions, so single-agent and MAPPO updates
 * normalize and diagnose identically.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <type_traits>

namespace ppokit::runtime {

/** @brief Small constant that keeps normalization and explained variance finite. */
template<typename Scalar>
constexpr Scalar AdvantageEpsilon = Scalar(1e-8);

/**
 * @brief Largest error, in units of the normalized result, for which a sum made in the
 *        scalar of the rows is kept.
 * @details The sums of a rollout in float lose digits when the values are far from zero and
 * differ by little: their mean can then lie outside them, which turns the sign of an
 * advantage. Both functions below therefore make the same sums in double too, and take
 * these when the two disagree by more than this. Ordinary rollouts agree far more closely:
 * they keep the arithmetic, and so the bits, of the models trained before this check. A kept
 * advantage is off by at most this much, plus this share of itself: only one that close to
 * zero can have another sign. Above some four million rows a sum in float stops growing, and
 * the one in double is always taken.
 */
inline constexpr double KeptSumError = 1e-3;

/**
 * @brief Shifts and scales the advantages of learnable rows to zero mean and unit variance.
 * @details Population variance; rows that are not learnable keep their value. Normalizing
 * makes the actor step size independent of the reward scale.
 * @return Number of learnable rows (nothing changes when it is zero).
 */
template<typename Row>
std::size_t NormalizeLearnableAdvantages(Row* rows, std::size_t count)
{
    using Scalar = typename Row::ScalarType;
    std::size_t learnable = 0;
    Scalar mean{};
    for (std::size_t index = 0; index < count; ++index)
    {
        if (rows[index].learnable)
        {
            if (!std::isfinite(rows[index].advantage))
            {
                throw std::invalid_argument("PPOKit update: non-finite advantage");
            }
            mean += rows[index].advantage;
            ++learnable;
        }
    }
    if (learnable == 0)
    {
        return 0;
    }
    mean /= static_cast<Scalar>(learnable);
    Scalar variance{};
    if (std::isfinite(mean))
    {
        for (std::size_t index = 0; index < count; ++index)
        {
            if (rows[index].learnable)
            {
                Scalar const centered = rows[index].advantage - mean;
                variance += centered * centered;
            }
        }
    }
    Scalar const scale = Scalar(1) /
        std::sqrt(variance / static_cast<Scalar>(learnable) + AdvantageEpsilon<Scalar>);
    bool const finite = std::isfinite(mean) && std::isfinite(variance) && std::isfinite(scale);
    if constexpr (!std::is_same_v<Scalar, double>)
    {
        // In double no sum of floats overflows: this also takes the values too large for the scalar.
        double preciseMean = 0;
        for (std::size_t index = 0; index < count; ++index)
            if (rows[index].learnable) preciseMean += static_cast<double>(rows[index].advantage);
        preciseMean /= static_cast<double>(learnable);
        double preciseVariance = 0;
        for (std::size_t index = 0; index < count; ++index)
        {
            if (!rows[index].learnable) continue;
            double const centered = static_cast<double>(rows[index].advantage) - preciseMean;
            preciseVariance += centered * centered;
        }
        double const preciseScale =
            1.0 / std::sqrt(preciseVariance / static_cast<double>(learnable) + AdvantageEpsilon<double>);
        if (!finite || std::abs(static_cast<double>(mean) - preciseMean) * preciseScale > KeptSumError
            || std::abs(static_cast<double>(scale) / preciseScale - 1.0) > KeptSumError)
        {
            for (std::size_t index = 0; index < count; ++index)
                if (rows[index].learnable)
                    rows[index].advantage = static_cast<Scalar>(
                        (static_cast<double>(rows[index].advantage) - preciseMean) * preciseScale);
            return learnable;
        }
    }
    if (finite)
    {
        // Preserve the historical arithmetic exactly on the nominal finite path.
        for (std::size_t index = 0; index < count; ++index)
        {
            if (rows[index].learnable)
            {
                rows[index].advantage = (rows[index].advantage - mean) * scale;
            }
        }
        return learnable;
    }

    // Scale before summing or squaring. This fallback avoids overflow without changing
    // any nominal result above; every normalized operand remains in [-1, 1].
    Scalar maximum{};
    for (std::size_t index = 0; index < count; ++index)
        if (rows[index].learnable) maximum = std::max(maximum, std::abs(rows[index].advantage));
    if (maximum == Scalar(0)) return learnable;
    Scalar normalizedMean{};
    for (std::size_t index = 0; index < count; ++index)
        if (rows[index].learnable) normalizedMean += rows[index].advantage / maximum;
    normalizedMean /= static_cast<Scalar>(learnable);
    Scalar normalizedVariance{};
    for (std::size_t index = 0; index < count; ++index)
    {
        if (!rows[index].learnable) continue;
        Scalar const centered = rows[index].advantage / maximum - normalizedMean;
        normalizedVariance += centered * centered;
    }
    normalizedVariance /= static_cast<Scalar>(learnable);
    if (normalizedVariance == Scalar(0))
    {
        for (std::size_t index = 0; index < count; ++index)
            if (rows[index].learnable) rows[index].advantage = Scalar(0);
        return learnable;
    }
    Scalar const normalizedEpsilon = AdvantageEpsilon<Scalar> / maximum / maximum;
    Scalar const normalizedScale = Scalar(1) / std::sqrt(normalizedVariance + normalizedEpsilon);
    if (!std::isfinite(normalizedScale))
        throw std::runtime_error("PPOKit update: advantage normalization overflowed");
    for (std::size_t index = 0; index < count; ++index)
        if (rows[index].learnable)
            rows[index].advantage = (rows[index].advantage / maximum - normalizedMean) * normalizedScale;
    return learnable;
}

/** @brief ExplainedVarianceOver with every sum made in `Sum`. */
template<typename Sum, typename RowAt>
Sum ExplainedVarianceIn(std::size_t count, RowAt const& rowAt) noexcept
{
    if (count == 0)
    {
        return Sum(0);
    }
    Sum const inverse = Sum(1) / static_cast<Sum>(count);
    Sum targetMean{};
    Sum residualMean{};
    for (std::size_t index = 0; index < count; ++index)
    {
        auto const& row = rowAt(index);
        Sum const target = static_cast<Sum>(row.valueTarget);
        targetMean += target;
        residualMean += target - static_cast<Sum>(row.value);
    }
    targetMean *= inverse;
    residualMean *= inverse;
    Sum targetVariance{};
    Sum residualVariance{};
    for (std::size_t index = 0; index < count; ++index)
    {
        auto const& row = rowAt(index);
        Sum const target = static_cast<Sum>(row.valueTarget) - targetMean;
        Sum const residual = static_cast<Sum>(row.valueTarget) - static_cast<Sum>(row.value) - residualMean;
        targetVariance += target * target;
        residualVariance += residual * residual;
    }
    targetVariance *= inverse;
    residualVariance *= inverse;
    if (targetVariance <= AdvantageEpsilon<Sum>)
    {
        return Sum(0);
    }
    Sum const explained = Sum(1) - residualVariance / targetVariance;
    return std::isfinite(explained) ? explained : Sum(0);
}

/**
 * @brief Fraction of the variance of the value targets that the critic explains, over the
 *        rows `rowAt(0)` to `rowAt(count - 1)`, in that order.
 * @details 1 - Var(target - value) / Var(target) over all rows, learnable or not (every
 * row trains the critic). 1 is a perfect critic, 0 no better than a constant, negative
 * worse than a constant. Returns 0 when the targets do not vary. Call it after the
 * advantages are computed and before they are normalized.
 */
template<typename Scalar, typename RowAt>
Scalar ExplainedVarianceOver(std::size_t count, RowAt const& rowAt) noexcept
{
    Scalar const explained = ExplainedVarianceIn<Scalar>(count, rowAt);
    if constexpr (!std::is_same_v<Scalar, double>)
    {
        double const precise = ExplainedVarianceIn<double>(count, rowAt);
        if (std::abs(static_cast<double>(explained) - precise) > KeptSumError * std::max(1.0, std::abs(precise)))
        {
            Scalar const rounded = static_cast<Scalar>(precise);
            return std::isfinite(rounded) ? rounded : Scalar(0);
        }
    }
    return explained;
}

/** @brief ExplainedVarianceOver the `count` contiguous rows starting at `rows`. */
template<typename Row>
typename Row::ScalarType ExplainedVarianceOf(Row const* rows, std::size_t count) noexcept
{
    return ExplainedVarianceOver<typename Row::ScalarType>(
        count, [rows](std::size_t index) -> Row const& { return rows[index]; });
}

} // namespace ppokit::runtime
