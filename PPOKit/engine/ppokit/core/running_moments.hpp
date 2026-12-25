// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/core/running_moments.hpp
 * @brief Mean and variance of a stream of numbers, updated one value at a time (Welford) and
 *        merged across streams (Chan et al.), in double precision.
 * @details The observation and value normalizations of PPOKit share this one implementation:
 *
 * @code
 * ppokit::core::RunningMoments moments;
 * moments.Add(1.0);
 * moments.Add(3.0);                       // mean 2, population variance 1
 * ppokit::core::RunningMoments other;
 * other.Add(5.0);
 * moments.Merge(other);                   // mean 3, variance 8/3: as if the three were added here
 * @endcode
 *
 * Welford's update keeps the sum of squared deviations (m2) instead of the sum of squares,
 * so the variance does not cancel when the mean is large compared with the spread. Merging
 * two summaries gives the summary of their union (Chan, Golub and LeVeque, 1979), which is
 * how statistics gathered apart (another environment, the next rollout) are combined.
 */
#pragma once

#include <cmath>
#include <cstdint>

namespace ppokit::core {

/** @brief Count, mean and sum of squared deviations of the values seen so far. */
struct RunningMoments final
{
    /** @brief Values summarized; a double, so that merging never overflows an integer. */
    double count = 0.0;
    double mean = 0.0;
    /** @brief Sum of the squared deviations from the mean (count x population variance). */
    double m2 = 0.0;

    /** @brief Adds one value (Welford). A non-finite value is the caller's to refuse. */
    void Add(double value) noexcept
    {
        count += 1.0;
        double const delta = value - mean;
        mean += delta / count;
        m2 += delta * (value - mean);
    }

    /** @brief Adds every value summarized by `other` (Chan's parallel combination). */
    void Merge(RunningMoments const& other) noexcept
    {
        if (other.count == 0.0)
        {
            return;
        }
        if (count == 0.0)
        {
            *this = other;
            return;
        }
        double const total = count + other.count;
        double const delta = other.mean - mean;
        mean += delta * (other.count / total);
        m2 += other.m2 + delta * delta * (count * other.count / total);
        count = total;
    }

    /** @brief Population variance; 0 with fewer than two values. */
    double Variance() const noexcept { return count < 2.0 ? 0.0 : m2 / count; }

    /** @brief True when the summary can come from real values (finite, non-negative spread). */
    bool Valid() const noexcept
    {
        return std::isfinite(count) && count >= 0.0 && std::floor(count) == count && std::isfinite(mean)
            && std::isfinite(m2) && m2 >= 0.0;
    }
};

} // namespace ppokit::core
