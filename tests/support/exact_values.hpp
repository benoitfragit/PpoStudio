// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/support/exact_values.hpp
 * @brief Values that show any change in the order or the form of a computation, and their exact comparison.
 */
#pragma once

#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace ppokit::tests {

/** @brief What ExactValues draws besides ordinary numbers of very different sizes. */
enum class Extremes
{
    /** @brief Zeros of both signs and denormal numbers. */
    Finite,
    /** @brief Also, now and then, infinities, NaN and numbers whose products overflow. */
    NonFinite,
};

inline std::vector<float> ExactValues(std::size_t size, std::mt19937& rng, Extremes extremes)
{
    using Limits = std::numeric_limits<float>;
    std::uniform_real_distribution<float> uniform(-1.F, 1.F);
    float const small[] = {0.F, -0.F, Limits::denorm_min(), -Limits::denorm_min(), 1e-39F, -3e-41F, 1e-20F, -1e-25F};
    float const large[] = {Limits::infinity(), -Limits::infinity(), Limits::quiet_NaN(), 3e38F, -3e38F};
    std::vector<float> values(size);
    for (float& value : values)
    {
        unsigned const draw = rng() % 64;
        value = draw < 16 ? small[draw % 8] : draw < 24 ? 1e3F * uniform(rng) : uniform(rng);
        if (extremes == Extremes::NonFinite && rng() % 64 == 0)
        {
            value = large[rng() % 5];
        }
    }
    return values;
}

/** @brief Whether `count` values are the same bytes; the sign and payload of a NaN are free, as in C++. */
inline bool SameValues(float const* left, float const* right, std::size_t count)
{
    for (std::size_t index = 0; index < count; ++index)
    {
        bool const bothNan = std::isnan(left[index]) && std::isnan(right[index]);
        if (!bothNan && std::memcmp(left + index, right + index, sizeof(float)) != 0)
        {
            return false;
        }
    }
    return true;
}

inline bool SameValues(std::vector<float> const& left, std::vector<float> const& right)
{
    return left.size() == right.size() && SameValues(left.data(), right.data(), left.size());
}

} // namespace ppokit::tests
