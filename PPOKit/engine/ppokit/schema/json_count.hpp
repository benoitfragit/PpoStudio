// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/schema/json_count.hpp
 * @brief Reads a count (updates, episodes, bytes, seeds) of a file PPOStudio wrote and anything may have damaged.
 * @details `get<std::uint64_t>()` turns -1 into 18446744073709551615 and converts 1e300, which C++
 *          leaves undefined. Both are refused here with the exception of a value of the wrong
 *          type, so that every reader treats them as it treats a text in place of a number.
 */
#pragma once

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>

namespace ppokit::schema::detail
{
/**
 * @brief `value` as a count of type `Count`.
 * @details A whole number written with a decimal point (8.0) is accepted up to 2^53, as before.
 * @throws nlohmann::json::type_error for anything but a whole number that `Count` holds.
 */
template <typename Count, typename AnyJson>
Count CountOf(AnyJson const& value)
{
    static_assert(std::is_unsigned_v<Count>, "a count is never negative");
    constexpr double LargestExactDouble = 9007199254740992.0;
    std::uint64_t count = 0;
    bool whole = false;
    if (value.is_number_float())
    {
        double const number = value.template get<double>();
        whole = number >= 0.0 && number <= LargestExactDouble && std::floor(number) == number;
        count = whole ? static_cast<std::uint64_t>(number) : 0;
    }
    else if (value.is_number_unsigned() || (value.is_number_integer() && value.template get<std::int64_t>() >= 0))
    {
        whole = true;
        count = value.template get<std::uint64_t>();
    }
    if (!whole || count > std::numeric_limits<Count>::max())
    {
        throw AnyJson::type_error::create(302,
            "a whole number from 0 to " + std::to_string(std::numeric_limits<Count>::max()) + " is expected", &value);
    }
    return static_cast<Count>(count);
}

/** @brief The count `key` of `object`, or `fallback` when the key is absent. */
template <typename Count, typename AnyJson>
Count CountOr(AnyJson const& object, char const* key, Count fallback)
{
    auto const found = object.find(key);
    return found == object.end() ? fallback : CountOf<Count>(*found);
}
} // namespace ppokit::schema::detail
