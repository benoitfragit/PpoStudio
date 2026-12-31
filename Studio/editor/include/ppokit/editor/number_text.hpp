// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Numbers as text, the same bytes whatever the process locale (LC_NUMERIC).
 * @details `printf("%g")` writes the decimal separator of the locale, so a report generated
 * under a French or German locale would differ from one generated under "C". These helpers
 * go through `std::to_chars`, which ignores the locale and otherwise formats as printf does.
 *
 * @code
 * std::string const kl = ppokit::editor::GeneralText(0.012345, 3); // "0.0123"
 * std::string const x = ppokit::editor::FixedText(12.345, 1);      // "12.3"
 * @endcode
 */
#pragma once

#include <array>
#include <charconv>
#include <cstddef>
#include <string>
#include <system_error>

namespace ppokit::editor {

/** @brief Room for any double written with the precisions the editor uses ("%.0f" of 1e308 included). */
inline constexpr std::size_t NumberTextCapacity = 352;

/**
 * @brief Formats a number through std::to_chars.
 * @param value Number to write (a non-finite one gives "nan", "inf" or "-inf").
 * @param format Notation (general or fixed).
 * @param precision Significant digits (general) or decimals (fixed).
 * @return The text; empty when it does not fit NumberTextCapacity characters.
 */
inline std::string NumberText(double value, std::chars_format format, int precision)
{
    std::array<char, NumberTextCapacity> text{};
    std::to_chars_result const result = std::to_chars(text.data(), text.data() + text.size(), value, format, precision);
    return result.ec == std::errc() ? std::string(text.data(), result.ptr) : std::string();
}

/**
 * @brief A number as printf("%.<digits>g") writes it under the "C" locale.
 * @param value Number to write.
 * @param digits Significant digits kept.
 * @return The text ("0.0123", "1e+06").
 */
inline std::string GeneralText(double value, int digits)
{
    return NumberText(value, std::chars_format::general, digits);
}

/**
 * @brief A number as printf("%.<decimals>f") writes it under the "C" locale.
 * @param value Number to write.
 * @param decimals Digits after the decimal point.
 * @return The text ("12.3").
 */
inline std::string FixedText(double value, int decimals)
{
    return NumberText(value, std::chars_format::fixed, decimals);
}

/** @brief A number as a person types it in a file: 0.0003, 4096, 0.92 rather than 0.9200000001. */
inline std::string NumberAsTyped(double value)
{
    return GeneralText(value, 10);
}

/**
 * @brief "71 %" for a share of 0.7097: a whole percentage, by the rounding of printf ("%.0f").
 * @details Never "100 %" of what is not all, nor "0 %" of what is not nothing: 0.997 gives "99 %", 0.002 "< 1 %".
 */
inline std::string RoundedPercent(double share)
{
    std::string const whole = FixedText(100.0 * share, 0);
    if (share < 1.0 && whole == "100") return "99 %";
    if (share > 0.0 && whole == "0") return "< 1 %";
    return whole + " %";
}

/**
 * @brief A number of things in words: "1 suite", "5 suites".
 * @param count How many.
 * @param thing The name of one of them, whose plural takes an "s".
 */
inline std::string CountText(std::size_t count, char const* thing)
{
    return std::to_string(count) + " " + thing + (count == 1 ? "" : "s");
}

} // namespace ppokit::editor
