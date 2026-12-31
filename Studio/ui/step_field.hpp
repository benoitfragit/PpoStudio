// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief A number in a field that ends with "-" and "+": the same control for every number of a list of settings.
 */
#pragma once

namespace ppokit::studio {

/** @brief What "-" and "+" do to a number. */
enum class NumberStep
{
    /** @brief One less, one more; ten with Ctrl. Held down, it goes on. */
    One,
    /** @brief One less or one more of its first digit: 0.2 becomes 0.3, and 0.02 becomes 0.03. */
    Digit,
    /** @brief Half, or twice: the rates, and the sizes that are usually powers of two. */
    Factor,
    /** @brief Half or twice as far ahead, for a discount: 0.99 looks 100 steps ahead, 0.995 looks 200. */
    Horizon,
};

/** @brief The numbers a field takes. */
struct NumberRange final
{
    double minimum = 0.;
    double maximum = 1.;
    NumberStep step = NumberStep::One;
    /** @brief Whole numbers only. */
    bool whole = false;
};

/** @brief The number "+" (or "-") makes of `value`, within its range. @param fast Ten steps of One at once. */
double SteppedNumber(double value, NumberRange const& range, bool up, bool fast = false);

/**
 * @brief Draws the field, with the width of the next item: the "-" and the "+" are inside.
 * @param id ImGui identifier ("##value"); the field and its signs are the last ImGui item afterwards.
 * @param value Number edited in place, kept within its range.
 * @return True when the number changed in this frame.
 */
bool StepField(char const* id, double& value, NumberRange const& range);

} // namespace ppokit::studio
