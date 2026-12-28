// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/compute/operations.hpp
 * @brief The elementary operations every computation is made of.
 * @details A published operation never changes: another meaning is another operation, added at the end. A trained
 * model depends on their bits, and their words are part of the hash of a computation (recipe.hpp).
 *
 * Values are `double`. An operation in single precision takes `float` values held in `double`, and gives the bits
 * that the same line of C++ gives with `float`:
 * - "rounded" (+ - x / and the square root): computed in `double`, then rounded, which is the `float` operation;
 * - "function" (sin...): the `float` function of the C++ library, which another rounding does not give;
 * - "exact": nothing to round.
 *
 * | Word | Gives | At its edges |
 * |---|---|---|
 * | negate, absolute | -a, abs(a) | change the sign bit alone: -0, NaN and infinities included |
 * | sqrt | the root of a | NaN below 0; -0 for -0 |
 * | sin, cos | of a, in radians | NaN for an infinity |
 * | asin | in [-pi/2, pi/2] | NaN outside [-1, 1] |
 * | tanh | in [-1, 1] | 1 and -1 at the infinities |
 * | add, subtract, multiply | a + b, a - b, a x b | those of IEEE 754 |
 * | divide | a / b | an infinity for b = 0, NaN for 0 / 0: no protection |
 * | remainder | a - n b, n the whole number nearest to a / b, even when two are | NaN for b = 0 or an infinite a; keeps the sign of a when it is 0 |
 * | copysign | abs(a) with the sign of b | the sign bit: -0 is negative; that of a NaN changes with the compiler |
 * | less, less_equal, greater | 1 or 0 | 0 as soon as one side is NaN |
 * | clamp | b when a < b, else c when c < a, else a | NaN stays NaN; b wins when b > c |
 * | choose | b when a is not 0, else c | the side that is not chosen is not computed |
 * | atan2 | the angle whose sine goes with a and cosine with b, in [-pi, pi] | 0 for 0 and 0; the sign of a zero counts |
 * | minimum, maximum | the smaller, the larger, as std::min and std::max | a when one side is NaN |
 * | exp | e to the power a | an infinity beyond about 709, 88 in single precision |
 * | log | the natural logarithm of a | -infinity for 0, NaN below 0 |
 * | to_single | a rounded to the nearest `float`, in both precisions | an infinity beyond the largest one |
 */
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace ppokit::compute {

/** @brief X(operation, word, how many values it reads, how single precision is reached, its line of C++). */
#define PPOKIT_COMPUTE_OPERATIONS(X)                                                                                   \
    X(Negate, "negate", 1, Exact, -a)                                                                                  \
    X(Absolute, "absolute", 1, Exact, std::abs(a))                                                                     \
    X(SquareRoot, "sqrt", 1, Rounded, std::sqrt(a))                                                                    \
    X(Sine, "sin", 1, Function, std::sin(a))                                                                           \
    X(Cosine, "cos", 1, Function, std::cos(a))                                                                         \
    X(ArcSine, "asin", 1, Function, std::asin(a))                                                                      \
    X(HyperbolicTangent, "tanh", 1, Function, std::tanh(a))                                                            \
    X(Add, "add", 2, Rounded, a + b)                                                                                   \
    X(Subtract, "subtract", 2, Rounded, a - b)                                                                         \
    X(Multiply, "multiply", 2, Rounded, a * b)                                                                         \
    X(Divide, "divide", 2, Rounded, a / b)                                                                             \
    X(Remainder, "remainder", 2, Exact, std::remainder(a, b))                                                          \
    X(CopySign, "copysign", 2, Exact, std::copysign(a, b))                                                             \
    X(Less, "less", 2, Exact, a < b ? 1 : 0)                                                                           \
    X(LessEqual, "less_equal", 2, Exact, a <= b ? 1 : 0)                                                               \
    X(Greater, "greater", 2, Exact, a > b ? 1 : 0)                                                                     \
    X(Clamp, "clamp", 3, Exact, a < b ? b : (c < a ? c : a))                                                           \
    X(Choose, "choose", 3, Exact, a != 0 ? b : c)                                                                      \
    X(ToSingle, "to_single", 1, Exact, static_cast<double>(static_cast<float>(a)))                       \
    X(ArcTangent, "atan2", 2, Function, std::atan2(a, b))                                                              \
    X(Minimum, "minimum", 2, Exact, b < a ? b : a)                                                                     \
    X(Maximum, "maximum", 2, Exact, a < b ? b : a)                                                                     \
    X(Exponential, "exp", 1, Function, std::exp(a))                                                                    \
    X(Logarithm, "log", 1, Function, std::log(a))

enum class Operation : std::uint8_t
{
#define X(name, word, count, single, code) name,
    PPOKIT_COMPUTE_OPERATIONS(X)
#undef X
};

/** @brief The number of values an operation reads. */
constexpr std::size_t ArgumentCount(Operation operation) noexcept
{
    switch (operation)
    {
#define X(name, word, count, single, code)                                                                             \
    case Operation::name:                                                                                              \
        return count;
        PPOKIT_COMPUTE_OPERATIONS(X)
#undef X
    }
    return 0;
}

/** @brief The word of an operation: part of the hash of a computation, so never changed. */
constexpr char const* OperationName(Operation operation) noexcept
{
    switch (operation)
    {
#define X(name, word, count, single, code)                                                                             \
    case Operation::name:                                                                                              \
        return word;
        PPOKIT_COMPUTE_OPERATIONS(X)
#undef X
    }
    return "";
}

namespace detail {

struct Exact final
{
};
struct Rounded final
{
};
struct Function final
{
};

} // namespace detail

/** @brief One operation in double precision. An argument the operation does not read is ignored. */
inline double ApplyDouble(Operation operation, double a, double b, double c) noexcept
{
    switch (operation)
    {
#define X(name, word, count, single, code)                                                                             \
    case Operation::name:                                                                                              \
        return code;
        PPOKIT_COMPUTE_OPERATIONS(X)
#undef X
    }
    return a;
}

/** @brief The functions of the C++ library, on `float`; only for those of the table marked Function. */
inline double ApplyFloatFunction(Operation operation, float a, float b) noexcept
{
    switch (operation)
    {
    case Operation::Sine:
        return std::sin(a);
    case Operation::Cosine:
        return std::cos(a);
    case Operation::Exponential:
        return std::exp(a);
    case Operation::Logarithm:
        return std::log(a);
    case Operation::ArcSine:
        return std::asin(a);
    case Operation::HyperbolicTangent:
        return std::tanh(a);
    case Operation::ArcTangent:
        return std::atan2(a, b);
    default:
        return a;
    }
}

/** @brief One operation in single precision, on `float` values held in `double`. */
inline double ApplySingle(Operation operation, double a, double b, double c) noexcept
{
    switch (operation)
    {
#define X(name, word, count, single, code)                                                                             \
    case Operation::name:                                                                                              \
        if constexpr (std::is_same_v<detail::single, detail::Function>)                                                \
            return ApplyFloatFunction(operation, static_cast<float>(a), static_cast<float>(b));                        \
        else if constexpr (std::is_same_v<detail::single, detail::Rounded>)                                            \
            return static_cast<double>(static_cast<float>(code));                                                      \
        else                                                                                                           \
            return code;
        PPOKIT_COMPUTE_OPERATIONS(X)
#undef X
    }
    return a;
}

inline double Apply(Operation operation, bool single, double a, double b = 0.0, double c = 0.0) noexcept
{
    return single ? ApplySingle(operation, a, b, c) : ApplyDouble(operation, a, b, c);
}

} // namespace ppokit::compute
