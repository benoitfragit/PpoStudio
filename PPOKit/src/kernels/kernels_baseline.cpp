// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// The loops of ppokit/graph/kernels.hpp in vectors every x86 processor of this program has (SSE2),
// or as plain loops of four values on another processor, which a compiler turns into its own vectors.
#include "levels.hpp"

#include <cmath>

namespace ppokit::graph::kernels {
namespace {

constexpr std::size_t Lanes = 4;
constexpr std::size_t VectorsTogether = 2;

#if PPOKIT_KERNELS_X86

using Vector = __m128;
constexpr std::size_t ResultsTogether = 4;
constexpr std::size_t PositionsTogether = 2;

KERNEL_INLINE Vector Load(float const* from) noexcept { return _mm_loadu_ps(from); }
KERNEL_INLINE void Store(float* to, Vector value) noexcept { _mm_storeu_ps(to, value); }
using Part = std::size_t;
KERNEL_INLINE Part PartOf(std::size_t count) noexcept { return count; }
KERNEL_INLINE Vector LoadPart(float const* from, Part part) noexcept
{
    if (part == 1)
    {
        return _mm_load_ss(from);
    }
    __m128 const two = _mm_loadl_pi(_mm_setzero_ps(), reinterpret_cast<__m64 const*>(from));
    return part == 2 ? two : _mm_movelh_ps(two, _mm_load_ss(from + 2));
}
KERNEL_INLINE void StorePart(float* to, Vector value, Part part) noexcept
{
    float values[Lanes];
    _mm_storeu_ps(values, value);
    for (std::size_t lane = 0; lane < part; ++lane)
    {
        to[lane] = values[lane];
    }
}
KERNEL_INLINE Vector Splat(float value) noexcept { return _mm_set1_ps(value); }
KERNEL_INLINE Vector Zero() noexcept { return _mm_setzero_ps(); }
KERNEL_INLINE Vector Add(Vector left, Vector right) noexcept { return _mm_add_ps(left, right); }
KERNEL_INLINE Vector Subtract(Vector left, Vector right) noexcept { return _mm_sub_ps(left, right); }
KERNEL_INLINE Vector Multiply(Vector left, Vector right) noexcept { return _mm_mul_ps(left, right); }
KERNEL_INLINE Vector Divide(Vector left, Vector right) noexcept { return _mm_div_ps(left, right); }
KERNEL_INLINE Vector SquareRoot(Vector value) noexcept { return _mm_sqrt_ps(value); }
/** `value` in the lanes where `test` is positive, 0 in the others. */
KERNEL_INLINE Vector WherePositive(Vector test, Vector value) noexcept
{
    return _mm_and_ps(_mm_cmpgt_ps(test, Zero()), value);
}
/** x - x is 0 for a finite x and a NaN otherwise. */
KERNEL_INLINE Vector Faults(Vector value) noexcept { return _mm_sub_ps(value, value); }
KERNEL_INLINE bool Unusable(Vector const& first, Vector const& second, Vector const& a, Vector const& b,
    Vector const& c, Vector const& d) noexcept
{
    Vector const faults = Add(Add(Add(Faults(first), Faults(second)), Add(Faults(a), Faults(b))),
        Add(Faults(c), Faults(d)));
    return _mm_movemask_ps(_mm_or_ps(_mm_cmpunord_ps(faults, faults), _mm_cmplt_ps(second, Zero()))) != 0;
}

#include "square4.inl"

#else

struct Vector final
{
    float at[Lanes];
};
constexpr std::size_t ResultsTogether = 4;
constexpr std::size_t PositionsTogether = 2;

template<typename Of>
KERNEL_INLINE Vector Each(Of const& of) noexcept
{
    Vector result;
    for (std::size_t lane = 0; lane < Lanes; ++lane)
    {
        result.at[lane] = of(lane);
    }
    return result;
}

KERNEL_INLINE Vector Load(float const* from) noexcept { return Each([=](std::size_t lane) { return from[lane]; }); }
KERNEL_INLINE void Store(float* to, Vector const& value) noexcept
{
    for (std::size_t lane = 0; lane < Lanes; ++lane)
    {
        to[lane] = value.at[lane];
    }
}
using Part = std::size_t;
KERNEL_INLINE Part PartOf(std::size_t count) noexcept { return count; }
KERNEL_INLINE Vector LoadPart(float const* from, Part part) noexcept
{
    return Each([=](std::size_t lane) { return lane < part ? from[lane] : 0.F; });
}
KERNEL_INLINE void StorePart(float* to, Vector const& value, Part part) noexcept
{
    for (std::size_t lane = 0; lane < part; ++lane)
    {
        to[lane] = value.at[lane];
    }
}
KERNEL_INLINE Vector Splat(float value) noexcept { return Each([=](std::size_t) { return value; }); }
KERNEL_INLINE Vector Zero() noexcept { return Splat(0.F); }
KERNEL_INLINE Vector Add(Vector const& left, Vector const& right) noexcept
{
    return Each([&](std::size_t lane) { return left.at[lane] + right.at[lane]; });
}
KERNEL_INLINE Vector Subtract(Vector const& left, Vector const& right) noexcept
{
    return Each([&](std::size_t lane) { return left.at[lane] - right.at[lane]; });
}
KERNEL_INLINE Vector Multiply(Vector const& left, Vector const& right) noexcept
{
    return Each([&](std::size_t lane) { return left.at[lane] * right.at[lane]; });
}
KERNEL_INLINE Vector Divide(Vector const& left, Vector const& right) noexcept
{
    return Each([&](std::size_t lane) { return left.at[lane] / right.at[lane]; });
}
KERNEL_INLINE Vector SquareRoot(Vector const& value) noexcept
{
    return Each([&](std::size_t lane) { return std::sqrt(value.at[lane]); });
}
KERNEL_INLINE Vector WherePositive(Vector const& test, Vector const& value) noexcept
{
    return Each([&](std::size_t lane) { return test.at[lane] > 0.F ? value.at[lane] : 0.F; });
}
KERNEL_INLINE bool Unusable(Vector const& first, Vector const& second, Vector const& a, Vector const& b,
    Vector const& c, Vector const& d) noexcept
{
    int faults = 0;
    for (std::size_t lane = 0; lane < Lanes; ++lane)
    {
        Vector const* const all[]{&first, &second, &a, &b, &c, &d};
        for (Vector const* const vector : all)
        {
            faults |= std::isfinite(vector->at[lane]) ? 0 : 1;
        }
        faults |= second.at[lane] < 0.F ? 1 : 0;
    }
    return faults != 0;
}

using SquareVector = Vector;
constexpr std::size_t SquareLanes = Lanes;
KERNEL_INLINE SquareVector SquareLoad(float const* from) noexcept { return Load(from); }
KERNEL_INLINE SquareVector SquareZero() noexcept { return Zero(); }
KERNEL_INLINE void SquareStore(float* to, SquareVector const& value) noexcept { Store(to, value); }
KERNEL_INLINE SquareVector SquareAdd(SquareVector total, float const* rows, std::size_t step,
    float const* input) noexcept
{
    for (std::size_t in = 0; in < SquareLanes; ++in)
    {
        for (std::size_t lane = 0; lane < SquareLanes; ++lane)
        {
            total.at[lane] += rows[lane * step + in] * input[in];
        }
    }
    return total;
}

#endif

#include "kernels_body.inl"

} // namespace

Table const* detail::BaselineTable() noexcept { return &LevelTable; }

} // namespace ppokit::graph::kernels
