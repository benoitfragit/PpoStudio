// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// The loops of ppokit/graph/kernels.hpp in vectors of 512 bits (AVX-512F).
#include "levels.hpp"

#if PPOKIT_KERNELS_X86 && (defined(__AVX512F__) || defined(_MSC_VER))

namespace ppokit::graph::kernels {
namespace {

using Vector = __m512;
constexpr std::size_t Lanes = 16;
constexpr std::size_t ResultsTogether = 4;
constexpr std::size_t VectorsTogether = 4;
constexpr std::size_t PositionsTogether = 8;

KERNEL_INLINE Vector Load(float const* from) noexcept { return _mm512_loadu_ps(from); }
KERNEL_INLINE void Store(float* to, Vector value) noexcept { _mm512_storeu_ps(to, value); }
using Part = __mmask16;
KERNEL_INLINE Part PartOf(std::size_t count) noexcept { return static_cast<Part>((1U << count) - 1U); }
KERNEL_INLINE Vector LoadPart(float const* from, Part part) noexcept { return _mm512_maskz_loadu_ps(part, from); }
KERNEL_INLINE void StorePart(float* to, Vector value, Part part) noexcept { _mm512_mask_storeu_ps(to, part, value); }
KERNEL_INLINE Vector Splat(float value) noexcept { return _mm512_set1_ps(value); }
KERNEL_INLINE Vector Zero() noexcept { return _mm512_setzero_ps(); }
KERNEL_INLINE Vector Add(Vector left, Vector right) noexcept { return _mm512_add_ps(left, right); }
KERNEL_INLINE Vector Subtract(Vector left, Vector right) noexcept { return _mm512_sub_ps(left, right); }
KERNEL_INLINE Vector Multiply(Vector left, Vector right) noexcept { return _mm512_mul_ps(left, right); }
KERNEL_INLINE Vector Divide(Vector left, Vector right) noexcept { return _mm512_div_ps(left, right); }
KERNEL_INLINE Vector SquareRoot(Vector value) noexcept { return _mm512_sqrt_ps(value); }
/** `value` in the lanes where `test` is positive, 0 in the others. */
KERNEL_INLINE Vector WherePositive(Vector test, Vector value) noexcept
{
    return _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(test, Zero(), _CMP_GT_OQ), value);
}
/** x - x is 0 for a finite x and a NaN otherwise. */
KERNEL_INLINE Vector Faults(Vector value) noexcept { return _mm512_sub_ps(value, value); }
KERNEL_INLINE bool Unusable(Vector const& first, Vector const& second, Vector const& a, Vector const& b,
    Vector const& c, Vector const& d) noexcept
{
    Vector const faults = Add(Add(Add(Faults(first), Faults(second)), Add(Faults(a), Faults(b))),
        Add(Faults(c), Faults(d)));
    return (_mm512_cmp_ps_mask(faults, faults, _CMP_UNORD_Q) | _mm512_cmp_ps_mask(second, Zero(), _CMP_LT_OQ)) != 0;
}

#include "square8.inl"
#include "kernels_body.inl"

} // namespace

Table const* detail::Avx512Table() noexcept { return &LevelTable; }

} // namespace ppokit::graph::kernels

#else

ppokit::graph::kernels::Table const* ppokit::graph::kernels::detail::Avx512Table() noexcept { return nullptr; }

#endif
