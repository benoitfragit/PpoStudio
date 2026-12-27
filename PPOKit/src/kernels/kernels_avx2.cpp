// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// The loops of ppokit/graph/kernels.hpp in vectors of 256 bits (AVX2).
#include "levels.hpp"

#if PPOKIT_KERNELS_X86 && (defined(__AVX2__) || defined(_MSC_VER))

namespace ppokit::graph::kernels {
namespace {

using Vector = __m256;
constexpr std::size_t Lanes = 8;
constexpr std::size_t ResultsTogether = 4;
constexpr std::size_t VectorsTogether = 2;
constexpr std::size_t PositionsTogether = 4;

KERNEL_INLINE Vector Load(float const* from) noexcept { return _mm256_loadu_ps(from); }
KERNEL_INLINE void Store(float* to, Vector value) noexcept { _mm256_storeu_ps(to, value); }
using Part = __m256i;
KERNEL_INLINE Part PartOf(std::size_t count) noexcept
{
    return _mm256_cmpgt_epi32(_mm256_set1_epi32(static_cast<int>(count)), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
}
KERNEL_INLINE Vector LoadPart(float const* from, Part part) noexcept { return _mm256_maskload_ps(from, part); }
KERNEL_INLINE void StorePart(float* to, Vector value, Part part) noexcept { _mm256_maskstore_ps(to, part, value); }
KERNEL_INLINE Vector Splat(float value) noexcept { return _mm256_set1_ps(value); }
KERNEL_INLINE Vector Zero() noexcept { return _mm256_setzero_ps(); }
KERNEL_INLINE Vector Add(Vector left, Vector right) noexcept { return _mm256_add_ps(left, right); }
KERNEL_INLINE Vector Subtract(Vector left, Vector right) noexcept { return _mm256_sub_ps(left, right); }
KERNEL_INLINE Vector Multiply(Vector left, Vector right) noexcept { return _mm256_mul_ps(left, right); }
KERNEL_INLINE Vector Divide(Vector left, Vector right) noexcept { return _mm256_div_ps(left, right); }
KERNEL_INLINE Vector SquareRoot(Vector value) noexcept { return _mm256_sqrt_ps(value); }
/** `value` in the lanes where `test` is positive, 0 in the others. */
KERNEL_INLINE Vector WherePositive(Vector test, Vector value) noexcept
{
    return _mm256_and_ps(_mm256_cmp_ps(test, Zero(), _CMP_GT_OQ), value);
}
/** x - x is 0 for a finite x and a NaN otherwise. */
KERNEL_INLINE Vector Faults(Vector value) noexcept { return _mm256_sub_ps(value, value); }
KERNEL_INLINE bool Unusable(Vector const& first, Vector const& second, Vector const& a, Vector const& b,
    Vector const& c, Vector const& d) noexcept
{
    Vector const faults = Add(Add(Add(Faults(first), Faults(second)), Add(Faults(a), Faults(b))),
        Add(Faults(c), Faults(d)));
    return _mm256_movemask_ps(_mm256_or_ps(_mm256_cmp_ps(faults, faults, _CMP_UNORD_Q),
               _mm256_cmp_ps(second, Zero(), _CMP_LT_OQ))) != 0;
}

#include "square8.inl"
#include "kernels_body.inl"

} // namespace

Table const* detail::Avx2Table() noexcept { return &LevelTable; }

} // namespace ppokit::graph::kernels

#else

ppokit::graph::kernels::Table const* ppokit::graph::kernels::detail::Avx2Table() noexcept { return nullptr; }

#endif
