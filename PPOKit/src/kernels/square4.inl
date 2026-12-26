// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// WeightedSums on 4 outputs at a time (SSE2): 4 x 4 weights turned, then added input after input.

using SquareVector = __m128;
constexpr std::size_t SquareLanes = 4;
KERNEL_INLINE SquareVector SquareLoad(float const* from) noexcept { return _mm_loadu_ps(from); }
KERNEL_INLINE SquareVector SquareZero() noexcept { return _mm_setzero_ps(); }
KERNEL_INLINE void SquareStore(float* to, SquareVector value) noexcept { _mm_storeu_ps(to, value); }
KERNEL_INLINE SquareVector SquareAdd(SquareVector total, float const* rows, std::size_t step, float const* input) noexcept
{
    __m128 a = _mm_loadu_ps(rows);
    __m128 b = _mm_loadu_ps(rows + step);
    __m128 c = _mm_loadu_ps(rows + 2 * step);
    __m128 d = _mm_loadu_ps(rows + 3 * step);
    _MM_TRANSPOSE4_PS(a, b, c, d);
    total = _mm_add_ps(total, _mm_mul_ps(a, _mm_set1_ps(input[0])));
    total = _mm_add_ps(total, _mm_mul_ps(b, _mm_set1_ps(input[1])));
    total = _mm_add_ps(total, _mm_mul_ps(c, _mm_set1_ps(input[2])));
    return _mm_add_ps(total, _mm_mul_ps(d, _mm_set1_ps(input[3])));
}
