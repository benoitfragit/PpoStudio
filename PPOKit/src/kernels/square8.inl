// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// WeightedSums on 8 outputs at a time (AVX): 8 x 8 weights turned, then added input after input.

using SquareVector = __m256;
constexpr std::size_t SquareLanes = 8;
KERNEL_INLINE SquareVector SquareLoad(float const* from) noexcept { return _mm256_loadu_ps(from); }
KERNEL_INLINE SquareVector SquareZero() noexcept { return _mm256_setzero_ps(); }
KERNEL_INLINE void SquareStore(float* to, SquareVector value) noexcept { _mm256_storeu_ps(to, value); }
KERNEL_INLINE SquareVector SquareAdd(SquareVector total, float const* rows, std::size_t step, float const* input) noexcept
{
    // Rows 0 to 3 in the low halves, 4 to 7 in the high ones: then two 4 x 4 turns side by side.
    for (std::size_t half = 0; half < 8; half += 4)
    {
        __m256 turned[4];
        for (std::size_t row = 0; row < 4; ++row)
        {
            turned[row] = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(rows + row * step + half)),
                _mm_loadu_ps(rows + (row + 4) * step + half), 1);
        }
        __m256 const low01 = _mm256_unpacklo_ps(turned[0], turned[1]);
        __m256 const high01 = _mm256_unpackhi_ps(turned[0], turned[1]);
        __m256 const low23 = _mm256_unpacklo_ps(turned[2], turned[3]);
        __m256 const high23 = _mm256_unpackhi_ps(turned[2], turned[3]);
        __m256 const a = _mm256_shuffle_ps(low01, low23, 0x44);
        __m256 const b = _mm256_shuffle_ps(low01, low23, 0xEE);
        __m256 const c = _mm256_shuffle_ps(high01, high23, 0x44);
        __m256 const d = _mm256_shuffle_ps(high01, high23, 0xEE);
        total = _mm256_add_ps(total, _mm256_mul_ps(a, _mm256_set1_ps(input[half])));
        total = _mm256_add_ps(total, _mm256_mul_ps(b, _mm256_set1_ps(input[half + 1])));
        total = _mm256_add_ps(total, _mm256_mul_ps(c, _mm256_set1_ps(input[half + 2])));
        total = _mm256_add_ps(total, _mm256_mul_ps(d, _mm256_set1_ps(input[half + 3])));
    }
    return total;
}
