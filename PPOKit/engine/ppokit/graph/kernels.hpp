// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The arithmetic loops shared by every block and by Adam, in the widest vectors of the processor.
 * @details A block describes its sums; the loops that compute them are here, once. Every learner
 * (one agent, a team, any algorithm) runs them through the blocks.
 *
 * The rule that keeps every model and every run reproducible: a sum is a chain of additions in a
 * fixed order, and a vector holds *different* sums, never parts of one. No multiply and add are
 * fused. The three versions (128, 256 and 512 bits) and the plain loops of another processor then
 * give the same bits; tests/graph/kernels_tests.cpp compares each with the loops as written on paper.
 */
#pragma once

#include <cstddef>
#include <cstdint>

namespace ppokit::graph::kernels {

/** @brief The versions of the loops. */
enum class Level : std::uint8_t
{
    /** @brief Vectors every processor the program was built for has (SSE2 on x86), or plain loops. */
    Baseline,
    Avx2,
    Avx512,
};

/** @brief Filters computed together by a convolution; a multiple of the length of every vector. */
constexpr std::size_t FilterBlock = 16;

/** @brief Where a convolution reads and writes; the same for every row of a batch. */
struct ConvolutionPlan final
{
    /** @brief Offset in the padded grids of each weight of a filter, for the first output position. */
    std::uint32_t const* taps;
    std::size_t tapCount;
    /** @brief Offset each output position adds to `taps`: `lines x columns` of them. */
    std::uint32_t const* positions;
    std::size_t lines;
    std::size_t columns;
    /** @brief Forward only: write positions [first, end) in each full plane, by default the whole image. */
    std::size_t first = 0;
    std::size_t end = lines * columns;
};

/** @brief What reads one channel of the padded input: the gradient of a cell sums over it. */
struct ConvolutionReaders final
{
    /** @brief The pairs of cell `c` are `first[c] .. first[c + 1]`, for `cells` cells. */
    std::uint32_t const* first;
    /** @brief (weight within its channel, output position), in the order of the weights. */
    std::uint32_t const* pairs;
    std::size_t cells;
};

/** @brief What one Adam step reads and writes for a tensor; see AdamStage. */
struct AdamTensor final
{
    float const* gradient;
    float const* value;
    float const* first;
    float const* second;
    float* nextValue;
    float* nextFirst;
    float* nextSecond;
    std::size_t count;
};

/** @brief The numbers of an Adam step. `reciprocals` picks the arithmetic of rl_tools (core::AdamArithmetic). */
struct AdamNumbers final
{
    float beta1;
    float beta2;
    float learningRate;
    float epsilon;
    /** @brief 1 - beta^t of both moments, and their reciprocals. */
    float firstCorrection;
    float secondCorrection;
    float firstScale;
    float secondScale;
    bool reciprocals;
};

/** @brief One version of every loop. Pointers need no alignment. Reads and writes are disjoint except where noted. */
struct Table final
{
    /**
     * @brief sums[i][j] += scales[i, 0] terms[0][j] + scales[i, 1] terms[1][j] + ..., the terms in this order.
     * @param scales The factor of term `k` in result row `i` is `scales[i * resultStep + k * termStep]`.
     * @param results Rows of `sums`, each of `width` values.
     * @param terms `count` rows of `width` values.
     */
    void (*addProduct)(float const* scales, std::size_t resultStep, std::size_t termStep, std::size_t results,
        float const* terms, std::size_t count, std::size_t width, float* sums) noexcept;
    /**
     * @brief sums[o] = biases[o] + weights[o][0] input[0] + weights[o][1] input[1] + ..., for one input.
     * @param weights [outputs x inputs].
     * @param biases One start per sum; null for zeros.
     */
    void (*weightedSums)(float const* weights, float const* biases, float const* input, std::size_t inputs,
        std::size_t outputs, float* sums) noexcept;
    /**
     * @brief Output of FilterBlock filters over one row, before the activation.
     * @param weights [taps x FilterBlock], `biases` [FilterBlock].
     * @param filters Filters of the block that exist, 1 to FilterBlock: the lines written.
     * @param sums [filters x positions].
     */
    void (*convolve)(ConvolutionPlan const& plan, float const* padded, float const* weights, float const* biases,
        std::size_t filters, float* sums) noexcept;
    /**
     * @brief Adds one row to the weight gradients of a block of filters.
     * @details The sum of a weight over the row is made line by line, then added to its gradient.
     * @param delta [positions x FilterBlock]; `gradients` [taps x FilterBlock].
     */
    void (*convolutionWeights)(ConvolutionPlan const& plan, float const* padded, float const* delta,
        float* gradients) noexcept;
    /**
     * @brief Gradient of the padded input of one row: the sum over the filters, then over the
     *        weights that read a cell.
     * @param weights [filters x weights of a channel x channelStep].
     * @param channelStep The channels, rounded up to a multiple of FilterBlock.
     * @param delta [filters x positions].
     * @param gradient [channels x cells], overwritten.
     */
    void (*convolutionInputs)(ConvolutionReaders const& readers, float const* weights, std::size_t weightsPerChannel,
        std::size_t channelStep, std::size_t filters, float const* delta, std::size_t positions, std::size_t channels,
        float* gradient) noexcept;
    /**
     * @brief The next moments and values of a tensor; false when one of the numbers is not usable
     *        (an infinity, a NaN, a negative second moment). Every value is computed all the same.
     */
    bool (*adamStage)(AdamTensor const& tensor, AdamNumbers const& numbers) noexcept;
    /** @brief outputs[i] = values[i] when positive, else 0: a relu. The two pointers may be equal. */
    void (*rectify)(float const* values, std::size_t count, float* outputs) noexcept;
    /** @brief gradients[i] = outputGradients[i] * (values[i] > 0 ? 1 : 0). */
    void (*rectifyGradient)(float const* values, float const* outputGradients, std::size_t count, float* gradients) noexcept;
};

/** @brief The widest level this processor and this program have. */
Level Widest() noexcept;

/** @brief The loops of a level; null when the processor or the program lacks it. */
Table const* At(Level level) noexcept;

/**
 * @brief The loops every pass uses: those of Widest(), or of a lower level asked for with the
 *        environment variable PPOKIT_SIMD (`baseline`, `avx2`), read once.
 */
Table const& Active() noexcept;

} // namespace ppokit::graph::kernels
