// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// The loops of ppokit/graph/kernels.hpp against the loops as written on paper: every level this
// processor has gives the same bits, for sizes around the length of its vectors.
#include "ppokit/graph/kernels.hpp"

#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

namespace {

namespace kernels = ppokit::graph::kernels;
int failures = 0;

void Check(bool condition, char const* loop, kernels::Level level, std::size_t a, std::size_t b, std::size_t c)
{
    if (!condition)
    {
        ++failures;
        std::cerr << loop << " differs at level " << static_cast<int>(level) << " for sizes " << a << ", " << b << ", "
                  << c << '\n';
    }
}

/** Values of very different sizes, so that another order of additions gives other bits. */
std::vector<float> Draw(std::size_t count, std::mt19937& rng)
{
    std::normal_distribution<float> normal;
    std::uniform_int_distribution<int> exponent(-12, 12);
    std::vector<float> values(count);
    for (float& value : values)
    {
        value = std::ldexp(normal(rng), exponent(rng));
    }
    return values;
}

bool Same(std::vector<float> const& left, std::vector<float> const& right)
{
    return left.size() == right.size()
        && (left.empty() || std::memcmp(left.data(), right.data(), left.size() * sizeof(float)) == 0);
}

void Products(kernels::Table const& loops, kernels::Level level, std::mt19937& rng)
{
    for (std::size_t const results : {1, 3, 4, 9})
    {
        for (std::size_t const count : {1, 5, 64, 65, 130})
        {
            for (std::size_t const width : {1, 3, 4, 7, 8, 15, 16, 17, 33, 64, 100})
            {
                std::vector<float> const scales = Draw(results * count, rng);
                std::vector<float> const terms = Draw(count * width, rng);
                std::vector<float> expected = Draw(results * width, rng);
                std::vector<float> byRows = expected;
                std::vector<float> byColumns = expected;
                std::vector<float> turned(scales.size());
                for (std::size_t i = 0; i < results; ++i)
                {
                    for (std::size_t k = 0; k < count; ++k)
                    {
                        turned[k * results + i] = scales[i * count + k];
                        for (std::size_t j = 0; j < width; ++j)
                        {
                            expected[i * width + j] += scales[i * count + k] * terms[k * width + j];
                        }
                    }
                }
                loops.addProduct(scales.data(), count, 1, results, terms.data(), count, width, byRows.data());
                loops.addProduct(turned.data(), 1, results, results, terms.data(), count, width, byColumns.data());
                Check(Same(expected, byRows) && Same(expected, byColumns), "addProduct", level, results, count, width);
            }
        }
    }
}

void Sums(kernels::Table const& loops, kernels::Level level, std::mt19937& rng)
{
    for (std::size_t const inputs : {1, 3, 4, 7, 8, 9, 16, 31})
    {
        for (std::size_t const outputs : {1, 3, 4, 7, 8, 9, 17})
        {
            std::vector<float> const weights = Draw(inputs * outputs, rng);
            std::vector<float> const biases = Draw(outputs, rng);
            std::vector<float> const input = Draw(inputs, rng);
            for (float const* const start : {biases.data(), static_cast<float const*>(nullptr)})
            {
                std::vector<float> expected(outputs);
                std::vector<float> given(outputs);
                for (std::size_t out = 0; out < outputs; ++out)
                {
                    float sum = start != nullptr ? start[out] : 0.F;
                    for (std::size_t in = 0; in < inputs; ++in)
                    {
                        sum += weights[out * inputs + in] * input[in];
                    }
                    expected[out] = sum;
                }
                loops.weightedSums(weights.data(), start, input.data(), inputs, outputs, given.data());
                Check(Same(expected, given), "weightedSums", level, inputs, outputs, start != nullptr);
            }
        }
    }
}

/** One convolution without padding, `filters` at most a block. */
void Convolutions(kernels::Table const& loops, kernels::Level level, std::mt19937& rng)
{
    constexpr std::size_t Block = kernels::FilterBlock;
    for (std::size_t const channels : {1, 3, 4, 5, 9, 16, 17, 40, 70})
    {
        for (std::size_t const stride : {1, 2, 4})
        {
            for (std::size_t const filters : {1, 4, 6, 8, 9, 15, 16})
            {
                std::size_t const height = 7;
                std::size_t const width = 9;
                std::size_t const kernel = 3;
                std::size_t const cells = height * width;
                std::size_t const lines = (height - kernel) / stride + 1;
                std::size_t const columns = (width - kernel) / stride + 1;
                std::size_t const area = lines * columns;
                std::size_t const taps = kernel * kernel;
                std::size_t const step = (channels + Block - 1) / Block * Block;
                std::vector<std::uint32_t> offsets;
                std::vector<std::uint32_t> positions;
                for (std::size_t tap = 0; tap < channels * taps; ++tap)
                {
                    offsets.push_back(static_cast<std::uint32_t>(
                        tap / taps * cells + tap % taps / kernel * width + tap % kernel));
                }
                for (std::size_t position = 0; position < area; ++position)
                {
                    positions.push_back(static_cast<std::uint32_t>(
                        position / columns * stride * width + position % columns * stride));
                }
                std::vector<std::uint32_t> first{0};
                std::vector<std::uint32_t> pairs;
                for (std::size_t cell = 0; cell < cells; ++cell)
                {
                    for (std::size_t tap = 0; tap < taps; ++tap)
                    {
                        for (std::size_t position = 0; position < area; ++position)
                        {
                            if (positions[position] + offsets[tap] == cell)
                            {
                                pairs.push_back(static_cast<std::uint32_t>(tap));
                                pairs.push_back(static_cast<std::uint32_t>(position));
                            }
                        }
                    }
                    first.push_back(static_cast<std::uint32_t>(pairs.size() / 2));
                }
                std::vector<float> const input = Draw(channels * cells, rng);
                std::vector<float> const weights = Draw(channels * taps * Block, rng);
                std::vector<float> const biases = Draw(Block, rng);
                std::vector<float> const delta = Draw(area * Block, rng);
                std::vector<float> sums(filters * area);
                std::vector<float> expectedSums = sums;
                std::vector<float> gradients = Draw(weights.size(), rng);
                std::vector<float> expectedGradients = gradients;
                std::vector<float> channelWeights(filters * taps * step);
                std::vector<float> filterDelta(filters * area);
                std::vector<float> inputs(channels * cells);
                std::vector<float> expectedInputs(channels * cells);
                for (std::size_t filter = 0; filter < Block; ++filter)
                {
                    for (std::size_t position = 0; position < area && filter < filters; ++position)
                    {
                        float sum = biases[filter];
                        for (std::size_t tap = 0; tap < offsets.size(); ++tap)
                        {
                            sum += weights[tap * Block + filter] * input[positions[position] + offsets[tap]];
                        }
                        expectedSums[filter * area + position] = sum;
                        filterDelta[filter * area + position] = delta[position * Block + filter];
                    }
                    for (std::size_t tap = 0; tap < offsets.size(); ++tap)
                    {
                        float total = 0.F;
                        for (std::size_t line = 0; line < lines; ++line)
                        {
                            float sum = 0.F;
                            for (std::size_t column = 0; column < columns; ++column)
                            {
                                std::size_t const position = line * columns + column;
                                sum += delta[position * Block + filter] * input[positions[position] + offsets[tap]];
                            }
                            total += sum;
                        }
                        expectedGradients[tap * Block + filter] += total;
                        if (filter < filters)
                        {
                            channelWeights[(filter * taps + tap % taps) * step + tap / taps]
                                = weights[tap * Block + filter];
                        }
                    }
                    for (std::size_t tap = 0; tap < offsets.size() && filter < filters; ++tap)
                    {
                        for (std::size_t position = 0; position < area; ++position)
                        {
                            expectedInputs[positions[position] + offsets[tap]]
                                += weights[tap * Block + filter] * delta[position * Block + filter];
                        }
                    }
                }
                kernels::ConvolutionPlan const plan{
                    offsets.data(), offsets.size(), positions.data(), lines, columns};
                loops.convolve(plan, input.data(), weights.data(), biases.data(), filters, sums.data());
                Check(Same(expectedSums, sums), "convolve", level, channels, stride, filters);
                loops.convolutionWeights(plan, input.data(), delta.data(), gradients.data());
                Check(Same(expectedGradients, gradients), "convolutionWeights", level, channels, stride, filters);
                loops.convolutionInputs({first.data(), pairs.data(), cells}, channelWeights.data(), taps, step,
                    filters, filterDelta.data(), area, channels, inputs.data());
                Check(Same(expectedInputs, inputs), "convolutionInputs", level, channels, stride, filters);
            }
        }
    }
}

void Adam(kernels::Table const& loops, kernels::Level level, std::mt19937& rng)
{
    for (int const variant : {0, 1, 2, 3})
    {
        bool const reciprocals = variant % 2 != 0;
        // Without epsilon, the lanes beyond the end would compute 0 / 0.
        float const epsilon = variant < 2 ? 1e-5F : 0.F;
        kernels::AdamNumbers const numbers{
            0.9F, 0.999F, 3e-4F, epsilon, 0.19F, 0.002F, 1.F / 0.19F, 1.F / 0.002F, reciprocals};
        for (std::size_t const count : {1, 3, 4, 8, 15, 16, 17, 50})
        {
            std::vector<float> const gradient = Draw(count, rng);
            std::vector<float> const value = Draw(count, rng);
            std::vector<float> const first = Draw(count, rng);
            std::vector<float> second = Draw(count, rng);
            std::vector<float> expected[3] = {value, first, second};
            for (std::size_t at = 0; at < count; ++at)
            {
                second[at] = std::fabs(second[at]);
                float const m = numbers.beta1 * first[at] + (1.F - numbers.beta1) * gradient[at];
                float const v = numbers.beta2 * second[at] + (1.F - numbers.beta2) * gradient[at] * gradient[at];
                float const update = reciprocals
                    ? numbers.learningRate * numbers.firstScale * m
                        / (std::sqrt(v * numbers.secondScale) + numbers.epsilon)
                    : numbers.learningRate * (m / numbers.firstCorrection)
                        / (std::sqrt(v / numbers.secondCorrection) + numbers.epsilon);
                expected[0][at] = value[at] - update;
                expected[1][at] = m;
                expected[2][at] = v;
            }
            std::vector<float> next[3] = {value, value, value};
            auto const step = [&](std::vector<float> const& slope, std::vector<float> const& square) {
                return loops.adamStage({slope.data(), value.data(), first.data(), square.data(), next[0].data(),
                                           next[1].data(), next[2].data(), count},
                    numbers);
            };
            bool const usable = step(gradient, second);
            Check(usable && Same(expected[0], next[0]) && Same(expected[1], next[1]) && Same(expected[2], next[2]),
                "adamStage", level, count, reciprocals, 0);
            // One bad number anywhere is reported, the last ones included.
            for (std::size_t at = 0; at < count; ++at)
            {
                for (float const bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                         -std::numeric_limits<float>::infinity(), 1e30F})
                {
                    std::vector<float> broken = gradient;
                    broken[at] = bad;
                    Check(!step(broken, second), "adamStage (bad gradient)", level, count, at, 0);
                }
                std::vector<float> negative = second;
                negative[at] = -1e9F;
                std::vector<float> const still(count, 0.F);
                Check(!step(still, negative), "adamStage (negative moment)", level, count, at, 0);
            }
        }
    }
}

void Rectifiers(kernels::Table const& loops, kernels::Level level, std::mt19937& rng)
{
    float const infinity = std::numeric_limits<float>::infinity();
    for (std::size_t const count : {1, 3, 4, 8, 15, 16, 17, 50})
    {
        std::vector<float> values = Draw(count, rng);
        std::vector<float> slopes = Draw(count, rng);
        std::vector<float> const special{0.F, -0.F, infinity, -infinity, std::numeric_limits<float>::denorm_min()};
        for (std::size_t at = 0; at < std::min(count, special.size()); ++at) values[at] = special[at];
        slopes.back() = -infinity;
        std::vector<float> outputs(count);
        std::vector<float> gradients(count);
        std::vector<float> expectedOutputs(count);
        std::vector<float> expectedGradients(count);
        for (std::size_t at = 0; at < count; ++at)
        {
            expectedOutputs[at] = values[at] > 0.F ? values[at] : 0.F;
            expectedGradients[at] = slopes[at] * (values[at] > 0.F ? 1.F : 0.F);
        }
        loops.rectify(values.data(), count, outputs.data());
        loops.rectifyGradient(values.data(), slopes.data(), count, gradients.data());
        Check(Same(expectedOutputs, outputs), "rectify", level, count, 0, 0);
        // An infinite gradient times 0 is a NaN: the update it stops is the same.
        Check(Same(expectedGradients, gradients), "rectifyGradient", level, count, 0, 0);
        float const undefined = std::numeric_limits<float>::quiet_NaN();
        loops.rectify(&undefined, 1, outputs.data());
        Check(outputs[0] == 0.F && !std::signbit(outputs[0]), "rectify (not a number)", level, 1, 0, 0);
    }
}

} // namespace

int main()
{
    int levels = 0;
    for (kernels::Level const level : {kernels::Level::Baseline, kernels::Level::Avx2, kernels::Level::Avx512})
    {
        kernels::Table const* const loops = kernels::At(level);
        if (loops == nullptr)
        {
            continue;
        }
        ++levels;
        std::mt19937 rng(7);
        Products(*loops, level, rng);
        Sums(*loops, level, rng);
        Convolutions(*loops, level, rng);
        Adam(*loops, level, rng);
        Rectifiers(*loops, level, rng);
    }
    std::cout << levels << " level(s) compared, " << failures << " failure(s)\n";
    return failures == 0 && kernels::At(kernels::Widest()) != nullptr ? 0 : 1;
}
