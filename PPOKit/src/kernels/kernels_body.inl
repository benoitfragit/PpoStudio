// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// The loops of ppokit/graph/kernels.hpp, written once for vectors of any length. A file of a level
// includes it inside an anonymous namespace, after defining what differs between processors:
//   Vector, Lanes            a vector of floats and its length (a divisor of FilterBlock)
//   Load Store Splat Zero Add Multiply Subtract Divide SquareRoot
//   Unusable(m, v, a, b, c, d)  true when a number of an Adam step cannot be used
//   Part PartOf LoadPart StorePart   the first values of a vector; the others are read as zeros, not written
//   ResultsTogether          rows of a product computed together
//   VectorsTogether          vectors of a product computed together
//   PositionsTogether        output positions of a convolution computed together
// Nothing of the standard library is used here: these files are compiled for processors that not
// every machine has, and an inline function shared with the rest of the program must not come from them.

constexpr std::size_t VectorsPerBlock = FilterBlock / Lanes;

/** A number known at compile time, given to the body of ForEach. */
template<std::size_t Value>
struct Number final
{
    KERNEL_INLINE_CONSTEXPR operator std::size_t() const noexcept { return Value; }
};

/**
 * body(Number<0>), body(Number<1>)... for Count of them, written out without a loop: the arrays of
 * accumulators it indexes then stay in registers, which a loop over them would keep in memory.
 */
template<std::size_t Count>
struct ForEach final
{
    template<typename Body>
    KERNEL_INLINE_MEMBER void Do(Body const& body) noexcept
    {
        ForEach<Count - 1>::Do(body);
        body(Number<Count - 1>{});
    }
};
template<>
struct ForEach<0> final
{
    template<typename Body>
    KERNEL_INLINE_MEMBER void Do(Body const&) noexcept
    {
    }
};

// --- Products ----------------------------------------------------------------

/** Terms read before the next columns: what they cover stays in the cache. */
constexpr std::size_t TermsPerTile = 64;

/** `Results` rows of sums over `Vectors` vectors of columns. The accumulators stay in registers. */
template<std::size_t Results, std::size_t Vectors>
KERNEL_INLINE void ProductTile(float const* scales, std::size_t resultStep, std::size_t termStep, float const* terms,
    std::size_t count, std::size_t width, float* sums) noexcept
{
    Vector totals[Results][Vectors];
    ForEach<Results>::Do([&](auto result) KERNEL_INLINE_LAMBDA {
        ForEach<Vectors>::Do([&](auto vector) KERNEL_INLINE_LAMBDA {
            totals[result][vector] = Load(sums + result * width + vector * Lanes);
        });
    });
    for (std::size_t term = 0; term < count; ++term)
    {
        Vector values[Vectors];
        ForEach<Vectors>::Do([&](auto vector) KERNEL_INLINE_LAMBDA {
            values[vector] = Load(terms + term * width + vector * Lanes);
        });
        ForEach<Results>::Do([&](auto result) KERNEL_INLINE_LAMBDA {
            Vector const scale = Splat(scales[result * resultStep + term * termStep]);
            ForEach<Vectors>::Do([&](auto vector) KERNEL_INLINE_LAMBDA {
                totals[result][vector] = Add(totals[result][vector], Multiply(values[vector], scale));
            });
        });
    }
    ForEach<Results>::Do([&](auto result) KERNEL_INLINE_LAMBDA {
        ForEach<Vectors>::Do([&](auto vector) KERNEL_INLINE_LAMBDA {
            Store(sums + result * width + vector * Lanes, totals[result][vector]);
        });
    });
}

/** ProductTile on the last columns, fewer than a vector. */
template<std::size_t Results>
KERNEL_INLINE void ProductEdge(float const* scales, std::size_t resultStep, std::size_t termStep, float const* terms,
    std::size_t count, std::size_t width, float* sums, std::size_t columns) noexcept
{
    Part const part = PartOf(columns);
    Vector totals[Results];
    ForEach<Results>::Do([&](auto result) KERNEL_INLINE_LAMBDA {
        totals[result] = LoadPart(sums + result * width, part);
    });
    for (std::size_t term = 0; term < count; ++term)
    {
        Vector const values = LoadPart(terms + term * width, part);
        ForEach<Results>::Do([&](auto result) KERNEL_INLINE_LAMBDA {
            totals[result]
                = Add(totals[result], Multiply(values, Splat(scales[result * resultStep + term * termStep])));
        });
    }
    ForEach<Results>::Do([&](auto result) KERNEL_INLINE_LAMBDA {
        StorePart(sums + result * width, totals[result], part);
    });
}

/** Every column of `Results` rows of sums, over one tile of terms. */
template<std::size_t Results>
KERNEL_INLINE void ProductRows(float const* scales, std::size_t resultStep, std::size_t termStep, float const* terms,
    std::size_t count, std::size_t width, float* sums) noexcept
{
    std::size_t at = 0;
    for (; at + VectorsTogether * Lanes <= width; at += VectorsTogether * Lanes)
    {
        ProductTile<Results, VectorsTogether>(scales, resultStep, termStep, terms + at, count, width, sums + at);
    }
    for (; at + Lanes <= width; at += Lanes)
    {
        ProductTile<Results, 1>(scales, resultStep, termStep, terms + at, count, width, sums + at);
    }
    if (at < width)
    {
        ProductEdge<Results>(scales, resultStep, termStep, terms + at, count, width, sums + at, width - at);
    }
}

void AddProduct(float const* scales, std::size_t resultStep, std::size_t termStep, std::size_t results,
    float const* terms, std::size_t count, std::size_t width, float* sums) noexcept
{
    for (std::size_t start = 0; start < count; start += TermsPerTile)
    {
        std::size_t const tile = count - start < TermsPerTile ? count - start : TermsPerTile;
        float const* const tileScales = scales + start * termStep;
        float const* const tileTerms = terms + start * width;
        std::size_t result = 0;
        for (; result + ResultsTogether <= results; result += ResultsTogether)
        {
            ProductRows<ResultsTogether>(tileScales + result * resultStep, resultStep, termStep, tileTerms, tile,
                width, sums + result * width);
        }
        for (; result < results; ++result)
        {
            ProductRows<1>(tileScales + result * resultStep, resultStep, termStep, tileTerms, tile, width,
                sums + result * width);
        }
    }
}

// --- One row: the sums of several outputs advance together -------------------

void WeightedSums(float const* weights, float const* biases, float const* input, std::size_t inputs,
    std::size_t outputs, float* sums) noexcept
{
    std::size_t out = 0;
    for (; out + SquareLanes <= outputs; out += SquareLanes)
    {
        float const* const rows = weights + out * inputs;
        SquareVector total = biases != nullptr ? SquareLoad(biases + out) : SquareZero();
        std::size_t in = 0;
        for (; in + SquareLanes <= inputs; in += SquareLanes)
        {
            total = SquareAdd(total, rows + in, inputs, input + in);
        }
        SquareStore(sums + out, total);
        for (; in < inputs; ++in)
        {
            for (std::size_t lane = 0; lane < SquareLanes; ++lane)
            {
                sums[out + lane] += rows[lane * inputs + in] * input[in];
            }
        }
    }
    for (; out < outputs; ++out)
    {
        float total = biases != nullptr ? biases[out] : 0.F;
        for (std::size_t in = 0; in < inputs; ++in)
        {
            total += weights[out * inputs + in] * input[in];
        }
        sums[out] = total;
    }
}

// --- Convolutions ------------------------------------------------------------

/** `Positions` output positions of a block of filters, from `at`. */
template<std::size_t Positions, std::size_t Vectors = VectorsPerBlock>
KERNEL_INLINE void ConvolvePositions(ConvolutionPlan const& plan, float const* padded, float const* weights,
    float const* biases, std::size_t filters, std::size_t at, float* sums) noexcept
{
    float const* sources[Positions];
    Vector totals[Positions][Vectors];
    ForEach<Positions>::Do([&](auto position) KERNEL_INLINE_LAMBDA {
        sources[position] = padded + plan.positions[at + position];
        ForEach<Vectors>::Do([&](auto vector) KERNEL_INLINE_LAMBDA {
            totals[position][vector] = Load(biases + vector * Lanes);
        });
    });
    for (std::size_t tap = 0; tap < plan.tapCount; ++tap)
    {
        std::uint32_t const offset = plan.taps[tap];
        Vector values[Vectors];
        ForEach<Vectors>::Do([&](auto vector) KERNEL_INLINE_LAMBDA {
            values[vector] = Load(weights + tap * FilterBlock + vector * Lanes);
        });
        ForEach<Positions>::Do([&](auto position) KERNEL_INLINE_LAMBDA {
            Vector const source = Splat(sources[position][offset]);
            ForEach<Vectors>::Do([&](auto vector) KERNEL_INLINE_LAMBDA {
                totals[position][vector] = Add(totals[position][vector], Multiply(values[vector], source));
            });
        });
    }
    std::size_t const area = plan.lines * plan.columns;
    // The accumulators run across filters. Each output plane runs across positions instead.
    float values[Positions][Vectors * Lanes];
    ForEach<Positions>::Do([&](auto position) KERNEL_INLINE_LAMBDA {
        ForEach<Vectors>::Do([&](auto vector) KERNEL_INLINE_LAMBDA {
            Store(values[position] + vector * Lanes, totals[position][vector]);
        });
    });
    std::size_t filter = 0;
#if PPOKIT_KERNELS_X86
    // Four consecutive positions per store. A tile may cross a line of the output grid.
    if constexpr (Positions % 4 == 0)
    {
        for (; filter + 4 <= filters; filter += 4)
        {
            ForEach<Positions / 4>::Do([&](auto group) KERNEL_INLINE_LAMBDA {
                __m128 a = _mm_loadu_ps(values[group * 4] + filter);
                __m128 b = _mm_loadu_ps(values[group * 4 + 1] + filter);
                __m128 c = _mm_loadu_ps(values[group * 4 + 2] + filter);
                __m128 d = _mm_loadu_ps(values[group * 4 + 3] + filter);
                _MM_TRANSPOSE4_PS(a, b, c, d);
                float* const out = sums + filter * area + at + group * 4;
                _mm_storeu_ps(out, a);
                _mm_storeu_ps(out + area, b);
                _mm_storeu_ps(out + 2 * area, c);
                _mm_storeu_ps(out + 3 * area, d);
            });
        }
    }
#endif
    for (; filter < filters; ++filter)
    {
        ForEach<Positions>::Do([&](auto position) KERNEL_INLINE_LAMBDA {
            sums[filter * area + at + position] = values[position][filter];
        });
    }
}

void Convolve(ConvolutionPlan const& plan, float const* padded, float const* weights, float const* biases,
    std::size_t filters, float* sums) noexcept
{
    std::size_t const area = plan.lines * plan.columns;
    std::size_t at = 0;
    // On a half-full block, double the positions for the same number of accumulators.
    // The tap pitch stays FilterBlock. The ordinary tiles below handle any positions left.
    if constexpr (VectorsPerBlock >= 2)
    {
        if (filters <= FilterBlock / 2)
        {
            constexpr std::size_t Positions = 2 * PositionsTogether;
            for (; at + Positions <= area; at += Positions)
            {
                ConvolvePositions<Positions, VectorsPerBlock / 2>(
                    plan, padded, weights, biases, filters, at, sums);
            }
        }
    }
    for (; at + PositionsTogether <= area; at += PositionsTogether)
    {
        ConvolvePositions<PositionsTogether>(plan, padded, weights, biases, filters, at, sums);
    }
    for (; at < area; ++at)
    {
        ConvolvePositions<1>(plan, padded, weights, biases, filters, at, sums);
    }
}

/** The gradients of `Taps` weights of a block of filters, from `tap`. */
template<std::size_t Taps>
KERNEL_INLINE void ConvolutionTaps(ConvolutionPlan const& plan, float const* padded, float const* delta,
    std::size_t tap, float* gradients) noexcept
{
    Vector totals[Taps][VectorsPerBlock];
    ForEach<Taps>::Do([&](auto one) KERNEL_INLINE_LAMBDA {
        ForEach<VectorsPerBlock>::Do([&](auto vector) KERNEL_INLINE_LAMBDA {
            totals[one][vector] = Zero();
        });
    });
    for (std::size_t line = 0; line < plan.lines; ++line)
    {
        Vector lineTotals[Taps][VectorsPerBlock];
        ForEach<Taps>::Do([&](auto one) KERNEL_INLINE_LAMBDA {
            ForEach<VectorsPerBlock>::Do([&](auto vector) KERNEL_INLINE_LAMBDA {
                lineTotals[one][vector] = Zero();
            });
        });
        for (std::size_t column = 0; column < plan.columns; ++column)
        {
            std::size_t const position = line * plan.columns + column;
            float const* const source = padded + plan.positions[position];
            Vector values[VectorsPerBlock];
            ForEach<VectorsPerBlock>::Do([&](auto vector) KERNEL_INLINE_LAMBDA {
                values[vector] = Load(delta + position * FilterBlock + vector * Lanes);
            });
            ForEach<Taps>::Do([&](auto one) KERNEL_INLINE_LAMBDA {
                Vector const scale = Splat(source[plan.taps[tap + one]]);
                ForEach<VectorsPerBlock>::Do([&](auto vector) KERNEL_INLINE_LAMBDA {
                    lineTotals[one][vector] = Add(lineTotals[one][vector], Multiply(values[vector], scale));
                });
            });
        }
        ForEach<Taps>::Do([&](auto one) KERNEL_INLINE_LAMBDA {
            ForEach<VectorsPerBlock>::Do([&](auto vector) KERNEL_INLINE_LAMBDA {
                totals[one][vector] = Add(totals[one][vector], lineTotals[one][vector]);
            });
        });
    }
    ForEach<Taps>::Do([&](auto one) KERNEL_INLINE_LAMBDA {
        ForEach<VectorsPerBlock>::Do([&](auto vector) KERNEL_INLINE_LAMBDA {
            float* const target = gradients + (tap + one) * FilterBlock + vector * Lanes;
            Store(target, Add(Load(target), totals[one][vector]));
        });
    });
}

void ConvolutionWeights(ConvolutionPlan const& plan, float const* padded, float const* delta,
    float* gradients) noexcept
{
    std::size_t tap = 0;
    for (; tap + PositionsTogether <= plan.tapCount; tap += PositionsTogether)
    {
        ConvolutionTaps<PositionsTogether>(plan, padded, delta, tap, gradients);
    }
    for (; tap < plan.tapCount; ++tap)
    {
        ConvolutionTaps<1>(plan, padded, delta, tap, gradients);
    }
}

/** `Vectors` vectors of channels: every cell of the padded input. */
template<std::size_t Vectors>
KERNEL_INLINE void ConvolutionChannels(ConvolutionReaders const& readers, float const* weights,
    std::size_t weightsPerChannel, std::size_t channelStep, std::size_t filters, float const* delta,
    std::size_t positions, std::size_t channels, float* gradient) noexcept
{
    for (std::size_t cell = 0; cell < readers.cells; ++cell)
    {
        Vector totals[Vectors];
        ForEach<Vectors>::Do([&](auto vector) KERNEL_INLINE_LAMBDA {
            totals[vector] = Zero();
        });
        for (std::size_t filter = 0; filter < filters; ++filter)
        {
            float const* const filterWeights = weights + filter * weightsPerChannel * channelStep;
            float const* const filterDelta = delta + filter * positions;
            for (std::uint32_t reader = readers.first[cell]; reader < readers.first[cell + 1]; ++reader)
            {
                float const* const values = filterWeights + readers.pairs[2 * reader] * channelStep;
                Vector const scale = Splat(filterDelta[readers.pairs[2 * reader + 1]]);
                ForEach<Vectors>::Do([&](auto vector) KERNEL_INLINE_LAMBDA {
                    totals[vector] = Add(totals[vector], Multiply(Load(values + vector * Lanes), scale));
                });
            }
        }
        float values[Vectors * Lanes];
        ForEach<Vectors>::Do([&](auto vector) KERNEL_INLINE_LAMBDA {
            Store(values + vector * Lanes, totals[vector]);
        });
        for (std::size_t channel = 0; channel < channels; ++channel)
        {
            gradient[channel * readers.cells + cell] = values[channel];
        }
    }
}

void ConvolutionInputs(ConvolutionReaders const& readers, float const* weights, std::size_t weightsPerChannel,
    std::size_t channelStep, std::size_t filters, float const* delta, std::size_t positions, std::size_t channels,
    float* gradient) noexcept
{
    constexpr std::size_t Together = 4 * Lanes;
    for (std::size_t first = 0; first < channels; first += Together)
    {
        std::size_t const count = channels - first < Together ? channels - first : Together;
        float const* const from = weights + first;
        float* const to = gradient + first * readers.cells;
        switch ((count + Lanes - 1) / Lanes)
        {
        case 1:
            ConvolutionChannels<1>(readers, from, weightsPerChannel, channelStep, filters, delta, positions, count, to);
            break;
        case 2:
            ConvolutionChannels<2>(readers, from, weightsPerChannel, channelStep, filters, delta, positions, count, to);
            break;
        case 3:
            ConvolutionChannels<3>(readers, from, weightsPerChannel, channelStep, filters, delta, positions, count, to);
            break;
        default:
            ConvolutionChannels<4>(readers, from, weightsPerChannel, channelStep, filters, delta, positions, count, to);
            break;
        }
    }
}

// --- Adam --------------------------------------------------------------------

// The descent of a parameter from its new moments m and v (core::AdamArithmetic).
// Reference: lr * (m / c1) / (sqrt(v / c2) + eps).
// RlTools, as rl_tools::nn::optimizers::Adam: (lr * (1 / c1)) * m / (sqrt(v * (1 / c2)) + eps).
bool AdamStage(AdamTensor const& tensor, AdamNumbers const& numbers) noexcept
{
    Vector const beta1 = Splat(numbers.beta1);
    Vector const beta2 = Splat(numbers.beta2);
    Vector const rest1 = Splat(1.F - numbers.beta1);
    Vector const rest2 = Splat(1.F - numbers.beta2);
    Vector const epsilon = Splat(numbers.epsilon);
    Vector const rate = Splat(numbers.learningRate);
    Vector const scaledRate = Splat(numbers.learningRate * numbers.firstScale);
    Vector const secondScale = Splat(numbers.secondScale);
    Vector const firstCorrection = Splat(numbers.firstCorrection);
    Vector const secondCorrection = Splat(numbers.secondCorrection);
    bool usable = true;
    for (std::size_t at = 0; at < tensor.count; at += Lanes)
    {
        bool const whole = tensor.count - at >= Lanes;
        Part const part = PartOf(whole ? 0 : tensor.count - at);
        auto const load = [&](float const* from) KERNEL_INLINE_LAMBDA {
            return whole ? Load(from + at) : LoadPart(from + at, part);
        };
        auto const store = [&](float* to, Vector const& value) KERNEL_INLINE_LAMBDA {
            if (whole)
            {
                Store(to + at, value);
            }
            else
            {
                StorePart(to + at, value, part);
            }
        };
        Vector const gradient = load(tensor.gradient);
        Vector const value = load(tensor.value);
        Vector const first = Add(Multiply(beta1, load(tensor.first)), Multiply(rest1, gradient));
        Vector const second = Add(Multiply(beta2, load(tensor.second)), Multiply(Multiply(rest2, gradient), gradient));
        Vector const firstUnbiased = Divide(first, firstCorrection);
        Vector const secondUnbiased = Divide(second, secondCorrection);
        Vector const update = numbers.reciprocals
            ? Divide(Multiply(scaledRate, first), Add(SquareRoot(Multiply(second, secondScale)), epsilon))
            : Divide(Multiply(rate, firstUnbiased), Add(SquareRoot(secondUnbiased), epsilon));
        Vector const moved = Subtract(value, update);
        // The lanes beyond the end hold no parameter: what they compute (0 / 0 without epsilon) says nothing.
        auto const used = [&](Vector const& lanes) KERNEL_INLINE_LAMBDA {
            if (whole) return lanes;
            float kept[Lanes] = {};
            StorePart(kept, lanes, part);
            return Load(kept);
        };
        usable = !Unusable(used(first), used(second), used(firstUnbiased), used(secondUnbiased), used(update), used(moved)) && usable;
        store(tensor.nextValue, moved);
        store(tensor.nextFirst, first);
        store(tensor.nextSecond, second);
    }
    return usable;
}

/** Calls `body(load, store)` on every vector of `count` values, the last one in part. */
template<typename Body>
KERNEL_INLINE void ForEachVector(std::size_t count, Body const& body) noexcept
{
    std::size_t at = 0;
    for (; at + Lanes <= count; at += Lanes)
    {
        body([at](float const* from) KERNEL_INLINE_LAMBDA { return Load(from + at); },
            [at](float* to, Vector const& value) KERNEL_INLINE_LAMBDA { Store(to + at, value); });
    }
    if (at == count) return;
    Part const part = PartOf(count - at);
    body([at, part](float const* from) KERNEL_INLINE_LAMBDA { return LoadPart(from + at, part); },
        [at, part](float* to, Vector const& value) KERNEL_INLINE_LAMBDA { StorePart(to + at, value, part); });
}

void Rectify(float const* values, std::size_t count, float* outputs) noexcept
{
    ForEachVector(count, [&](auto const& load, auto const& store) KERNEL_INLINE_LAMBDA {
        Vector const value = load(values);
        store(outputs, WherePositive(value, value));
    });
}

void RectifyGradient(float const* values, float const* outputGradients, std::size_t count, float* gradients) noexcept
{
    Vector const one = Splat(1.F);
    ForEachVector(count, [&](auto const& load, auto const& store) KERNEL_INLINE_LAMBDA {
        store(gradients, Multiply(load(outputGradients), WherePositive(load(values), one)));
    });
}

constexpr Table LevelTable{&AddProduct, &WeightedSums, &Convolve, &ConvolutionWeights, &ConvolutionInputs, &AdamStage,
    &Rectify, &RectifyGradient};
