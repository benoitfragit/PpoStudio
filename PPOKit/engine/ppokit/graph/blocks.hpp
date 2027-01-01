// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Differentiable blocks of PPOKit graphs: dense, entity encoder, masked attention,
 *        masked pooling, concatenation, convolution (along a line, over a grid) and a recurrent
 *        memory (GRU).
 * @details Each block owns its parameters and the buffers of one forward pass, allocated
 * in its constructor and by Reserve: Forward and Backward never allocate. Backward computes
 * the exact gradient of the outputs it receives, accumulates parameter gradients and
 * returns the gradient of its inputs. Sets are row-major `[capacity x features]` with a
 * presence mask: absent entities never influence an output nor receive a gradient.
 *
 * Batches: a pass takes `rows` rows at once (one by default), each input being its rows one
 * after the other, up to the rows given to Reserve. The buffers a block returns hold the
 * reserved rows; the first `rows` are those of the pass. A batch is the same arithmetic as
 * its rows passed one by one, in the same order: every output, every input gradient and
 * every accumulated parameter gradient is the same, bit for bit. Dense::ForwardRows is the
 * one kernel a faster, reordered product (BLAS) would replace.
 *
 * Speed: a block says which numbers its sums add, in which order; the loops are those of
 * ppokit/graph/kernels.hpp, in the vectors of the processor. Inside a ParallelScope
 * (ppokit/graph/parallel.hpp) threads share the rows of a large pass, and the weights of its
 * gradient. Each sum keeps its order and is computed whole by one thread: the results are the
 * same bits whatever the processor and the number of threads.
 *
 * Masking by fill value (`masked_fill`, for weights trained elsewhere with that convention):
 * an entity encoder that encodes absent entities too, a maximum that counts them as
 * the fill value, an attention that adds the fill value to their scores and softmaxes over
 * every entity. With no present entity these networks output what those weights expect
 * (the fill value propagates), where the default masking outputs zeros.
 * User guide: reference/blocks.md on the website.
 */
#pragma once

#include "ppokit/graph/kernels.hpp"
#include "ppokit/graph/parallel.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace ppokit::graph {

namespace detail {

/**
 * @brief Writes into `matrix` (`rows x columns`, row-major) an orthogonal matrix times `gain`:
 *        orthonormal rows when rows <= columns, orthonormal columns otherwise.
 * @details A standard normal matrix (drawn row by row) is factorized A = QR by Householder
 * reflections in double precision, the columns of Q multiplied by the signs of the diagonal of
 * R (the unique factorization with a positive diagonal); a wide matrix is factorized transposed.
 */
template<typename Engine>
void FillOrthogonal(std::vector<float>& matrix, std::size_t rows, std::size_t columns, double gain, Engine& rng)
{
    std::normal_distribution<double> normal(0.0, 1.0);
    std::vector<double> drawn(rows * columns);
    for (double& value : drawn)
    {
        value = normal(rng);
    }
    bool const wide = rows < columns;
    std::size_t const m = wide ? columns : rows;
    std::size_t const n = wide ? rows : columns;
    // a: m x n, column-major (column k is a[k * m .. k * m + m)).
    std::vector<double> a(m * n);
    for (std::size_t row = 0; row < rows; ++row)
    {
        for (std::size_t column = 0; column < columns; ++column)
        {
            double const value = drawn[row * columns + column];
            if (wide)
            {
                a[row * m + column] = value; // element (column, row) of the transpose
            }
            else
            {
                a[column * m + row] = value;
            }
        }
    }
    std::vector<double> reflectors(m * n, 0.0);
    std::vector<double> sign(n, 1.0);
    for (std::size_t k = 0; k < n; ++k)
    {
        double* const column = &a[k * m];
        double norm = 0.0;
        for (std::size_t i = k; i < m; ++i) norm += column[i] * column[i];
        norm = std::sqrt(norm);
        double const alpha = column[k] >= 0.0 ? -norm : norm;
        double* const v = &reflectors[k * m];
        for (std::size_t i = k; i < m; ++i) v[i] = column[i];
        v[k] -= alpha;
        double length = 0.0;
        for (std::size_t i = k; i < m; ++i) length += v[i] * v[i];
        length = std::sqrt(length);
        // R[k][k] is alpha; a zero column (probability zero) leaves the reflector empty.
        sign[k] = alpha >= 0.0 ? 1.0 : -1.0;
        if (length == 0.0)
        {
            continue;
        }
        for (std::size_t i = k; i < m; ++i) v[i] /= length;
        for (std::size_t j = k; j < n; ++j)
        {
            double* const target = &a[j * m];
            double dot = 0.0;
            for (std::size_t i = k; i < m; ++i) dot += v[i] * target[i];
            for (std::size_t i = k; i < m; ++i) target[i] -= 2.0 * dot * v[i];
        }
    }
    // Q = H_0 H_1 ... H_{n-1} applied to the first n columns of the identity.
    std::vector<double> q(m * n, 0.0);
    for (std::size_t k = 0; k < n; ++k) q[k * m + k] = 1.0;
    for (std::size_t k = n; k-- > 0;)
    {
        double const* const v = &reflectors[k * m];
        for (std::size_t j = 0; j < n; ++j)
        {
            double* const target = &q[j * m];
            double dot = 0.0;
            for (std::size_t i = k; i < m; ++i) dot += v[i] * target[i];
            for (std::size_t i = k; i < m; ++i) target[i] -= 2.0 * dot * v[i];
        }
    }
    matrix.assign(rows * columns, 0.F);
    for (std::size_t row = 0; row < rows; ++row)
    {
        for (std::size_t column = 0; column < columns; ++column)
        {
            // Element (row, column) of Q (tall) or of Q transposed (wide), column of Q times its sign.
            std::size_t const i = wide ? column : row;
            std::size_t const k = wide ? row : column;
            matrix[row * columns + column] = static_cast<float>(gain * sign[k] * q[k * m + i]);
        }
    }
}

/** @brief `left * right`, refused when it does not fit: the sizes of a block are read from a file. */
inline std::size_t CheckedProduct(std::size_t left, std::size_t right)
{
    if (left != 0 && right > std::numeric_limits<std::size_t>::max() / left)
    {
        throw std::invalid_argument("PPOKit graph: the sizes of a block overflow");
    }
    return left * right;
}

/** @brief `left * right`, or a size no vector accepts (std::length_error) when it does not fit. */
inline std::size_t SaturatedProduct(std::size_t left, std::size_t right) noexcept
{
    std::size_t const most = std::numeric_limits<std::size_t>::max();
    return left != 0 && right > most / left ? most : left * right;
}

/** @brief Checks the rows of a pass against the rows a block reserved storage for. */
inline void RequireReservedRows(std::size_t rows, std::size_t reserved)
{
    if (rows == 0 || rows > reserved)
    {
        throw std::length_error("PPOKit graph: a pass of " + std::to_string(rows) + " row(s) with "
            + std::to_string(reserved) + " reserved");
    }
}

/** @brief Number of rows to reserve, at least one. */
inline std::size_t RequireRows(std::size_t rows)
{
    if (rows == 0)
    {
        throw std::invalid_argument("PPOKit graph: at least one row must be reserved");
    }
    return rows;
}

} // namespace detail

/** @brief Activation of a dense layer. */
enum class Activation : std::uint8_t
{
    Identity,
    Relu,
    Tanh,
    // --- added activations: appended, so the numbers of the three above (network identity) are unchanged ---
    /** @brief x for x > 0, exp(x) - 1 below (alpha = 1). */
    Elu,
    /** @brief x for x > 0, LeakyReluSlope x below. */
    LeakyRelu,
    /** @brief x Phi(x), Phi the standard normal distribution function: exact, with erf (not the tanh approximation). */
    Gelu,
    /** @brief 1 / (1 + exp(-x)). */
    Sigmoid,
    // --- end of added activations ---
};

/** @brief Slope of a leaky relu for negative values (the default of PyTorch). */
inline constexpr float LeakyReluSlope = 0.01F;

/** @brief Values of one parameter tensor and their accumulated gradient. */
struct Parameter final
{
    std::vector<float> value;
    std::vector<float> gradient;

    explicit Parameter(std::size_t size = 0) : value(size, 0.F), gradient(size, 0.F) {}
    void ZeroGradient() noexcept { std::fill(gradient.begin(), gradient.end(), 0.F); }
};

namespace detail {

/** @brief Runs `body(0, count)`, shared between `threads` unless null. */
template<typename Body>
void Share(Parallel* threads, std::size_t count, Body const& body) noexcept
{
    if (threads != nullptr)
    {
        RunRanges(*threads, count, body);
        return;
    }
    body(std::size_t{0}, count);
}

/** @brief Rows of a pass from which a transposed copy of the weights pays for itself. */
constexpr std::size_t RowsWorthTransposing = 4;

/** @brief sums += scales[0] rows[0] + scales[1] rows[1] + ..., in this order, for `count` rows of `width` values. */
inline void AddScaledRows(float const* rows, float const* scales, std::size_t count, std::size_t width,
    float* sums) noexcept
{
    kernels::Active().addProduct(scales, 0, 1, 1, rows, count, width, sums);
}

/** @brief Calls `body(first, last)` for every run of consecutive nonzero flags; a null `present` is one run. */
template<typename Body>
void ForEachRun(std::uint8_t const* present, std::size_t count, Body const& body) noexcept
{
    if (present == nullptr)
    {
        body(std::size_t{0}, count);
        return;
    }
    std::size_t first = 0;
    while (first < count)
    {
        if (present[first] == 0)
        {
            ++first;
            continue;
        }
        std::size_t last = first + 1;
        while (last < count && present[last] != 0)
        {
            ++last;
        }
        body(first, last);
        first = last;
    }
}

/**
 * @brief b + W x for many x: the forward sums of every block with a matrix of weights.
 * @details Every sum starts from its bias, then adds its terms in input order. For a pass of
 * RowsWorthTransposing rows or more, Begin makes a transposed copy of the weights: the terms of all
 * the outputs of a row are then contiguous.
 */
class Projection final
{
public:
    /** @param outputs Rows of the weights, `[outputs x inputs]`. */
    Projection(std::size_t inputs, std::size_t outputs) : inputs_(inputs), outputs_(outputs), columns_(inputs * outputs)
    {
    }

    /**
     * @brief Before a pass of `rows` rows: copies the weights, which may have changed, when it is worth it.
     * @param threads Threads that share the copy; null for the caller's alone.
     */
    void Begin(Parameter const& weights, std::size_t rows, Parallel* threads = nullptr) noexcept
    {
        transposed_ = rows >= RowsWorthTransposing;
        if (!transposed_)
        {
            return;
        }
        Share(threads, inputs_, [this, matrix = weights.value.data()](std::size_t first, std::size_t last) noexcept {
            for (std::size_t in = first; in < last; ++in)
            {
                float* const column = &columns_[in * outputs_];
                for (std::size_t out = 0; out < outputs_; ++out)
                {
                    column[out] = matrix[out * inputs_ + in];
                }
            }
        });
    }

    /**
     * @brief The sums of `rows` consecutive inputs, `[rows x outputs]`, each as if computed alone.
     * @param biases One per output; null for zeros.
     */
    void Compute(Parameter const& weights, float const* biases, float const* input, std::size_t rows,
        float* sums) const noexcept
    {
        kernels::Table const& loops = kernels::Active();
        for (std::size_t row = 0; row < rows; ++row)
        {
            if (!transposed_)
            {
                loops.weightedSums(weights.value.data(), biases, input + row * inputs_, inputs_, outputs_,
                    sums + row * outputs_);
            }
            else if (biases != nullptr)
            {
                std::copy_n(biases, outputs_, sums + row * outputs_);
            }
            else
            {
                std::fill_n(sums + row * outputs_, outputs_, 0.F);
            }
        }
        if (transposed_)
        {
            loops.addProduct(input, inputs_, 1, rows, columns_.data(), inputs_, outputs_, sums);
        }
    }

private:
    std::size_t inputs_;
    std::size_t outputs_;
    bool transposed_ = false;
    /** @brief The weights as [inputs x outputs]. */
    std::vector<float> columns_;
};

/**
 * @brief Adds the gradients of a matrix of weights: gradient[out][in] += deltas[0][out] rows[0][in]
 *        + deltas[1][out] rows[1][in] + ..., for the outputs `first .. last`.
 * @param deltas [count x outputs], the gradient of every sum.
 * @param rows [count x inputs], what the sums read.
 */
inline void AccumulateWeights(float const* deltas, std::size_t outputs, float const* rows, std::size_t inputs,
    std::size_t count, std::size_t first, std::size_t last, float* gradient) noexcept
{
    kernels::Active().addProduct(deltas + first, 1, outputs, last - first, rows, count, inputs,
        gradient + first * inputs);
}

/** @brief The same for the biases, each the sum of its column of `deltas`. */
inline void AccumulateBiases(float const* deltas, std::size_t outputs, std::size_t count, std::size_t first,
    std::size_t last, float* gradient) noexcept
{
    for (std::size_t row = 0; row < count; ++row)
    {
        for (std::size_t out = first; out < last; ++out)
        {
            gradient[out] += deltas[row * outputs + out];
        }
    }
}

/**
 * @brief The two matrices of a block with a memory (Gru, Lstm): what its gates receive from the
 *        input and from the state, and their gradients.
 * @details Everything a row needs is stored per row, so that threads may share the sequences of a
 * pass. The gradients of the weights sum over the rows sequence after sequence, each from its last
 * row to its first: rows give their share in that order (a slot), and Accumulate adds them.
 */
class GateLayer final
{
public:
    /** @param outputs Gates times width. */
    GateLayer(std::size_t inputs, std::size_t state, std::size_t outputs)
        : inputWeights(CheckedProduct(outputs, inputs)), stateWeights(CheckedProduct(outputs, state)),
          inputBiases(outputs), stateBiases(outputs), inputs_(inputs), state_(state), outputs_(outputs),
          inputProjection_(inputs, outputs), stateProjection_(state, outputs)
    {
    }

    void Reserve(std::size_t rows)
    {
        inputTerms_.assign(rows * outputs_, 0.F);
        stateTerms_.assign(rows * outputs_, 0.F);
        inputDeltas_.assign(rows * outputs_, 0.F);
        stateDeltas_.assign(rows * outputs_, 0.F);
        orderedInputs_.assign(rows * inputs_, 0.F);
        orderedStates_.assign(rows * state_, 0.F);
    }

    /** @brief Before a pass: the terms of every row that come from the input. */
    void Begin(float const* input, std::size_t rows, Parallel* threads) noexcept
    {
        inputProjection_.Begin(inputWeights, rows);
        stateProjection_.Begin(stateWeights, rows);
        Share(threads, rows, [this, input](std::size_t first, std::size_t last) noexcept {
            inputProjection_.Compute(inputWeights, inputBiases.value.data(), input + first * inputs_, last - first,
                &inputTerms_[first * outputs_]);
        });
    }

    float const* InputTerms(std::size_t row) const noexcept { return &inputTerms_[row * outputs_]; }
    /** @brief The terms of a row that come from the state it starts from. */
    float const* StateTerms(std::size_t row, float const* state) noexcept
    {
        float* const terms = &stateTerms_[row * outputs_];
        stateProjection_.Compute(stateWeights, stateBiases.value.data(), state, 1, terms);
        return terms;
    }

    /** @brief Where a row writes the gradient of its terms before Send. */
    float* InputDeltas(std::size_t slot) noexcept { return &inputDeltas_[slot * outputs_]; }
    float* StateDeltas(std::size_t slot) noexcept { return &stateDeltas_[slot * outputs_]; }

    /**
     * @brief Keeps what the deltas of a slot multiply, and sends them back.
     * @param inputGradient Overwritten; null when nobody reads it.
     * @param stateGradient Added to.
     */
    void Send(std::size_t slot, float const* input, float const* state, float* inputGradient,
        float* stateGradient) noexcept
    {
        std::copy_n(input, inputs_, &orderedInputs_[slot * inputs_]);
        std::copy_n(state, state_, &orderedStates_[slot * state_]);
        if (inputGradient != nullptr)
        {
            std::fill_n(inputGradient, inputs_, 0.F);
            AddScaledRows(inputWeights.value.data(), InputDeltas(slot), outputs_, inputs_, inputGradient);
        }
        AddScaledRows(stateWeights.value.data(), StateDeltas(slot), outputs_, state_, stateGradient);
    }

    /** @brief Adds the slots `0 .. rows` to the gradients of the parameters. */
    void Accumulate(std::size_t rows, Parallel* threads) noexcept
    {
        Share(threads, outputs_, [this, rows](std::size_t first, std::size_t last) noexcept {
            AccumulateBiases(inputDeltas_.data(), outputs_, rows, first, last, inputBiases.gradient.data());
            AccumulateBiases(stateDeltas_.data(), outputs_, rows, first, last, stateBiases.gradient.data());
            AccumulateWeights(inputDeltas_.data(), outputs_, orderedInputs_.data(), inputs_, rows, first, last,
                inputWeights.gradient.data());
            AccumulateWeights(stateDeltas_.data(), outputs_, orderedStates_.data(), state_, rows, first, last,
                stateWeights.gradient.data());
        });
    }

    /** @brief Multiplications of a pass of `rows` rows (ParallelFor). */
    std::size_t Work(std::size_t rows) const noexcept { return rows * outputs_ * (inputs_ + state_); }

    /** @brief [outputs x inputs], [outputs x state] and [outputs] twice. */
    Parameter inputWeights;
    Parameter stateWeights;
    Parameter inputBiases;
    Parameter stateBiases;

private:
    std::size_t inputs_;
    std::size_t state_;
    std::size_t outputs_;
    Projection inputProjection_;
    Projection stateProjection_;
    std::vector<float> inputTerms_;
    std::vector<float> stateTerms_;
    /** @brief Per slot: the gradients of the terms, and the input and state they multiply. */
    std::vector<float> inputDeltas_;
    std::vector<float> stateDeltas_;
    std::vector<float> orderedInputs_;
    std::vector<float> orderedStates_;
};

/** @brief First and last row of every sequence of a pass, from the flags of the rows that continue the one before. */
inline void FindSequences(std::vector<std::uint8_t> const& continues, std::size_t rows,
    std::vector<std::size_t>& starts) noexcept
{
    // The storage was reserved for one sequence per row and the end.
    starts.clear();
    for (std::size_t row = 0; row < rows; ++row)
    {
        if (continues[row] == 0)
        {
            starts.push_back(row);
        }
    }
    starts.push_back(rows);
}

} // namespace detail

/** @brief Applies an activation to a pre-activation value. */
inline float Activate(Activation activation, float x) noexcept
{
    switch (activation)
    {
    case Activation::Relu:
        return x > 0.F ? x : 0.F;
    case Activation::Tanh:
        return std::tanh(x);
    // --- added activations ---
    case Activation::Elu:
        return x > 0.F ? x : std::expm1(x);
    case Activation::LeakyRelu:
        return x > 0.F ? x : LeakyReluSlope * x;
    case Activation::Gelu:
        return 0.5F * x * (1.F + std::erf(x * 0.70710678118654752440F));
    case Activation::Sigmoid:
        return 1.F / (1.F + std::exp(-x));
    // --- end of added activations ---
    case Activation::Identity:
        break;
    }
    return x;
}

/** @brief Derivative of the activation, from its pre-activation and output values. */
inline float ActivationSlope(Activation activation, float preActivation, float output) noexcept
{
    switch (activation)
    {
    case Activation::Relu:
        return preActivation > 0.F ? 1.F : 0.F;
    case Activation::Tanh:
        return 1.F - output * output;
    // --- added activations ---
    case Activation::Elu:
        return preActivation > 0.F ? 1.F : output + 1.F;
    case Activation::LeakyRelu:
        return preActivation > 0.F ? 1.F : LeakyReluSlope;
    case Activation::Gelu:
        // Phi(x) + x phi(x), phi the standard normal density (1 / sqrt(2 pi) = 0.3989...).
        return 0.5F * (1.F + std::erf(preActivation * 0.70710678118654752440F))
            + preActivation * 0.39894228040143267794F * std::exp(-0.5F * preActivation * preActivation);
    case Activation::Sigmoid:
        return output * (1.F - output);
    // --- end of added activations ---
    case Activation::Identity:
        break;
    }
    return 1.F;
}

/** @brief The gradients a Backward computes: a learner that reads one kind only saves the time of the other. */
enum class Gradients : std::uint8_t
{
    All,
    Parameters,
    Inputs,
};

/**
 * @brief Fully connected layer y = activation(W x + b), W of shape [outputs x inputs].
 * @details Also the per-entity transform of EntityEncoder, which calls the row-level
 * helpers on each present entity with shared weights.
 */
class Dense final
{
public:
    Dense(std::size_t inputs, std::size_t outputs, Activation activation)
        : inputs_(inputs), outputs_(outputs), activation_(activation), weights_(detail::SaturatedProduct(inputs, outputs)),
          biases_(outputs), projection_(inputs, outputs)
    {
        if (inputs == 0 || outputs == 0)
        {
            throw std::invalid_argument("PPOKit dense: sizes must be positive");
        }
        Reserve(1);
    }

    /**
     * @brief Weights and biases uniform in +/- 1 / sqrt(inputs): the default of rl_tools
     *        (init_kaiming with a = sqrt(5), as PyTorch). Every dense layer, heads included.
     */
    template<typename Engine>
    void Initialize(Engine& rng)
    {
        float const bound = 1.F / std::sqrt(static_cast<float>(inputs_));
        std::uniform_real_distribution<float> uniform(-bound, bound);
        for (float& weight : weights_.value)
        {
            weight = uniform(rng);
        }
        for (float& bias : biases_.value)
        {
            bias = uniform(rng);
        }
    }

    /**
     * @brief Orthogonal weights scaled by `gain` (Saxe et al., 2014, as torch.nn.init.orthogonal_)
     *        and zero biases: the rows (or, for a wide layer, the columns) of the weight matrix
     *        are orthonormal, then multiplied by `gain`.
     * @details The matrix is drawn from a standard normal distribution, row by row, then
     *          factorized by Householder QR in double precision; the signs of the diagonal of R
     *          make the factorization unique. The same generator gives the same weights.
     */
    template<typename Engine>
    void InitializeOrthogonal(Engine& rng, double gain)
    {
        detail::FillOrthogonal(weights_.value, outputs_, inputs_, gain, rng);
        std::fill(biases_.value.begin(), biases_.value.end(), 0.F);
    }

    std::size_t Inputs() const noexcept { return inputs_; }
    std::size_t Outputs() const noexcept { return outputs_; }
    Activation ActivationKind() const noexcept { return activation_; }

    /** @brief Storage for passes of up to `rows` rows (one after construction); forgets the last pass. */
    void Reserve(std::size_t rows)
    {
        reservedRows_ = detail::RequireRows(rows);
        rows_ = 0;
        preActivation_.assign(rows * outputs_, 0.F);
        output_.assign(rows * outputs_, 0.F);
        inputGradient_.assign(rows * inputs_, 0.F);
        delta_.assign(rows * outputs_, 0.F);
    }

    /**
     * @brief Forward pass on `rows` input rows; `input` must stay valid until Backward.
     * @param present Null, or one flag per row, valid until Backward: a row whose flag is 0 gives
     *        zeros, and neither receives nor sends back a gradient.
     * @return [reserved rows x outputs]; the first `rows` rows are those of this pass.
     */
    std::vector<float> const& Forward(float const* input, std::size_t rows = 1, std::uint8_t const* present = nullptr)
    {
        detail::RequireReservedRows(rows, reservedRows_);
        lastInput_ = input;
        lastPresent_ = present;
        rows_ = rows;
        if (present != nullptr)
        {
            std::fill_n(output_.begin(), rows * outputs_, 0.F);
        }
        ForwardRows(input, rows, preActivation_.data(), output_.data(), present);
        return output_;
    }

    /**
     * @brief Backward pass of the last Forward: accumulates parameter gradients row after row.
     * @param outputGradient One gradient row per row of the last Forward.
     * @return d input, [reserved rows x inputs].
     * @throws What starting the threads offered to the pass throws (ParallelFor), before any
     *         gradient changes.
     */
    std::vector<float> const& Backward(float const* outputGradient)
    {
        // Once the threads have started (ParallelFor) nothing here can throw: see parallel.hpp.
        Parallel* const threads = rows_ > 1 ? ParallelFor(rows_ * inputs_ * outputs_) : nullptr;
        detail::Share(threads, rows_, [this, outputGradient](std::size_t first, std::size_t last) noexcept {
            BackwardInputs(outputGradient, first, last);
        });
        if (selected_ != Gradients::Inputs)
        {
            detail::Share(threads, outputs_,
                [this](std::size_t first, std::size_t last) noexcept { AccumulateGradients(first, last); });
        }
        return inputGradient_;
    }

    /** @brief What the next Backward calls compute; what is left out keeps its former values. */
    void SelectGradients(Gradients gradients) noexcept { selected_ = gradients; }

    /** @brief Backward leaves d input at zero from now on: nobody reads it (Graph::SkipInputGradients). */
    void SkipInputGradient() noexcept { skipInputGradient_ = true; }

    /** @brief y = activation(W x + b) for one row, writing the pre-activation and the output. */
    void ForwardRow(float const* input, float* preActivation, float* output) const noexcept
    {
        kernels::Active().weightedSums(weights_.value.data(), biases_.value.data(), input, inputs_, outputs_,
            preActivation);
        ActivateRow(preActivation, output);
    }

    /**
     * @brief ForwardRow on `rows` consecutive rows, each giving the values it gives alone.
     * @param input `rows` rows of input values, one after the other.
     * @param rows Number of rows.
     * @param preActivation Receives `rows` rows of outputs before the activation.
     * @param output Receives `rows` rows of activated outputs.
     * @param present Null, or one flag per row: a row whose flag is 0 is left untouched.
     * @throws What starting the threads offered to the pass throws (ParallelFor), before any
     *         output is written.
     */
    void ForwardRows(float const* input, std::size_t rows, float* preActivation, float* output,
        std::uint8_t const* present = nullptr)
    {
        Parallel* const threads = rows >= detail::RowsWorthTransposing
            ? ParallelFor(rows * outputs_ * (inputs_ + ActivationWork()))
            : nullptr;
        projection_.Begin(weights_, rows, threads);
        detail::Share(threads, rows, [=](std::size_t first, std::size_t last) noexcept {
            detail::ForEachRun(present != nullptr ? present + first : nullptr, last - first,
                [&](std::size_t from, std::size_t to) noexcept {
                    std::size_t const start = first + from;
                    projection_.Compute(weights_, biases_.value.data(), input + start * inputs_, to - from,
                        preActivation + start * outputs_);
                    for (std::size_t row = start; row < first + to; ++row)
                    {
                        ActivateRow(preActivation + row * outputs_, output + row * outputs_);
                    }
                });
        });
    }

    /** @brief Gradient of one row: accumulates dW and db, writes d input (overwritten). */
    void BackwardRow(float const* input, float const* preActivation, float const* output, float const* outputGradient,
        float* inputGradient) noexcept
    {
        std::fill(inputGradient, inputGradient + inputs_, 0.F);
        for (std::size_t out = 0; out < outputs_; ++out)
        {
            float const delta = outputGradient[out] * ActivationSlope(activation_, preActivation[out], output[out]);
            biases_.gradient[out] += delta;
            float* gradientRow = &weights_.gradient[out * inputs_];
            float const* row = &weights_.value[out * inputs_];
            for (std::size_t in = 0; in < inputs_; ++in)
            {
                gradientRow[in] += delta * input[in];
                inputGradient[in] += delta * row[in];
            }
        }
    }

    /** @brief Output of the last Forward. */
    std::vector<float> const& Output() const noexcept { return output_; }
    Parameter& Weights() noexcept { return weights_; }
    Parameter& Biases() noexcept { return biases_; }

private:
    /**
     * @brief What the activation of one output costs, in multiplications of the sum before it
     *        (a hyperbolic tangent is worth some tens of them): a narrow layer of many rows
     *        is worth sharing for its activations alone.
     */
    std::size_t ActivationWork() const noexcept { return activation_ == Activation::Tanh ? 64 : 0; }

    // Backward has three chains of additions, row after row; each is computed
    // whole, in its order, by one thread. The input gradient of a row sums over the outputs: threads
    // share the rows. The gradients of a bias and of a weight sum over the rows: threads share the
    // outputs (a bias and its row of weights).

    /** @brief d pre-activation (delta_) and d input of the rows `first .. last`. */
    void BackwardInputs(float const* outputGradient, std::size_t first, std::size_t last) noexcept
    {
        bool const inputs = !skipInputGradient_ && selected_ != Gradients::Parameters;
        if (inputs)
        {
            std::fill_n(&inputGradient_[first * inputs_], (last - first) * inputs_, 0.F);
        }
        ForPresent(first, last, [this, outputGradient, inputs](std::size_t from, std::size_t to) noexcept {
            Differentiate(outputGradient, from * outputs_, to * outputs_);
            if (inputs)
            {
                kernels::Active().addProduct(&delta_[from * outputs_], outputs_, 1, to - from, weights_.value.data(),
                    outputs_, inputs_, &inputGradient_[from * inputs_]);
            }
        });
    }

    /** @brief Adds delta_ to the gradients of the biases and weights of the outputs `first .. last`. */
    void AccumulateGradients(std::size_t first, std::size_t last) noexcept
    {
        ForPresent(0, rows_, [this, first, last](std::size_t from, std::size_t to) noexcept {
            float const* const deltas = &delta_[from * outputs_];
            detail::AccumulateBiases(deltas, outputs_, to - from, first, last, biases_.gradient.data());
            detail::AccumulateWeights(deltas, outputs_, lastInput_ + from * inputs_, inputs_, to - from, first, last,
                weights_.gradient.data());
        });
    }

    /** @brief Calls `body(from, to)` on the runs of present rows of the last Forward, within `first .. last`. */
    template<typename Body>
    void ForPresent(std::size_t first, std::size_t last, Body const& body) const noexcept
    {
        detail::ForEachRun(lastPresent_ != nullptr ? lastPresent_ + first : nullptr, last - first,
            [&](std::size_t from, std::size_t to) noexcept { body(first + from, first + to); });
    }

    /** @brief delta_ of the values `first .. last` of the pass. */
    void Differentiate(float const* outputGradient, std::size_t first, std::size_t last) noexcept
    {
        if (activation_ == Activation::Relu)
        {
            kernels::Active().rectifyGradient(&preActivation_[first], outputGradient + first, last - first, &delta_[first]);
            return;
        }
        if (activation_ == Activation::Tanh)
        {
            // ActivationSlope written out: without a choice for each value, the compiler takes several at once.
            float const* const gradient = outputGradient + first;
            float const* const output = &output_[first];
            float* const delta = &delta_[first];
            for (std::size_t index = 0; index < last - first; ++index)
            {
                delta[index] = gradient[index] * (1.F - output[index] * output[index]);
            }
            return;
        }
        for (std::size_t index = first; index < last; ++index)
        {
            delta_[index] = outputGradient[index] * ActivationSlope(activation_, preActivation_[index], output_[index]);
        }
    }

    void ActivateRow(float const* preActivation, float* output) const noexcept
    {
        if (activation_ == Activation::Relu)
        {
            kernels::Active().rectify(preActivation, outputs_, output);
            return;
        }
        for (std::size_t out = 0; out < outputs_; ++out)
        {
            output[out] = Activate(activation_, preActivation[out]);
        }
    }

    std::size_t inputs_;
    std::size_t outputs_;
    Activation activation_;
    Parameter weights_;
    Parameter biases_;
    detail::Projection projection_;
    bool skipInputGradient_ = false;
    Gradients selected_ = Gradients::All;
    std::size_t reservedRows_ = 1;
    /** @brief Rows of the last Forward. */
    std::size_t rows_ = 0;
    std::vector<float> preActivation_;
    std::vector<float> output_;
    std::vector<float> inputGradient_;
    /** @brief Scratch of Backward: the gradient of every pre-activation, [reserved rows x outputs]. */
    std::vector<float> delta_;
    float const* lastInput_ = nullptr;
    /** @brief The rows of the last Forward that take part; null for all. */
    std::uint8_t const* lastPresent_ = nullptr;
};

/**
 * @brief Encodes every present entity of a set with the same dense layer.
 * @details Output set [capacity x width]; absent entities give zero rows and no gradient,
 * unless `encodeAbsent`: then every entity is encoded and receives its gradient, as a
 * network without masking does (the mask still travels with the set).
 */
class EntityEncoder final
{
public:
    EntityEncoder(std::size_t capacity, std::size_t features, std::size_t width, Activation activation,
        bool encodeAbsent = false)
        : capacity_(capacity), encodeAbsent_(encodeAbsent), dense_(features, width, activation)
    {
        if (capacity == 0)
        {
            throw std::invalid_argument("PPOKit entity encoder: the capacity must be positive");
        }
        Reserve(1);
    }

    template<typename Engine>
    void Initialize(Engine& rng)
    {
        dense_.Initialize(rng);
    }

    std::size_t Width() const noexcept { return dense_.Outputs(); }

    /** @brief Storage for passes of up to `rows` sets (one after construction); forgets the last pass. */
    void Reserve(std::size_t rows) { dense_.Reserve(detail::RequireRows(rows) * capacity_); }

    /**
     * @param input `rows` sets [capacity x features], one after the other.
     * @param mask One flag per entity of each set, true when present; valid until Backward.
     * @param rows Sets in `input`, at most the rows given to Reserve.
     * @return The encoded sets, [reserved rows x capacity x width].
     */
    std::vector<float> const& Forward(float const* input, std::uint8_t const* mask, std::size_t rows = 1)
    {
        // The entities of the pass are the rows of the dense layer; absent ones stay zero.
        return dense_.Forward(input, rows * capacity_, encodeAbsent_ ? nullptr : mask);
    }

    /** @brief Shared weights: accumulates the gradient over the present entities of every row. */
    std::vector<float> const& Backward(float const* outputGradient) { return dense_.Backward(outputGradient); }

    Dense& Layer() noexcept { return dense_; }

private:
    std::size_t capacity_;
    bool encodeAbsent_;
    Dense dense_;
};

/**
 * @brief Single-head scaled dot-product attention of a query over the present entities.
 * @details p_i = softmax_i(q . k_i / sqrt(d)) over present entities, output = sum_i p_i v_i.
 * An empty set outputs zeros. The values v_i are the entity embeddings; the keys k_i are
 * the same embeddings, or a separate set of the same shape (e.g. a projection of them).
 *
 * With a fill value f (masked_fill): s_i = q . k_i / sqrt(d) + (absent ? f : 0),
 * in float, and the softmax runs over every entity. Absent entities then weigh nothing
 * beside a present one (exp underflows), and with no present entity the output is the
 * softmax of the filled scores rather than zeros.
 */
class MaskedAttention final
{
public:
    MaskedAttention(std::size_t capacity, std::size_t width, std::optional<float> fill = std::nullopt)
        : capacity_(capacity), width_(width), fill_(fill), everyEntity_(capacity, std::uint8_t{1})
    {
        if (capacity == 0 || width == 0)
        {
            throw std::invalid_argument("PPOKit attention: sizes must be positive");
        }
        Reserve(1);
    }

    /** @brief Storage for passes of up to `rows` rows (one after construction); forgets the last pass. */
    void Reserve(std::size_t rows)
    {
        reservedRows_ = detail::RequireRows(rows);
        rows_ = 0;
        probabilities_.assign(rows * capacity_, 0.F);
        scoreGradient_.assign(rows * capacity_, 0.F);
        present_.assign(rows, 0);
        output_.assign(rows * width_, 0.F);
        queryGradient_.assign(rows * width_, 0.F);
        setGradient_.assign(rows * capacity_ * width_, 0.F);
        keyGradient_.assign(rows * capacity_ * width_, 0.F);
    }

    /** @brief Attention whose keys are the values themselves. */
    std::vector<float> const& Forward(float const* query, float const* set, std::uint8_t const* mask,
        std::size_t rows = 1)
    {
        return Forward(query, set, set, mask, rows);
    }

    /**
     * @brief Attention with keys apart from the values; `keys` may be `set`.
     * @param query `rows` queries of `width` values, one after the other.
     * @param keys `rows` sets of capacity x width keys, read for the scores.
     * @param set `rows` sets of capacity x width values, averaged by the attention weights.
     * @param mask One flag per entity of each set, nonzero when present.
     * @param rows Number of queries, at most the rows given to Reserve.
     * @return The attended values, [reserved rows x width].
     */
    std::vector<float> const& Forward(float const* query, float const* keys, float const* set, std::uint8_t const* mask,
        std::size_t rows = 1)
    {
        detail::RequireReservedRows(rows, reservedRows_);
        lastQuery_ = query;
        lastKeys_ = keys;
        lastSet_ = set;
        lastMask_ = mask;
        rows_ = rows;
        detail::Share(ParallelFor(Work()), rows, [=](std::size_t first, std::size_t last) noexcept {
            std::size_t const setSize = capacity_ * width_;
            for (std::size_t row = first; row < last; ++row)
            {
                float const* const rowQuery = query + row * width_;
                float const* const rowKeys = keys + row * setSize;
                float const* const rowSet = set + row * setSize;
                std::uint8_t const* const rowMask = mask + row * capacity_;
                float* const probabilities = &probabilities_[row * capacity_];
                float* const output = &output_[row * width_];
                present_[row] = fill_ ? ForwardFilledRow(rowQuery, rowKeys, rowSet, rowMask, probabilities, output)
                                      : ForwardMaskedRow(rowQuery, rowKeys, rowSet, rowMask, probabilities, output);
            }
        });
        return output_;
    }

    /**
     * @brief Writes d query, d values and d keys of every row of the last Forward; read them
     *        with QueryGradient, SetGradient and KeyGradient. Without separate keys, the set
     *        gradient holds both parts.
     * @param outputGradient One gradient row per row of the last Forward.
     */
    void Backward(float const* outputGradient)
    {
        detail::Share(ParallelFor(Work()), rows_, [this, outputGradient](std::size_t first, std::size_t last) noexcept {
            std::size_t const setSize = capacity_ * width_;
            std::fill_n(&queryGradient_[first * width_], (last - first) * width_, 0.F);
            std::fill_n(&setGradient_[first * setSize], (last - first) * setSize, 0.F);
            std::fill_n(&keyGradient_[first * setSize], (last - first) * setSize, 0.F);
            for (std::size_t row = first; row < last; ++row)
            {
                if (present_[row] != 0)
                {
                    BackwardRow(row, outputGradient + row * width_);
                }
            }
        });
    }

    /** @brief Gradients of the last Backward, [reserved rows x ...]. */
    std::vector<float> const& QueryGradient() const noexcept { return queryGradient_; }
    std::vector<float> const& SetGradient() const noexcept { return setGradient_; }
    /** @brief Gradient of the separate keys (zeros when the keys are the values). */
    std::vector<float> const& KeyGradient() const noexcept { return keyGradient_; }
    /** @brief Attention weights of the last Forward, [reserved rows x capacity]. */
    std::vector<float> const& Weights() const noexcept { return probabilities_; }

private:
    /** @brief Multiplications of a pass (ParallelFor); a row alone stays on its thread. */
    std::size_t Work() const noexcept { return rows_ > 1 ? 2 * rows_ * capacity_ * width_ : 0; }

    /** @brief result[e] = left . entities[e] for every entity of a set. */
    void Dots(float const* left, float const* entities, float* result) const noexcept
    {
        kernels::Active().weightedSums(entities, nullptr, left, width_, capacity_, result);
    }

    /** @brief output = sum of probabilities[e] set[e] over the entities that take part. */
    void Average(float const* probabilities, float const* set, std::uint8_t const* taking, float* output) const noexcept
    {
        std::fill(output, output + width_, 0.F);
        detail::ForEachRun(taking, capacity_, [&](std::size_t first, std::size_t last) noexcept {
            detail::AddScaledRows(set + first * width_, probabilities + first, last - first, width_, output);
        });
    }

    /**
     * @brief Forward of one row over its present entities.
     * @return The number of present entities; without any, the output is zero.
     */
    std::size_t ForwardMaskedRow(float const* query, float const* keys, float const* set, std::uint8_t const* mask,
        float* probabilities, float* output) const noexcept
    {
        float const scale = 1.F / std::sqrt(static_cast<float>(width_));
        float largest = -std::numeric_limits<float>::infinity();
        std::size_t present = 0;
        Dots(query, keys, probabilities);
        for (std::size_t entity = 0; entity < capacity_; ++entity)
        {
            if (mask[entity] == 0)
            {
                probabilities[entity] = 0.F;
                continue;
            }
            ++present;
            probabilities[entity] *= scale;
            largest = std::max(largest, probabilities[entity]);
        }
        std::fill(output, output + width_, 0.F);
        if (present == 0)
        {
            return present;
        }
        // Softmax shifted by the largest score for numerical stability.
        float denominator = 0.F;
        for (std::size_t entity = 0; entity < capacity_; ++entity)
        {
            if (mask[entity] != 0)
            {
                probabilities[entity] = std::exp(probabilities[entity] - largest);
                denominator += probabilities[entity];
            }
        }
        for (std::size_t entity = 0; entity < capacity_; ++entity)
        {
            if (mask[entity] != 0)
            {
                probabilities[entity] /= denominator;
            }
        }
        Average(probabilities, set, mask, output);
        return present;
    }

    /**
     * @brief Forward of one row with a fill value: every entity takes part, an absent one
     *        with the fill added to its score.
     * @return The capacity: Backward then treats every entity as present.
     */
    std::size_t ForwardFilledRow(float const* query, float const* keys, float const* set, std::uint8_t const* mask,
        float* probabilities, float* output) const noexcept
    {
        // q . k divided by sqrt(d) in float, then the fill in float: the order the weights were trained with.
        float const root = std::sqrt(static_cast<float>(width_));
        float largest = -std::numeric_limits<float>::infinity();
        Dots(query, keys, probabilities);
        for (std::size_t entity = 0; entity < capacity_; ++entity)
        {
            float score = probabilities[entity] / root;
            if (mask[entity] == 0)
            {
                score += *fill_;
            }
            probabilities[entity] = score;
            largest = std::max(largest, score);
        }
        float denominator = 0.F;
        for (std::size_t entity = 0; entity < capacity_; ++entity)
        {
            probabilities[entity] = std::exp(probabilities[entity] - largest);
            denominator += probabilities[entity];
        }
        for (std::size_t entity = 0; entity < capacity_; ++entity)
        {
            probabilities[entity] /= denominator;
        }
        Average(probabilities, set, nullptr, output);
        return capacity_;
    }

    /** @brief Gradients of one row that had entities taking part; its gradient buffers are zero. */
    void BackwardRow(std::size_t row, float const* outputGradient) noexcept
    {
        std::size_t const setSize = capacity_ * width_;
        float const* const query = lastQuery_ + row * width_;
        float const* const keys = lastKeys_ + row * setSize;
        float const* const set = lastSet_ + row * setSize;
        // With a fill value every entity took part in the softmax.
        std::uint8_t const* const mask = fill_ ? everyEntity_.data() : lastMask_ + row * capacity_;
        float const* const probabilities = &probabilities_[row * capacity_];
        float* const queryGradient = &queryGradient_[row * width_];
        float* const setGradient = &setGradient_[row * setSize];
        float* const keyGradient = lastKeys_ == lastSet_ ? setGradient : &keyGradient_[row * setSize];
        float const scale = 1.F / std::sqrt(static_cast<float>(width_));
        // d out / d p_i = v_i; through the softmax: d s_i = p_i (g . v_i - sum_j p_j g . v_j).
        float* const scores = &scoreGradient_[row * capacity_];
        Dots(outputGradient, set, scores);
        float expected = 0.F;
        for (std::size_t entity = 0; entity < capacity_; ++entity)
        {
            if (mask[entity] != 0)
            {
                expected += probabilities[entity] * scores[entity];
            }
        }
        for (std::size_t entity = 0; entity < capacity_; ++entity)
        {
            scores[entity] = probabilities[entity] * (scores[entity] - expected) * scale;
        }
        kernels::Table const& loops = kernels::Active();
        detail::ForEachRun(mask, capacity_, [&](std::size_t first, std::size_t last) noexcept {
            loops.addProduct(probabilities + first, 1, 0, last - first, outputGradient, 1, width_,
                setGradient + first * width_);
            loops.addProduct(scores + first, 1, 0, last - first, query, 1, width_, keyGradient + first * width_);
            loops.addProduct(scores + first, 0, 1, 1, keys + first * width_, last - first, width_, queryGradient);
        });
    }

    std::size_t capacity_;
    std::size_t width_;
    std::optional<float> fill_;
    /** @brief The mask of a filled attention's backward: every entity took part. */
    std::vector<std::uint8_t> everyEntity_;
    std::size_t reservedRows_ = 1;
    /** @brief Rows of the last Forward. */
    std::size_t rows_ = 0;
    std::vector<float> probabilities_;
    /** @brief Scratch of Backward: the gradient of every score, [reserved rows x capacity]. */
    std::vector<float> scoreGradient_;
    /** @brief Entities that took part in the softmax of each row of the last Forward. */
    std::vector<std::size_t> present_;
    std::vector<float> output_;
    std::vector<float> queryGradient_;
    std::vector<float> setGradient_;
    std::vector<float> keyGradient_;
    float const* lastQuery_ = nullptr;
    float const* lastKeys_ = nullptr;
    float const* lastSet_ = nullptr;
    std::uint8_t const* lastMask_ = nullptr;
};

/** @brief Reduction of a masked pool. */
enum class PoolMode : std::uint8_t
{
    Mean,
    Max,
};

/**
 * @brief Mean or maximum over the present entities, per feature; zeros for an empty set.
 * @details A maximum with a fill value counts absent entities as that value (masked_fill
 * before the max): the maximum of the present ones, or the fill for an empty set.
 */
class MaskedPool final
{
public:
    MaskedPool(std::size_t capacity, std::size_t width, PoolMode mode, std::optional<float> fill = std::nullopt)
        : capacity_(capacity), width_(width), mode_(mode), fill_(fill)
    {
        if (capacity == 0 || width == 0)
        {
            throw std::invalid_argument("PPOKit pooling: sizes must be positive");
        }
        if (fill && mode != PoolMode::Max)
        {
            throw std::invalid_argument("PPOKit pooling: a fill value applies to a maximum only");
        }
        Reserve(1);
    }

    /** @brief Storage for passes of up to `rows` sets (one after construction); forgets the last pass. */
    void Reserve(std::size_t rows)
    {
        reservedRows_ = detail::RequireRows(rows);
        rows_ = 0;
        present_.assign(rows, 0);
        output_.assign(rows * width_, 0.F);
        inputGradient_.assign(rows * capacity_ * width_, 0.F);
    }

    /**
     * @param set `rows` sets [capacity x width], one after the other, with their masks.
     * @param mask One flag per entity of each set, nonzero when present.
     * @param rows Number of sets, at most the rows given to Reserve.
     * @return The pooled values, [reserved rows x width].
     */
    std::vector<float> const& Forward(float const* set, std::uint8_t const* mask, std::size_t rows = 1)
    {
        detail::RequireReservedRows(rows, reservedRows_);
        lastSet_ = set;
        lastMask_ = mask;
        rows_ = rows;
        for (std::size_t row = 0; row < rows; ++row)
        {
            ForwardRow(set + row * capacity_ * width_, mask + row * capacity_, present_[row], &output_[row * width_]);
        }
        return output_;
    }

    /** @param outputGradient One gradient row per row of the last Forward. */
    std::vector<float> const& Backward(float const* outputGradient)
    {
        std::size_t const setSize = capacity_ * width_;
        std::fill(inputGradient_.begin(), inputGradient_.begin() + rows_ * setSize, 0.F);
        for (std::size_t row = 0; row < rows_; ++row)
        {
            if (present_[row] != 0)
            {
                BackwardRow(row, outputGradient + row * width_, &inputGradient_[row * setSize]);
            }
        }
        return inputGradient_;
    }

private:
    /** @brief Pools one set; `present` receives its number of present entities. */
    void ForwardRow(float const* set, std::uint8_t const* mask, std::size_t& present, float* output) const noexcept
    {
        present = 0;
        for (std::size_t entity = 0; entity < capacity_; ++entity)
        {
            present += mask[entity] != 0 ? 1 : 0;
        }
        std::fill(output, output + width_, fill_.value_or(0.F));
        if (present == 0)
        {
            return;
        }
        // Entity after entity, for every feature together: the features are independent.
        if (mode_ == PoolMode::Max && !fill_)
        {
            std::fill(output, output + width_, -std::numeric_limits<float>::infinity());
        }
        for (std::size_t entity = 0; entity < capacity_; ++entity)
        {
            if (mask[entity] == 0)
            {
                continue;
            }
            float const* const values = set + entity * width_;
            for (std::size_t d = 0; d < width_; ++d)
            {
                output[d] = mode_ == PoolMode::Mean ? output[d] + values[d] : std::max(output[d], values[d]);
            }
        }
        if (mode_ == PoolMode::Mean)
        {
            for (std::size_t d = 0; d < width_; ++d)
            {
                output[d] /= static_cast<float>(present);
            }
        }
    }

    /** @brief Gradient of one set that has present entities; its gradient buffer is zero. */
    void BackwardRow(std::size_t row, float const* outputGradient, float* inputGradient) const noexcept
    {
        float const* const set = lastSet_ + row * capacity_ * width_;
        std::uint8_t const* const mask = lastMask_ + row * capacity_;
        for (std::size_t d = 0; d < width_; ++d)
        {
            if (mode_ == PoolMode::Max)
            {
                DistributeMaxGradient(set, mask, output_[row * width_ + d], d, outputGradient[d], inputGradient);
                continue;
            }
            float const share = outputGradient[d] / static_cast<float>(present_[row]);
            for (std::size_t entity = 0; entity < capacity_; ++entity)
            {
                if (mask[entity] != 0)
                {
                    inputGradient[entity * width_ + d] = share;
                }
            }
        }
    }

    /**
     * @brief Shares the gradient of a maximum equally between the entities that reach it.
     * @param best The maximum of feature `d`, as Forward output it.
     * @details Ties are exact (several entities saturating tanh, or duplicates); sharing
     * gives the mean subgradient, as the hand-written Blue attention does.
     */
    void DistributeMaxGradient(float const* set, std::uint8_t const* mask, float best, std::size_t d, float gradient,
        float* inputGradient) const noexcept
    {
        std::size_t ties = 0;
        for (std::size_t entity = 0; entity < capacity_; ++entity)
        {
            ties += mask[entity] != 0 && set[entity * width_ + d] == best ? 1 : 0;
        }
        for (std::size_t entity = 0; entity < capacity_; ++entity)
        {
            if (mask[entity] != 0 && set[entity * width_ + d] == best)
            {
                inputGradient[entity * width_ + d] = gradient / static_cast<float>(ties);
            }
        }
    }

    std::size_t capacity_;
    std::size_t width_;
    PoolMode mode_;
    std::optional<float> fill_;
    std::size_t reservedRows_ = 1;
    /** @brief Rows of the last Forward. */
    std::size_t rows_ = 0;
    /** @brief Present entities of each set of the last Forward. */
    std::vector<std::size_t> present_;
    std::vector<float> output_;
    std::vector<float> inputGradient_;
    float const* lastSet_ = nullptr;
    std::uint8_t const* lastMask_ = nullptr;
};

/** @brief What a convolution reads beyond the borders of its input. */
enum class ConvPadding : std::uint8_t
{
    /** @brief Nothing: the kernel stays inside, the output is `kernel - 1` positions shorter. */
    None,
    /** @brief Zeros: `kernel - 1` positions in all, so that a stride of 1 keeps the length. */
    Zero,
    /** @brief The other end of the input (a ring, e.g. a lidar in azimuth); a stride of 1 keeps the length. */
    Circular,
};

/** @brief Positions a padding adds before the first position of the input; `kernel` is at least 1. */
inline std::size_t ConvPaddingBefore(std::size_t kernel, ConvPadding padding) noexcept
{
    return padding == ConvPadding::None ? 0 : (kernel - 1) / 2;
}

/** @brief Positions a padding adds after the last position of the input; `kernel` is at least 1. */
inline std::size_t ConvPaddingAfter(std::size_t kernel, ConvPadding padding) noexcept
{
    return padding == ConvPadding::None ? 0 : kernel - 1 - ConvPaddingBefore(kernel, padding);
}

/**
 * @brief Output positions of a convolution along one axis of `length` positions.
 * @details `kernel` and `stride` are positive and `kernel <= length`.
 */
inline std::size_t ConvOutputLength(std::size_t length, std::size_t kernel, std::size_t stride,
    ConvPadding padding) noexcept
{
    std::size_t const padded = length + ConvPaddingBefore(kernel, padding) + ConvPaddingAfter(kernel, padding);
    return (padded - kernel) / stride + 1;
}

namespace detail {

/**
 * @brief Copies a line of `length` values between its padding: `before` values, the line, `after` values.
 * @details The borders are zeros, or the other end of the line for a circular padding
 * (`before` and `after` are then at most `length`).
 */
inline void PadLine(float const* line, std::size_t length, std::size_t before, std::size_t after, ConvPadding padding,
    float* padded) noexcept
{
    std::copy(line, line + length, padded + before);
    if (padding == ConvPadding::Circular)
    {
        std::copy(line + length - before, line + length, padded);
        std::copy(line, line + after, padded + before + length);
        return;
    }
    std::fill(padded, padded + before, 0.F);
    std::fill(padded + before + length, padded + before + length + after, 0.F);
}

/**
 * @brief Gradient of PadLine: writes the gradient of the line from that of its padded copy.
 * @details A circular border is a second reading of a value of the line: its gradient is added.
 */
inline void UnpadLine(float const* paddedGradient, std::size_t length, std::size_t before, std::size_t after,
    ConvPadding padding, float* lineGradient) noexcept
{
    std::copy(paddedGradient + before, paddedGradient + before + length, lineGradient);
    if (padding != ConvPadding::Circular)
    {
        return;
    }
    for (std::size_t index = 0; index < before; ++index)
    {
        lineGradient[length - before + index] += paddedGradient[index];
    }
    for (std::size_t index = 0; index < after; ++index)
    {
        lineGradient[index] += paddedGradient[before + length + index];
    }
}

} // namespace detail

/** @brief What a convolution over a grid reads beyond its four sides. */
enum class GridPadding : std::uint8_t
{
    /** @brief Nothing: the kernel stays inside, the output loses `kernel - 1` rows and columns. */
    None,
    /** @brief Zeros on the four sides: a stride of 1 keeps the height and the width. */
    Zero,
    /**
     * @brief The columns form a ring (e.g. the azimuth of a lidar) and the rows are padded
     *        with zeros (its elevation layers); a stride of 1 keeps the height and the width.
     */
    CircularWidth,
};

/** @brief Padding of a grid along its height, above and below its rows. */
inline ConvPadding VerticalPadding(GridPadding padding) noexcept
{
    return padding == GridPadding::None ? ConvPadding::None : ConvPadding::Zero;
}

/** @brief Padding of a grid along its width, before and after its columns. */
inline ConvPadding HorizontalPadding(GridPadding padding) noexcept
{
    switch (padding)
    {
    case GridPadding::Zero:
        return ConvPadding::Zero;
    case GridPadding::CircularWidth:
        return ConvPadding::Circular;
    case GridPadding::None:
        break;
    }
    return ConvPadding::None;
}

namespace detail {

/** @brief The sizes of a convolution over grids `[channels x height x width]`; a line is a grid of height 1. */
struct ConvolutionShape final
{
    std::size_t channels;
    std::size_t height;
    std::size_t width;
    std::size_t filters;
    std::size_t kernelHeight;
    std::size_t kernelWidth;
    std::size_t stride;
    ConvPadding vertical;
    ConvPadding horizontal;
};

/**
 * @brief The convolution of Conv1d and Conv2d.
 * @details The borders are handled once per row of the batch, by copying it between its padding.
 * Every output position starts from the bias of its filter and adds its terms channel after channel,
 * kernel row after kernel row, kernel column after kernel column. The gradient of a weight adds up
 * a line of positions, then the lines, then the rows; that of an input value sums over the filters,
 * then over the weights that read it. kernels::FilterBlock filters are computed together.
 */
class Convolution final
{
public:
    Convolution(ConvolutionShape const& shape, Activation activation)
        : shape_(shape), activation_(activation), top_(ConvPaddingBefore(shape.kernelHeight, shape.vertical)),
          left_(ConvPaddingBefore(shape.kernelWidth, shape.horizontal)),
          right_(ConvPaddingAfter(shape.kernelWidth, shape.horizontal)),
          paddedHeight_(shape.height + top_ + ConvPaddingAfter(shape.kernelHeight, shape.vertical)),
          paddedWidth_(shape.width + left_ + right_),
          outputHeight_(ConvOutputLength(shape.height, shape.kernelHeight, shape.stride, shape.vertical)),
          outputWidth_(ConvOutputLength(shape.width, shape.kernelWidth, shape.stride, shape.horizontal)),
          inputs_(CheckedProduct(CheckedProduct(shape.channels, shape.height), shape.width)),
          paddedSize_(CheckedProduct(CheckedProduct(shape.channels, paddedHeight_), paddedWidth_)),
          outputs_(CheckedProduct(CheckedProduct(shape.filters, outputHeight_), outputWidth_)),
          taps_(CheckedProduct(shape.kernelHeight, shape.kernelWidth)),
          blocks_((shape.filters - 1) / kernels::FilterBlock + 1),
          weights_(CheckedProduct(CheckedProduct(shape.filters, shape.channels), taps_)), biases_(shape.filters)
    {
        if (paddedSize_ > std::numeric_limits<std::uint32_t>::max()
            || outputs_ > std::numeric_limits<std::uint32_t>::max())
        {
            throw std::invalid_argument("PPOKit graph: a convolution of more than 4 billion values");
        }
        std::size_t const weights = shape_.channels * taps_;
        packedWeights_.assign(CheckedProduct(CheckedProduct(blocks_, weights), kernels::FilterBlock), 0.F);
        packedGradients_.assign(packedWeights_.size(), 0.F);
        packedBiases_.assign(blocks_ * kernels::FilterBlock, 0.F);
        for (std::size_t tap = 0; tap < weights; ++tap)
        {
            std::size_t const channel = tap / taps_;
            std::size_t const line = tap % taps_ / shape_.kernelWidth;
            tapOffsets_.push_back(static_cast<std::uint32_t>(
                (channel * paddedHeight_ + line) * paddedWidth_ + tap % shape_.kernelWidth));
        }
        positions_.reserve(Area());
        for (std::size_t line = 0; line < outputHeight_; ++line)
        {
            for (std::size_t column = 0; column < outputWidth_; ++column)
            {
                positions_.push_back(
                    static_cast<std::uint32_t>((line * paddedWidth_ + column) * shape_.stride));
            }
        }
        ListReaders();
        Reserve(1);
    }

    /** @brief Weights and biases uniform in +/- 1 / sqrt(weights of a filter), the fan-in rule of Dense. */
    template<typename Engine>
    void Initialize(Engine& rng)
    {
        float const bound = 1.F / std::sqrt(static_cast<float>(shape_.channels * taps_));
        std::uniform_real_distribution<float> uniform(-bound, bound);
        for (float& weight : weights_.value)
        {
            weight = uniform(rng);
        }
        for (float& bias : biases_.value)
        {
            bias = uniform(rng);
        }
    }

    std::size_t Inputs() const noexcept { return inputs_; }
    std::size_t Outputs() const noexcept { return outputs_; }

    /** @brief Floats per row in the pass buffers, excluding the row-independent weights and indices. */
    std::uint64_t PassSize() const noexcept
    {
        return (std::uint64_t{padded_.size()} + preActivation_.size() + output_.size() + inputGradient_.size()
                   + delta_.size() + packedDelta_.size() + paddedGradient_.size())
            / reservedRows_;
    }

    /** @brief Storage for passes of up to `rows` rows; forgets the last pass. */
    void Reserve(std::size_t rows)
    {
        reservedRows_ = RequireRows(rows);
        rows_ = 0;
        // The rows above and below the grids stay zero: only the grids are written afterwards.
        padded_.assign(inference_ && paddedSize_ == inputs_ ? 0 : CheckedProduct(rows, paddedSize_), 0.F);
        std::size_t const values = CheckedProduct(rows, outputs_);
        // Only GELU needs the original sum. For ReLU, leaky ReLU and ELU the output
        // is positive exactly when the sum was positive. The other slopes use the output.
        output_.assign(values, 0.F);
        if (inference_) return;
        preActivation_.assign(activation_ == Activation::Gelu ? values : 0, 0.F);
        inputGradient_.assign(CheckedProduct(rows, inputs_), 0.F);
        delta_.assign(values, 0.F);
        packedDelta_.assign(CheckedProduct(rows, PackedOutputs()), 0.F);
        paddedGradient_.assign(skipInputGradient_ || paddedSize_ == inputs_ ? 0 : padded_.size(), 0.F);
    }

    std::vector<float> const& Forward(float const* input, std::size_t rows)
    {
        RequireReservedRows(rows, reservedRows_);
        rows_ = rows;
        Parallel* threads = ParallelFor(Work());
        PackWeights();
        // A single large image can fill the pass. Share its output positions instead of rows.
        if (rows == 1)
        {
            // RunRanges forms positions * shares before dividing, which can overflow on 32-bit hosts.
            if (threads != nullptr && Area() > std::numeric_limits<std::size_t>::max() / threads->Shares())
                threads = nullptr;
            ForwardRow(input, 0, threads);
            return output_;
        }
        Share(threads, rows, [this, input](std::size_t first, std::size_t last) noexcept {
            for (std::size_t row = first; row < last; ++row)
            {
                ForwardRow(input + row * inputs_, row, nullptr);
            }
        });
        return output_;
    }

    std::vector<float> const& Backward(float const* outputGradient)
    {
        if (inference_) throw std::logic_error("PPOKit graph: cannot train an inference-only convolution");
        Parallel* const threads = ParallelFor(Work());
        if (!skipInputGradient_)
        {
            PackChannels();
        }
        Share(rows_ > 1 ? threads : nullptr, rows_, [this, outputGradient](std::size_t first, std::size_t last) noexcept {
            for (std::size_t row = first; row < last; ++row)
            {
                BackwardRow(outputGradient + row * outputs_, row);
            }
        });
        Share(threads, blocks_ * TapGroups(), [this](std::size_t first, std::size_t last) noexcept {
            for (std::size_t item = first; item < last; ++item)
            {
                AccumulateGroup(item / TapGroups(), item % TapGroups());
            }
        });
        return inputGradient_;
    }

    /** @brief Backward leaves d input at zero from now on: nobody reads it (Graph::SkipInputGradients). */
    void SkipInputGradient() noexcept
    {
        if (skipInputGradient_) return;
        skipInputGradient_ = true;
        // A first layer never needs the inverse mapping from pixels to filter taps.
        std::vector<std::uint32_t>().swap(firstReader_);
        std::vector<std::uint32_t>().swap(readers_);
        std::vector<float>().swap(channelWeights_);
        std::vector<float>().swap(paddedGradient_);
        std::fill(inputGradient_.begin(), inputGradient_.end(), 0.F);
    }

    /** @brief Permanently release training storage for a policy or target that is only played. */
    void PrepareForInference() noexcept
    {
        inference_ = true;
        SkipInputGradient();
        if (paddedSize_ == inputs_) std::vector<float>().swap(padded_);
        std::vector<float>().swap(preActivation_);
        std::vector<float>().swap(inputGradient_);
        std::vector<float>().swap(delta_);
        std::vector<float>().swap(packedDelta_);
        std::vector<float>().swap(packedGradients_);
    }

    Parameter& Weights() noexcept { return weights_; }
    Parameter& Biases() noexcept { return biases_; }

private:
    /** @brief Weights of a filter whose gradients one thread computes before it takes others. */
    static constexpr std::size_t TapsPerGroup = 16;

    std::size_t TapGroups() const noexcept { return (shape_.channels * taps_ - 1) / TapsPerGroup + 1; }
    std::size_t Area() const noexcept { return outputHeight_ * outputWidth_; }
    std::size_t PackedOutputs() const noexcept { return SaturatedProduct(blocks_ * kernels::FilterBlock, Area()); }
    /** @brief The channels, rounded up to whole vectors. */
    std::size_t ChannelStep() const noexcept
    {
        return (shape_.channels + kernels::FilterBlock - 1) / kernels::FilterBlock * kernels::FilterBlock;
    }
    std::size_t FiltersOf(std::size_t block) const noexcept
    {
        return std::min(kernels::FilterBlock, shape_.filters - block * kernels::FilterBlock);
    }
    std::size_t Work() const noexcept { return SaturatedProduct(rows_ * outputs_, shape_.channels * taps_); }
    kernels::ConvolutionPlan Plan(std::size_t firstTap, std::size_t taps) const noexcept
    {
        return {tapOffsets_.data() + firstTap, taps, positions_.data(), outputHeight_, outputWidth_};
    }

    /** @brief For each cell of a padded grid, the weights that read it and the positions they read it for. */
    void ListReaders()
    {
        std::size_t const pairs = CheckedProduct(Area(), taps_);
        if (pairs > std::numeric_limits<std::uint32_t>::max())
        {
            throw std::invalid_argument("PPOKit graph: too many convolution input readers");
        }
        std::size_t const cells = paddedHeight_ * paddedWidth_;
        if (cells >= firstReader_.max_size()) throw std::length_error("PPOKit graph: too many convolution cells");
        firstReader_.reserve(cells + 1);
        readers_.reserve(CheckedProduct(2, pairs));
        firstReader_.push_back(0);
        // Only visit windows covering this cell. Descending window positions give
        // ascending tap indices, preserving the addition order of the input gradient.
        std::size_t const stride = shape_.stride;
        for (std::size_t y = 0; y < paddedHeight_; ++y)
        {
            std::size_t const lineEnd = std::min(outputHeight_, y / stride + 1);
            for (std::size_t x = 0; x < paddedWidth_; ++x)
            {
                std::size_t const columnEnd = std::min(outputWidth_, x / stride + 1);
                for (std::size_t line = lineEnd; line > 0;)
                {
                    --line;
                    std::size_t const down = y - line * stride;
                    if (down >= shape_.kernelHeight) break;
                    for (std::size_t column = columnEnd; column > 0;)
                    {
                        --column;
                        std::size_t const across = x - column * stride;
                        if (across >= shape_.kernelWidth) break;
                        readers_.push_back(static_cast<std::uint32_t>(down * shape_.kernelWidth + across));
                        readers_.push_back(static_cast<std::uint32_t>(line * outputWidth_ + column));
                    }
                }
                firstReader_.push_back(static_cast<std::uint32_t>(readers_.size() / 2));
            }
        }
        channelWeights_.assign(CheckedProduct(shape_.filters * taps_, ChannelStep()), 0.F);
    }

    /** @brief The weights by blocks of filters, `[blocks x taps x FilterBlock]`: they may have changed. */
    void PackWeights() noexcept
    {
        std::size_t const weights = shape_.channels * taps_;
        for (std::size_t filter = 0; filter < shape_.filters; ++filter)
        {
            std::size_t const lane = filter % kernels::FilterBlock;
            float* const packed = &packedWeights_[(filter - lane) * weights + lane];
            packedBiases_[filter] = biases_.value[filter];
            for (std::size_t tap = 0; tap < weights; ++tap)
            {
                packed[tap * kernels::FilterBlock] = weights_.value[filter * weights + tap];
            }
        }
    }

    /** @brief The weights with the channels side by side, `[filters x taps of a channel x channel step]`. */
    void PackChannels() noexcept
    {
        for (std::size_t filter = 0; filter < shape_.filters; ++filter)
        {
            for (std::size_t channel = 0; channel < shape_.channels; ++channel)
            {
                float const* const weights = &weights_.value[(filter * shape_.channels + channel) * taps_];
                for (std::size_t tap = 0; tap < taps_; ++tap)
                {
                    channelWeights_[(filter * taps_ + tap) * ChannelStep() + channel] = weights[tap];
                }
            }
        }
    }

    float const* InputGrid(float const* input, std::size_t row) noexcept
    {
        // With no borders to fill or backward pass to remember, read the source directly.
        if (padded_.empty()) return input;
        float* const padded = &padded_[row * paddedSize_];
        if (paddedSize_ == inputs_)
        {
            std::copy_n(input, inputs_, padded);
        }
        else
        {
            for (std::size_t channel = 0; channel < shape_.channels; ++channel)
            {
                for (std::size_t line = 0; line < shape_.height; ++line)
                {
                    PadLine(input + (channel * shape_.height + line) * shape_.width, shape_.width, left_, right_,
                        shape_.horizontal, padded + (channel * paddedHeight_ + top_ + line) * paddedWidth_);
                }
            }
        }
        return padded;
    }

    void ForwardRow(float const* input, std::size_t row, Parallel* threads) noexcept
    {
        float const* const padded = InputGrid(input, row);
        float* const output = &output_[row * outputs_];
        float* const sums = preActivation_.empty() ? output : &preActivation_[row * outputs_];
        Share(threads, Area(), [this, padded, sums](std::size_t first, std::size_t last) noexcept {
            std::size_t const weights = shape_.channels * taps_;
            auto plan = Plan(0, weights);
            plan.first = first;
            plan.end = last;
            for (std::size_t block = 0; block < blocks_; ++block)
            {
                kernels::Active().convolve(plan, padded, &packedWeights_[block * weights * kernels::FilterBlock],
                    &packedBiases_[block * kernels::FilterBlock], FiltersOf(block),
                    sums + block * kernels::FilterBlock * Area());
            }
        });
        if (activation_ == Activation::Identity) return;
        if (activation_ == Activation::Relu)
        {
            kernels::Active().rectify(sums, outputs_, output);
            return;
        }
        for (std::size_t index = 0; index < outputs_; ++index)
        {
            output[index] = Activate(activation_, sums[index]);
        }
    }

    /** @brief Of one row: d pre-activation, by filters and by blocks of filters, and d input. */
    void BackwardRow(float const* outputGradient, std::size_t row) noexcept
    {
        float* const delta = &delta_[row * outputs_];
        float const* const output = &output_[row * outputs_];
        if (activation_ == Activation::Relu)
        {
            kernels::Active().rectifyGradient(output, outputGradient, outputs_, delta);
        }
        else
        {
            float const* const sums = preActivation_.empty() ? output : &preActivation_[row * outputs_];
            for (std::size_t index = 0; index < outputs_; ++index)
            {
                delta[index] = outputGradient[index] * ActivationSlope(activation_, sums[index], output[index]);
            }
        }
        float* const packed = &packedDelta_[row * PackedOutputs()];
        // Complete the cache lines of a tile before advancing to the next positions.
        constexpr std::size_t Tile = 128;
        for (std::size_t first = 0; first < Area(); first += Tile)
        {
            std::size_t const end = std::min(first + Tile, Area());
            for (std::size_t filter = 0; filter < shape_.filters; ++filter)
            {
                std::size_t const lane = filter % kernels::FilterBlock;
                for (std::size_t position = first; position < end; ++position)
                {
                    packed[(filter - lane) * Area() + position * kernels::FilterBlock + lane]
                        = delta[filter * Area() + position];
                }
            }
        }
        if (skipInputGradient_)
        {
            return;
        }
        float* const padded = paddedSize_ == inputs_ ? &inputGradient_[row * inputs_]
                                                     : &paddedGradient_[row * paddedSize_];
        kernels::Active().convolutionInputs({firstReader_.data(), readers_.data(), paddedHeight_ * paddedWidth_},
            channelWeights_.data(), taps_, ChannelStep(), shape_.filters, delta, Area(), shape_.channels, padded);
        if (paddedSize_ == inputs_) return;
        // The gradient of the zero rows above and below a grid is dropped; circular columns add theirs.
        for (std::size_t channel = 0; channel < shape_.channels; ++channel)
        {
            for (std::size_t line = 0; line < shape_.height; ++line)
            {
                UnpadLine(padded + (channel * paddedHeight_ + top_ + line) * paddedWidth_, shape_.width, left_, right_,
                    shape_.horizontal, &inputGradient_[row * inputs_ + (channel * shape_.height + line) * shape_.width]);
            }
        }
    }

    /** @brief The gradients of TapsPerGroup weights of a block of filters, over every row; the biases with the first. */
    void AccumulateGroup(std::size_t block, std::size_t group) noexcept
    {
        std::size_t const weights = shape_.channels * taps_;
        std::size_t const firstTap = group * TapsPerGroup;
        std::size_t const taps = std::min(TapsPerGroup, weights - firstTap);
        std::size_t const firstFilter = block * kernels::FilterBlock;
        float* const packed = &packedGradients_[(block * weights + firstTap) * kernels::FilterBlock];
        for (std::size_t lane = 0; lane < FiltersOf(block); ++lane)
        {
            for (std::size_t tap = 0; tap < taps; ++tap)
            {
                packed[tap * kernels::FilterBlock + lane]
                    = weights_.gradient[(firstFilter + lane) * weights + firstTap + tap];
            }
        }
        for (std::size_t row = 0; row < rows_; ++row)
        {
            float const* const delta = &packedDelta_[row * PackedOutputs() + firstFilter * Area()];
            kernels::Active().convolutionWeights(Plan(firstTap, taps), &padded_[row * paddedSize_], delta, packed);
            if (group == 0)
            {
                AccumulateBiasesOf(block, delta);
            }
        }
        for (std::size_t lane = 0; lane < FiltersOf(block); ++lane)
        {
            for (std::size_t tap = 0; tap < taps; ++tap)
            {
                weights_.gradient[(firstFilter + lane) * weights + firstTap + tap]
                    = packed[tap * kernels::FilterBlock + lane];
            }
        }
    }

    /** @brief Adds to the biases of a block the sum of one row over its positions. */
    void AccumulateBiasesOf(std::size_t block, float const* delta) noexcept
    {
        float sums[kernels::FilterBlock] = {};
        for (std::size_t position = 0; position < Area(); ++position)
        {
            for (std::size_t lane = 0; lane < kernels::FilterBlock; ++lane)
            {
                sums[lane] += delta[position * kernels::FilterBlock + lane];
            }
        }
        for (std::size_t lane = 0; lane < FiltersOf(block); ++lane)
        {
            biases_.gradient[block * kernels::FilterBlock + lane] += sums[lane];
        }
    }

    ConvolutionShape shape_;
    Activation activation_;
    /** @brief Rows above a grid, columns before and after it, its padded size and that of an output. */
    std::size_t top_;
    std::size_t left_;
    std::size_t right_;
    std::size_t paddedHeight_;
    std::size_t paddedWidth_;
    std::size_t outputHeight_;
    std::size_t outputWidth_;
    /** @brief Values of one row: its input, its padded grids and its output. */
    std::size_t inputs_;
    std::size_t paddedSize_;
    std::size_t outputs_;
    /** @brief Weights of a filter for one channel, and blocks of filters. */
    std::size_t taps_;
    std::size_t blocks_;
    /** @brief [filters x channels x kernel height x kernel width] and [filters]. */
    Parameter weights_;
    Parameter biases_;
    bool skipInputGradient_ = false;
    bool inference_ = false;
    std::vector<std::uint32_t> tapOffsets_;
    std::vector<std::uint32_t> positions_;
    std::vector<std::uint32_t> firstReader_;
    std::vector<std::uint32_t> readers_;
    /** @brief The parameters in the order the loops read them, and the gradients of the weights. */
    std::vector<float> packedWeights_;
    std::vector<float> packedBiases_;
    std::vector<float> packedGradients_;
    std::vector<float> channelWeights_;
    std::size_t reservedRows_ = 1;
    /** @brief Rows of the last Forward. */
    std::size_t rows_ = 0;
    /** @brief The grids of the last Forward between their padding, [rows x channels x padded height x padded width]. */
    std::vector<float> padded_;
    std::vector<float> preActivation_;
    std::vector<float> output_;
    std::vector<float> inputGradient_;
    /** @brief Scratch of Backward, per row: d pre-activation in both orders, and d padded grids. */
    std::vector<float> delta_;
    std::vector<float> packedDelta_;
    std::vector<float> paddedGradient_;
};

} // namespace detail

/**
 * @brief Convolution along a line: y[f][p] = activation(b[f] + sum_c sum_k W[f][c][k] x[c][p * stride + k]).
 * @details The input holds its channels one after the other, `[channels x length]`, e.g. the
 * ranges of a lidar, then their kinds; the output holds its filters one after the other,
 * `[filters x output length]`, so that a convolution reads the output of another with
 * `channels` equal to its `filters`. x is the input between its padding (ConvPadding).
 */
class Conv1d final
{
public:
    Conv1d(std::size_t channels, std::size_t length, std::size_t filters, std::size_t kernel, std::size_t stride,
        ConvPadding padding, Activation activation)
        : convolution_(Checked(channels, length, filters, kernel, stride, padding), activation)
    {
    }

    /** @brief Weights and biases uniform in +/- 1 / sqrt(channels x kernel), the fan-in rule of Dense. */
    template<typename Engine>
    void Initialize(Engine& rng)
    {
        convolution_.Initialize(rng);
    }

    /** @brief Values of one input row: channels x length. */
    std::size_t Inputs() const noexcept { return convolution_.Inputs(); }
    /** @brief Values of one output row: filters x output length. */
    std::size_t Outputs() const noexcept { return convolution_.Outputs(); }
    std::uint64_t PassSize() const noexcept { return convolution_.PassSize(); }

    /** @brief Storage for passes of up to `rows` rows (one after construction); forgets the last pass. */
    void Reserve(std::size_t rows) { convolution_.Reserve(rows); }

    /**
     * @brief Forward pass on `rows` input rows `[channels x length]`, one after the other.
     * @return [reserved rows x filters x output length]; the first `rows` rows are those of this pass.
     */
    std::vector<float> const& Forward(float const* input, std::size_t rows = 1)
    {
        return convolution_.Forward(input, rows);
    }

    /**
     * @brief Backward pass of the last Forward: accumulates parameter gradients row after row.
     * @param outputGradient One gradient row per row of the last Forward.
     * @return d input, [reserved rows x channels x length].
     */
    std::vector<float> const& Backward(float const* outputGradient) { return convolution_.Backward(outputGradient); }
    void SkipInputGradient() noexcept { convolution_.SkipInputGradient(); }
    void PrepareForInference() noexcept { convolution_.PrepareForInference(); }

    /** @brief [filters x channels x kernel] and [filters]. */
    Parameter& Weights() noexcept { return convolution_.Weights(); }
    Parameter& Biases() noexcept { return convolution_.Biases(); }

private:
    static detail::ConvolutionShape Checked(std::size_t channels, std::size_t length, std::size_t filters,
        std::size_t kernel, std::size_t stride, ConvPadding padding)
    {
        if (channels == 0 || length == 0 || filters == 0 || kernel == 0 || stride == 0)
        {
            throw std::invalid_argument("PPOKit conv1d: sizes must be positive");
        }
        if (kernel > length)
        {
            throw std::invalid_argument("PPOKit conv1d: a kernel of " + std::to_string(kernel)
                + " is longer than the " + std::to_string(length) + " position(s) of each channel");
        }
        return {channels, 1, length, filters, 1, kernel, stride, ConvPadding::None, padding};
    }

    detail::Convolution convolution_;
};

/**
 * @brief Convolution over a grid:
 *        y[f][i][j] = activation(b[f] + sum_c sum_u sum_v W[f][c][u][v] x[c][i * stride + u][j * stride + v]).
 * @details The input holds its channels one after the other, each one row after row,
 * `[channels x height x width]`: an image, the last images of a video, or the ranges of a lidar
 * by elevation layer (rows) and azimuth (columns). The output holds its filters the same way,
 * `[filters x output height x output width]`, so that a convolution reads the output of another
 * with `channels` equal to its `filters`. The kernel is square; x is the input between its
 * padding (GridPadding).
 */
class Conv2d final
{
public:
    Conv2d(std::size_t channels, std::size_t height, std::size_t width, std::size_t filters, std::size_t kernel,
        std::size_t stride, GridPadding padding, Activation activation)
        : convolution_(Checked(channels, height, width, filters, kernel, stride, padding), activation)
    {
    }

    /** @brief Weights and biases uniform in +/- 1 / sqrt(channels x kernel x kernel), the fan-in rule of Dense. */
    template<typename Engine>
    void Initialize(Engine& rng)
    {
        convolution_.Initialize(rng);
    }

    /** @brief Values of one input row: channels x height x width. */
    std::size_t Inputs() const noexcept { return convolution_.Inputs(); }
    /** @brief Values of one output row: filters x output height x output width. */
    std::size_t Outputs() const noexcept { return convolution_.Outputs(); }
    std::uint64_t PassSize() const noexcept { return convolution_.PassSize(); }

    /** @brief Storage for passes of up to `rows` rows (one after construction); forgets the last pass. */
    void Reserve(std::size_t rows) { convolution_.Reserve(rows); }

    /**
     * @brief Forward pass on `rows` input rows `[channels x height x width]`, one after the other.
     * @return [reserved rows x filters x output height x output width]; the first `rows` rows are those of this pass.
     */
    std::vector<float> const& Forward(float const* input, std::size_t rows = 1)
    {
        return convolution_.Forward(input, rows);
    }

    /**
     * @brief Backward pass of the last Forward: accumulates parameter gradients row after row.
     * @param outputGradient One gradient row per row of the last Forward.
     * @return d input, [reserved rows x channels x height x width].
     */
    std::vector<float> const& Backward(float const* outputGradient) { return convolution_.Backward(outputGradient); }
    void SkipInputGradient() noexcept { convolution_.SkipInputGradient(); }
    void PrepareForInference() noexcept { convolution_.PrepareForInference(); }

    /** @brief [filters x channels x kernel x kernel] and [filters]. */
    Parameter& Weights() noexcept { return convolution_.Weights(); }
    Parameter& Biases() noexcept { return convolution_.Biases(); }

private:
    static detail::ConvolutionShape Checked(std::size_t channels, std::size_t height, std::size_t width,
        std::size_t filters, std::size_t kernel, std::size_t stride, GridPadding padding)
    {
        if (channels == 0 || height == 0 || width == 0 || filters == 0 || kernel == 0 || stride == 0)
        {
            throw std::invalid_argument("PPOKit conv2d: sizes must be positive");
        }
        if (kernel > height || kernel > width)
        {
            throw std::invalid_argument("PPOKit conv2d: a kernel of " + std::to_string(kernel) + " x "
                + std::to_string(kernel) + " is larger than the grid of " + std::to_string(height) + " row(s) x "
                + std::to_string(width) + " column(s) of each channel");
        }
        return {channels, height, width, filters, kernel, kernel, stride, VerticalPadding(padding),
            HorizontalPadding(padding)};
    }

    detail::Convolution convolution_;
};

/**
 * @brief Gated recurrent unit: a block with a memory of `width` values, its state h.
 * @details One row computes the next state from an input x and the state h it starts from:
 *
 * @code
 * r  = sigmoid(Wxr x + bxr + Whr h + bhr)        reset gate
 * z  = sigmoid(Wxz x + bxz + Whz h + bhz)        update gate
 * n  = tanh(Wxn x + bxn + r * (Whn h + bhn))     candidate
 * h' = (1 - z) * n + z * h                       next state, the output of the row
 * @endcode
 *
 * (the convention of PyTorch's GRU). Input weights are `[3 x width x inputs]`, state weights
 * `[3 x width x width]`, biases `[3 x width]`, the three gates in the order r, z, n. The
 * state is not a parameter: the caller gives it (Forward's `states`) and reads the output.
 *
 * Sequences: a row either starts from a state the caller gives, taken as a constant, or
 * continues the row before it, whose output is then its state. Rows that continue one
 * another are the consecutive steps of one sequence: Backward sends the gradient of a row
 * back through the rows before it, up to the row that started the sequence (backpropagation
 * through time, truncated there). The batch rule of the other blocks therefore holds between
 * sequences and not between the rows of one: several sequences in a pass compute what they
 * compute one sequence at a time, bit for bit; the rows of a sequence depend on one another.
 * Parameter gradients accumulate sequence after sequence, each from its last row to its first.
 */
class Gru final
{
public:
    Gru(std::size_t inputs, std::size_t width)
        : inputs_(inputs), width_(width), gates_(inputs, width, detail::CheckedProduct(GateCount, width))
    {
        if (inputs == 0 || width == 0)
        {
            throw std::invalid_argument("PPOKit gru: sizes must be positive");
        }
        Reserve(1);
    }

    /** @brief Every weight and bias uniform in +/- 1 / sqrt(width), as PyTorch initializes a GRU. */
    template<typename Engine>
    void Initialize(Engine& rng)
    {
        float const bound = 1.F / std::sqrt(static_cast<float>(width_));
        std::uniform_real_distribution<float> uniform(-bound, bound);
        for (Parameter* const parameter : {&gates_.inputWeights, &gates_.stateWeights, &gates_.inputBiases, &gates_.stateBiases})
        {
            for (float& value : parameter->value)
            {
                value = uniform(rng);
            }
        }
    }

    std::size_t Inputs() const noexcept { return inputs_; }
    /** @brief Values of the state, which is also the output of a row. */
    std::size_t Width() const noexcept { return width_; }

    /** @brief Storage for passes of up to `rows` rows (one after construction); forgets the last pass. */
    void Reserve(std::size_t rows)
    {
        reservedRows_ = detail::RequireRows(rows);
        rows_ = 0;
        previous_.assign(rows * width_, 0.F);
        reset_.assign(rows * width_, 0.F);
        update_.assign(rows * width_, 0.F);
        candidate_.assign(rows * width_, 0.F);
        stateCandidate_.assign(rows * width_, 0.F);
        output_.assign(rows * width_, 0.F);
        inputGradient_.assign(rows * inputs_, 0.F);
        carried_.assign(rows * width_, 0.F);
        continues_.assign(rows, 0);
        starts_.reserve(rows + 1);
        starts_.assign(1, 0); // no sequence until a Forward
        gates_.Reserve(rows);
    }

    /**
     * @brief Forward pass on `rows` input rows; `input` must stay valid until Backward.
     * @param input `rows` input rows, one after the other.
     * @param states One pointer per row, or null. A row with a pointer starts from the `width`
     *        values found `stateOffset` values after it; a row with a null pointer continues
     *        the row before it. With `states` null every row starts from the zero state.
     * @param stateOffset Place of this block's state in the states the pointers lead to.
     * @param rows Rows of this pass, at most the rows given to Reserve.
     * @return The next state of every row, [reserved rows x width]; the first `rows` rows are
     *         those of this pass.
     * @throws std::invalid_argument when the first row continues a row that does not exist.
     */
    std::vector<float> const& Forward(float const* input, float const* const* states, std::size_t stateOffset,
        std::size_t rows = 1)
    {
        detail::RequireReservedRows(rows, reservedRows_);
        if (states != nullptr && states[0] == nullptr)
        {
            throw std::invalid_argument("PPOKit gru: the first row of a pass must start from a state");
        }
        lastInput_ = input;
        rows_ = rows;
        for (std::size_t row = 0; row < rows; ++row)
        {
            continues_[row] = states != nullptr && states[row] == nullptr ? 1 : 0;
        }
        detail::FindSequences(continues_, rows, starts_);
        // Threads share the sequences: the rows of one depend on one another.
        Parallel* const threads = rows > 1 ? ParallelFor(gates_.Work(rows)) : nullptr;
        gates_.Begin(input, rows, threads);
        detail::Share(threads, starts_.size() - 1, [=](std::size_t first, std::size_t last) noexcept {
            for (std::size_t row = starts_[first]; row < starts_[last]; ++row)
            {
                float* const previous = &previous_[row * width_];
                if (continues_[row] != 0)
                {
                    std::copy_n(&output_[(row - 1) * width_], width_, previous);
                }
                else if (states != nullptr)
                {
                    std::copy_n(states[row] + stateOffset, width_, previous);
                }
                else
                {
                    std::fill_n(previous, width_, 0.F);
                }
                ForwardRow(row);
            }
        });
        return output_;
    }

    /**
     * @brief Backward pass of the last Forward, through time inside each sequence.
     * @param outputGradient One gradient row per row of the last Forward.
     * @return d input, [reserved rows x inputs]. The state a sequence started from is a
     *         constant: it receives no gradient.
     */
    std::vector<float> const& Backward(float const* outputGradient)
    {
        Parallel* const threads = rows_ > 1 ? ParallelFor(gates_.Work(rows_)) : nullptr;
        detail::Share(threads, starts_.size() - 1, [this, outputGradient](std::size_t first, std::size_t last) noexcept {
            for (std::size_t sequence = first; sequence < last; ++sequence)
            {
                BackwardSequence(outputGradient, starts_[sequence], starts_[sequence + 1]);
            }
        });
        gates_.Accumulate(rows_, threads);
        return inputGradient_;
    }

    /** @brief Backward leaves d input at zero from now on: nobody reads it (Graph::SkipInputGradients). */
    void SkipInputGradient() noexcept { skipInputGradient_ = true; }

    /** @brief [3 x width x inputs]: the rows of the reset gate, then the update gate, then the candidate. */
    Parameter& InputWeights() noexcept { return gates_.inputWeights; }
    /** @brief [3 x width x width], in the same gate order. */
    Parameter& StateWeights() noexcept { return gates_.stateWeights; }
    /** @brief [3 x width]: the biases added to the input terms. */
    Parameter& InputBiases() noexcept { return gates_.inputBiases; }
    /** @brief [3 x width]: the biases added to the state terms. */
    Parameter& StateBiases() noexcept { return gates_.stateBiases; }

private:
    /** @brief The reset gate, the update gate and the candidate. */
    static constexpr std::size_t GateCount = 3;

    static float Sigmoid(float x) noexcept { return 1.F / (1.F + std::exp(-x)); }

    /** @brief The gates and the next state of one row, from its input and the state stored in previous_. */
    void ForwardRow(std::size_t row) noexcept
    {
        float const* const previous = &previous_[row * width_];
        float const* const inputTerms = gates_.InputTerms(row);
        float const* const stateTerms = gates_.StateTerms(row, previous);
        for (std::size_t unit = 0; unit < width_; ++unit)
        {
            std::size_t const at = row * width_ + unit;
            float const reset = Sigmoid(inputTerms[unit] + stateTerms[unit]);
            float const update = Sigmoid(inputTerms[width_ + unit] + stateTerms[width_ + unit]);
            float const stateCandidate = stateTerms[2 * width_ + unit];
            float const candidate = std::tanh(inputTerms[2 * width_ + unit] + reset * stateCandidate);
            reset_[at] = reset;
            update_[at] = update;
            stateCandidate_[at] = stateCandidate;
            candidate_[at] = candidate;
            output_[at] = (1.F - update) * candidate + update * previous[unit];
        }
    }

    /**
     * @brief Backward pass of the rows `first .. last` of one sequence, from its last row to its
     *        first: writes d input and keeps the gradient of every gate term for GateLayer::Accumulate.
     */
    void BackwardSequence(float const* outputGradient, std::size_t first, std::size_t last) noexcept
    {
        // The gradient of the state a row started from, for the row before it; of the row in progress.
        float* const carried = &carried_[first * width_];
        std::fill_n(carried, width_, 0.F);
        for (std::size_t row = last; row-- > first;)
        {
            std::size_t const slot = first + (last - 1 - row);
            float const* const previous = &previous_[row * width_];
            float* const inputDeltas = gates_.InputDeltas(slot);
            float* const stateDeltas = gates_.StateDeltas(slot);
            for (std::size_t unit = 0; unit < width_; ++unit)
            {
                std::size_t const at = row * width_ + unit;
                float const reset = reset_[at];
                float const update = update_[at];
                float const candidate = candidate_[at];
                // The state of a row is the output of the row before it: its gradient adds to that output's.
                float const total = outputGradient[at] + carried[unit];
                // h' = (1 - z) n + z h, n = tanh(a), a = ... + r q, q the state term of the candidate.
                float const dCandidate = total * (1.F - update) * (1.F - candidate * candidate);
                float const dReset = dCandidate * stateCandidate_[at] * reset * (1.F - reset);
                float const dUpdate = total * (previous[unit] - candidate) * update * (1.F - update);
                inputDeltas[unit] = dReset;
                stateDeltas[unit] = dReset;
                inputDeltas[width_ + unit] = dUpdate;
                stateDeltas[width_ + unit] = dUpdate;
                inputDeltas[2 * width_ + unit] = dCandidate;
                stateDeltas[2 * width_ + unit] = dCandidate * reset;
                carried[unit] = total * update;
            }
            gates_.Send(slot, lastInput_ + row * inputs_, previous,
                skipInputGradient_ ? nullptr : &inputGradient_[row * inputs_], carried);
        }
    }

    std::size_t inputs_;
    std::size_t width_;
    /** @brief The weights and biases, and the sums they make. */
    detail::GateLayer gates_;
    bool skipInputGradient_ = false;
    std::size_t reservedRows_ = 1;
    /** @brief Rows of the last Forward. */
    std::size_t rows_ = 0;
    float const* lastInput_ = nullptr;
    /** @brief Per row of the last Forward: the state it started from, its gates and its next state. */
    std::vector<float> previous_;
    std::vector<float> reset_;
    std::vector<float> update_;
    std::vector<float> candidate_;
    /** @brief Whn h + bhn of each row: the state term of the candidate, before the reset gate. */
    std::vector<float> stateCandidate_;
    std::vector<float> output_;
    std::vector<float> inputGradient_;
    /** @brief 1 for a row that continued the row before it. */
    std::vector<std::uint8_t> continues_;
    /** @brief First row of every sequence of the last Forward, then its rows. */
    std::vector<std::size_t> starts_;
    /** @brief Scratch of BackwardSequence, in the first row of each sequence. */
    std::vector<float> carried_;
};

} // namespace ppokit::graph
