// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/graph/blocks_extra.hpp
 * @brief Blocks added after the first version of the graph engine: layer normalization,
 *        embedding of category numbers, pooling over a grid, a recurrent memory (LSTM) and
 *        self-attention between the entities of a set.
 * @details They follow the rules of ppokit/graph/blocks.hpp. Each block owns its parameters
 * and the buffers of one pass, allocated in its constructor and by Reserve: Forward and
 * Backward never allocate. A pass takes `rows` rows, at most the rows reserved, and computes
 * what its rows compute one by one, in the same order, bit for bit: outputs, input gradients
 * and accumulated parameter gradients. Every sum is taken in index order, in single
 * precision, with functions of `<cmath>` only.
 * Their graph nodes are in ppokit/graph/nodes_extra.hpp. User guide: reference/blocks.md on the website.
 */
#pragma once

#include "ppokit/graph/blocks.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ppokit::graph {

/** @brief Epsilon of a layer normalization when network.json does not give one (as PyTorch). */
inline constexpr float DefaultLayerNormEpsilon = 1e-5F;

/**
 * @brief Layer normalization of a vector: y = gain * (x - mean) / sqrt(variance + epsilon) + bias.
 * @details Mean and variance are those of the `width` values of one row (the variance divides
 * by `width`, as torch.nn.LayerNorm); gain and bias are learned, one per value, and start at
 * one and zero, so that a new block only normalizes. Initialize draws nothing from the
 * generator. A row never depends on another row: unlike a batch normalization, the block
 * computes the same thing during collection, training and evaluation.
 */
class LayerNorm final
{
public:
    /**
     * @param width Values of a row, at least two: the normalization of one value is always zero.
     * @param epsilon Added to the variance, positive and finite: bounds the division for a
     *        constant row.
     */
    explicit LayerNorm(std::size_t width, float epsilon = DefaultLayerNormEpsilon)
        : width_(width), epsilon_(epsilon), gain_(width), bias_(width)
    {
        if (width < 2)
        {
            throw std::invalid_argument("PPOKit layer_norm: the input needs at least 2 values (it has "
                + std::to_string(width) + "): one value normalized alone is always zero");
        }
        if (!(epsilon > 0.F) || !std::isfinite(epsilon))
        {
            throw std::invalid_argument("PPOKit layer_norm: epsilon must be a positive number, e.g. 1e-5");
        }
        std::fill(gain_.value.begin(), gain_.value.end(), 1.F);
        Reserve(1);
    }

    /** @brief Gain one and bias zero; the generator is not used. */
    template<typename Engine>
    void Initialize(Engine& /*rng*/)
    {
        std::fill(gain_.value.begin(), gain_.value.end(), 1.F);
        std::fill(bias_.value.begin(), bias_.value.end(), 0.F);
    }

    std::size_t Width() const noexcept { return width_; }
    float Epsilon() const noexcept { return epsilon_; }

    /** @brief Storage for passes of up to `rows` rows (one after construction). */
    void Reserve(std::size_t rows)
    {
        reservedRows_ = detail::RequireRows(rows);
        rows_ = 0;
        normalized_.assign(rows * width_, 0.F);
        deviation_.assign(rows, 1.F);
        output_.assign(rows * width_, 0.F);
        inputGradient_.assign(rows * width_, 0.F);
    }

    /** @brief Normalizes `rows` rows; returns [reserved rows x width]. */
    std::vector<float> const& Forward(float const* input, std::size_t rows = 1)
    {
        detail::RequireReservedRows(rows, reservedRows_);
        rows_ = rows;
        float const count = static_cast<float>(width_);
        for (std::size_t row = 0; row < rows; ++row)
        {
            float const* const x = input + row * width_;
            float* const normalized = &normalized_[row * width_];
            float* const output = &output_[row * width_];
            float sum = 0.F;
            for (std::size_t index = 0; index < width_; ++index)
            {
                sum += x[index];
            }
            float const mean = sum / count;
            float squares = 0.F;
            for (std::size_t index = 0; index < width_; ++index)
            {
                float const centred = x[index] - mean;
                normalized[index] = centred;
                squares += centred * centred;
            }
            float const deviation = std::sqrt(squares / count + epsilon_);
            deviation_[row] = deviation;
            for (std::size_t index = 0; index < width_; ++index)
            {
                normalized[index] /= deviation;
                output[index] = gain_.value[index] * normalized[index] + bias_.value[index];
            }
        }
        return output_;
    }

    /**
     * @brief Backward pass of the last Forward: accumulates the gradients of gain and bias.
     * @return d input, [reserved rows x width].
     */
    std::vector<float> const& Backward(float const* outputGradient)
    {
        float const count = static_cast<float>(width_);
        for (std::size_t row = 0; row < rows_; ++row)
        {
            float const* const normalized = &normalized_[row * width_];
            float const* const gradient = outputGradient + row * width_;
            float* const inputGradient = &inputGradient_[row * width_];
            // With g the gradient of the normalized values: dx = (g - mean(g) - n mean(g n)) / deviation.
            float sum = 0.F;
            float projected = 0.F;
            for (std::size_t index = 0; index < width_; ++index)
            {
                gain_.gradient[index] += gradient[index] * normalized[index];
                bias_.gradient[index] += gradient[index];
                float const g = gradient[index] * gain_.value[index];
                inputGradient[index] = g;
                sum += g;
                projected += g * normalized[index];
            }
            float const mean = sum / count;
            float const projection = projected / count;
            for (std::size_t index = 0; index < width_; ++index)
            {
                inputGradient[index] = (inputGradient[index] - mean - normalized[index] * projection) / deviation_[row];
            }
        }
        return inputGradient_;
    }

    /** @brief [width], one at initialization. */
    Parameter& Gain() noexcept { return gain_; }
    /** @brief [width], zero at initialization. */
    Parameter& Bias() noexcept { return bias_; }

private:
    std::size_t width_;
    float epsilon_;
    Parameter gain_;
    Parameter bias_;
    std::size_t reservedRows_ = 1;
    /** @brief Rows of the last Forward. */
    std::size_t rows_ = 0;
    /** @brief Per row of the last Forward: (x - mean) / deviation, and the deviation. */
    std::vector<float> normalized_;
    std::vector<float> deviation_;
    std::vector<float> output_;
    std::vector<float> inputGradient_;
};

/**
 * @brief Learned vectors for features that are category numbers (a kind, a mode, a phase).
 * @details The input holds `features` values, each the number of a category, a whole number
 * from 0 to `categories - 1`. Each feature has its own table of `categories` vectors of
 * `width` values; the output holds the vector of each feature, one after the other:
 * `[features x width]`. Only the vectors that were read receive a gradient, and the input
 * receives none: a category number is not differentiable.
 *
 * A value that is not a whole number of the range is refused by Forward with a message that
 * names the feature and the value (std::invalid_argument). It is not clamped: a number out of
 * range means that the environment and the network disagree on the categories, and a silent
 * clamp would train the policy on the wrong category.
 */
class Embedding final
{
public:
    /**
     * @param features Category numbers in a row.
     * @param categories Categories of each feature.
     * @param width Values of the vector of a category.
     * @param name Name of the block in messages, e.g. its node name (may be empty).
     */
    Embedding(std::size_t features, std::size_t categories, std::size_t width, std::string name = {})
        : features_(features), categories_(categories), width_(width), name_(std::move(name)),
          table_(detail::CheckedProduct(detail::CheckedProduct(features, categories), width))
    {
        if (features == 0 || categories == 0 || width == 0)
        {
            throw std::invalid_argument("PPOKit embedding: sizes must be positive");
        }
        if (categories > MaximumCategories)
        {
            throw std::invalid_argument("PPOKit embedding: at most " + std::to_string(MaximumCategories)
                + " categories (a float holds every whole number up to there)");
        }
        Reserve(1);
    }

    /** @brief Largest number of categories: every category number is then exact in a float. */
    static constexpr std::size_t MaximumCategories = 1U << 24U;

    /** @brief Every value uniform in [-1, 1): the order of magnitude of a normalized observation. */
    template<typename Engine>
    void Initialize(Engine& rng)
    {
        std::uniform_real_distribution<float> uniform(-1.F, 1.F);
        for (float& value : table_.value)
        {
            value = uniform(rng);
        }
    }

    std::size_t Features() const noexcept { return features_; }
    std::size_t Categories() const noexcept { return categories_; }
    std::size_t Width() const noexcept { return width_; }
    /** @brief Values of an output row: features x width. */
    std::size_t Outputs() const noexcept { return features_ * width_; }

    /** @brief Storage for passes of up to `rows` rows (one after construction). */
    void Reserve(std::size_t rows)
    {
        reservedRows_ = detail::RequireRows(rows);
        rows_ = 0;
        chosen_.assign(rows * features_, 0);
        output_.assign(rows * Outputs(), 0.F);
    }

    /**
     * @brief Looks up the vector of every feature of `rows` rows; returns [reserved rows x features x width].
     * @throws std::invalid_argument when a value is not a whole number from 0 to categories - 1.
     */
    std::vector<float> const& Forward(float const* input, std::size_t rows = 1)
    {
        detail::RequireReservedRows(rows, reservedRows_);
        rows_ = 0;
        for (std::size_t row = 0; row < rows; ++row)
        {
            for (std::size_t feature = 0; feature < features_; ++feature)
            {
                float const value = input[row * features_ + feature];
                // NaN fails the first comparison; a fraction fails the last.
                if (!(value >= 0.F) || !(value < static_cast<float>(categories_))
                    || value != static_cast<float>(static_cast<std::size_t>(value)))
                {
                    throw std::invalid_argument("PPOKit embedding" + (name_.empty() ? std::string() : " '" + name_ + "'")
                        + ": feature " + std::to_string(feature) + " of its input holds " + std::to_string(value)
                        + ", expected the number of a category: a whole number from 0 to "
                        + std::to_string(categories_ - 1) + " (categories: " + std::to_string(categories_)
                        + "). Check what the environment writes there, and that the group is not normalized");
                }
                std::size_t const category = static_cast<std::size_t>(value);
                chosen_[row * features_ + feature] = static_cast<std::uint32_t>(category);
                std::copy_n(&table_.value[(feature * categories_ + category) * width_], width_,
                    &output_[(row * features_ + feature) * width_]);
            }
        }
        rows_ = rows;
        return output_;
    }

    /** @brief Backward pass of the last Forward: adds the gradient of each output vector to the vector it read. */
    void Backward(float const* outputGradient) noexcept
    {
        for (std::size_t row = 0; row < rows_; ++row)
        {
            for (std::size_t feature = 0; feature < features_; ++feature)
            {
                std::size_t const category = chosen_[row * features_ + feature];
                float* const gradient = &table_.gradient[(feature * categories_ + category) * width_];
                float const* const source = outputGradient + (row * features_ + feature) * width_;
                for (std::size_t index = 0; index < width_; ++index)
                {
                    gradient[index] += source[index];
                }
            }
        }
    }

    /** @brief [features x categories x width]: the tables of the features, one after the other. */
    Parameter& Table() noexcept { return table_; }

private:
    std::size_t features_;
    std::size_t categories_;
    std::size_t width_;
    std::string name_;
    Parameter table_;
    std::size_t reservedRows_ = 1;
    /** @brief Rows of the last Forward that completed. */
    std::size_t rows_ = 0;
    /** @brief Category of each feature of each row of the last Forward. */
    std::vector<std::uint32_t> chosen_;
    std::vector<float> output_;
};

/**
 * @brief Pooling over a grid: the maximum or the mean of each window of `kernel` x `kernel` values.
 * @details The input has the layout of Conv2d and of its output: `channels` grids of `height`
 * rows of `width` values, one after the other, each one row after row. Every channel is
 * pooled alone; the output holds the channels the same way, `[channels x output height x
 * output width]`, with output size = (size - kernel) / stride + 1 (integer division): a
 * window never reads beyond the grid, and the rows and columns left after the last whole
 * window are not read. No parameter.
 *
 * Maximum: the gradient of an output goes to the first value of its window that reaches the
 * maximum, row after row (as torch.nn.MaxPool2d). Mean: it is shared equally by the
 * `kernel` x `kernel` values. Windows overlap when `stride` < `kernel`: a value then receives
 * the gradients of every window that holds it.
 */
class Pool2d final
{
public:
    Pool2d(std::size_t channels, std::size_t height, std::size_t width, std::size_t kernel, std::size_t stride,
        PoolMode mode)
        : channels_(channels), height_(height), width_(width), kernel_(kernel), stride_(stride), mode_(mode)
    {
        if (channels == 0 || height == 0 || width == 0 || kernel == 0 || stride == 0)
        {
            throw std::invalid_argument("PPOKit pool2d: sizes must be positive");
        }
        if (kernel > height || kernel > width)
        {
            throw std::invalid_argument("PPOKit pool2d: a kernel of " + std::to_string(kernel) + " x "
                + std::to_string(kernel) + " is larger than the grid of " + std::to_string(height) + " row(s) x "
                + std::to_string(width) + " column(s) of each channel");
        }
        outputHeight_ = ConvOutputLength(height, kernel, stride, ConvPadding::None);
        outputWidth_ = ConvOutputLength(width, kernel, stride, ConvPadding::None);
        inputs_ = detail::CheckedProduct(detail::CheckedProduct(channels, height), width);
        outputs_ = detail::CheckedProduct(detail::CheckedProduct(channels, outputHeight_), outputWidth_);
        Reserve(1);
    }

    std::size_t Channels() const noexcept { return channels_; }
    /** @brief Values of an input row: channels x height x width. */
    std::size_t Inputs() const noexcept { return inputs_; }
    std::size_t OutputHeight() const noexcept { return outputHeight_; }
    std::size_t OutputWidth() const noexcept { return outputWidth_; }
    /** @brief Values of an output row: channels x output height x output width. */
    std::size_t Outputs() const noexcept { return outputs_; }

    /** @brief Storage for passes of up to `rows` rows (one after construction). */
    void Reserve(std::size_t rows)
    {
        reservedRows_ = detail::RequireRows(rows);
        rows_ = 0;
        output_.assign(rows * outputs_, 0.F);
        chosen_.assign(mode_ == PoolMode::Max ? rows * outputs_ : 0, 0);
        inputGradient_.assign(rows * inputs_, 0.F);
    }

    /** @brief Pools `rows` rows; returns [reserved rows x channels x output height x output width]. */
    std::vector<float> const& Forward(float const* input, std::size_t rows = 1)
    {
        detail::RequireReservedRows(rows, reservedRows_);
        rows_ = rows;
        float const area = static_cast<float>(kernel_ * kernel_);
        for (std::size_t row = 0; row < rows; ++row)
        {
            for (std::size_t channel = 0; channel < channels_; ++channel)
            {
                float const* const grid = input + row * inputs_ + channel * height_ * width_;
                std::size_t at = row * outputs_ + channel * outputHeight_ * outputWidth_;
                for (std::size_t line = 0; line < outputHeight_; ++line)
                {
                    for (std::size_t column = 0; column < outputWidth_; ++column, ++at)
                    {
                        // First value of the window in the grid.
                        std::size_t const corner = line * stride_ * width_ + column * stride_;
                        if (mode_ == PoolMode::Max)
                        {
                            std::size_t best = corner;
                            for (std::size_t u = 0; u < kernel_; ++u)
                            {
                                for (std::size_t v = 0; v < kernel_; ++v)
                                {
                                    std::size_t const candidate = corner + u * width_ + v;
                                    if (grid[candidate] > grid[best])
                                    {
                                        best = candidate;
                                    }
                                }
                            }
                            output_[at] = grid[best];
                            chosen_[at] = static_cast<std::uint32_t>(best);
                        }
                        else
                        {
                            float sum = 0.F;
                            for (std::size_t u = 0; u < kernel_; ++u)
                            {
                                for (std::size_t v = 0; v < kernel_; ++v)
                                {
                                    sum += grid[corner + u * width_ + v];
                                }
                            }
                            output_[at] = sum / area;
                        }
                    }
                }
            }
        }
        return output_;
    }

    /**
     * @brief Backward pass of the last Forward.
     * @return d input, [reserved rows x channels x height x width].
     */
    std::vector<float> const& Backward(float const* outputGradient)
    {
        std::fill(inputGradient_.begin(), inputGradient_.begin() + static_cast<std::ptrdiff_t>(rows_ * inputs_), 0.F);
        float const area = static_cast<float>(kernel_ * kernel_);
        for (std::size_t row = 0; row < rows_; ++row)
        {
            for (std::size_t channel = 0; channel < channels_; ++channel)
            {
                float* const grid = &inputGradient_[row * inputs_ + channel * height_ * width_];
                std::size_t at = row * outputs_ + channel * outputHeight_ * outputWidth_;
                for (std::size_t line = 0; line < outputHeight_; ++line)
                {
                    for (std::size_t column = 0; column < outputWidth_; ++column, ++at)
                    {
                        if (mode_ == PoolMode::Max)
                        {
                            grid[chosen_[at]] += outputGradient[at];
                            continue;
                        }
                        std::size_t const corner = line * stride_ * width_ + column * stride_;
                        float const share = outputGradient[at] / area;
                        for (std::size_t u = 0; u < kernel_; ++u)
                        {
                            for (std::size_t v = 0; v < kernel_; ++v)
                            {
                                grid[corner + u * width_ + v] += share;
                            }
                        }
                    }
                }
            }
        }
        return inputGradient_;
    }

private:
    std::size_t channels_;
    std::size_t height_;
    std::size_t width_;
    std::size_t kernel_;
    std::size_t stride_;
    PoolMode mode_;
    std::size_t outputHeight_ = 0;
    std::size_t outputWidth_ = 0;
    std::size_t inputs_ = 0;
    std::size_t outputs_ = 0;
    std::size_t reservedRows_ = 1;
    /** @brief Rows of the last Forward. */
    std::size_t rows_ = 0;
    std::vector<float> output_;
    /** @brief Maximum: place, in its channel's grid, of the value each output took. */
    std::vector<std::uint32_t> chosen_;
    std::vector<float> inputGradient_;
};

/**
 * @brief Recurrent memory (LSTM, PyTorch convention): from an input x and a state (h, c),
 *        i = sigmoid(Wxi x + bxi + Whi h + bhi), f = sigmoid(Wxf x + bxf + Whf h + bhf),
 *        g = tanh(Wxg x + bxg + Whg h + bhg), o = sigmoid(Wxo x + bxo + Who h + bho),
 *        c' = f * c + i * g, h' = o * tanh(c').
 * @details The output of a row is h'. The state is `2 x width` values, h' then c': the cell c
 * is carried from a step to the next without being an output. The state is not a parameter:
 * the caller holds one per stream of steps (an episode of one environment) and gives the one
 * each row starts from, exactly as for Gru.
 *
 * Sequences follow the protocol of Gru: a row either starts from a state the caller gives,
 * taken as a constant, or continues the row before it. Backward sends the gradient of a row
 * back through the rows before it, up to the row that started the sequence (backpropagation
 * through time, truncated there). The batch rule holds between sequences and not between
 * the rows of one: several sequences in a pass compute what they compute one sequence at a
 * time, bit for bit. Parameter gradients accumulate sequence after sequence, each from its
 * last row to its first.
 */
class Lstm final
{
public:
    Lstm(std::size_t inputs, std::size_t width)
        : inputs_(inputs), width_(width), layer_(inputs, width, detail::CheckedProduct(GateCount, width))
    {
        if (inputs == 0 || width == 0)
        {
            throw std::invalid_argument("PPOKit lstm: sizes must be positive");
        }
        Reserve(1);
    }

    /** @brief Every weight and bias uniform in +/- 1 / sqrt(width), as PyTorch initializes an LSTM. */
    template<typename Engine>
    void Initialize(Engine& rng)
    {
        float const bound = 1.F / std::sqrt(static_cast<float>(width_));
        std::uniform_real_distribution<float> uniform(-bound, bound);
        for (Parameter* const parameter : {&layer_.inputWeights, &layer_.stateWeights, &layer_.inputBiases, &layer_.stateBiases})
        {
            for (float& value : parameter->value)
            {
                value = uniform(rng);
            }
        }
    }

    std::size_t Inputs() const noexcept { return inputs_; }
    /** @brief Values of the output h, and of the cell c. */
    std::size_t Width() const noexcept { return width_; }
    /** @brief Values of the state a step leaves to the next: the output, then the cell. */
    std::size_t StateSize() const noexcept { return 2 * width_; }

    /** @brief Storage for passes of up to `rows` rows (one after construction); forgets the last pass. */
    void Reserve(std::size_t rows)
    {
        reservedRows_ = detail::RequireRows(rows);
        rows_ = 0;
        previous_.assign(rows * 2 * width_, 0.F);
        gates_.assign(rows * GateCount * width_, 0.F);
        cellTanh_.assign(rows * width_, 0.F);
        next_.assign(rows * 2 * width_, 0.F);
        output_.assign(rows * width_, 0.F);
        inputGradient_.assign(rows * inputs_, 0.F);
        carried_.assign(rows * 2 * width_, 0.F);
        continues_.assign(rows, 0);
        starts_.reserve(rows + 1);
        starts_.assign(1, 0); // no sequence until a Forward
        layer_.Reserve(rows);
    }

    /**
     * @brief Forward pass on `rows` input rows; `input` must stay valid until Backward.
     * @param input `rows` input rows, one after the other.
     * @param states One pointer per row, or null. A row with a pointer starts from the
     *        `2 x width` values (output, then cell) found `stateOffset` values after it; a row
     *        with a null pointer continues the row before it. With `states` null every row
     *        starts from the zero state.
     * @param stateOffset Place of this block's state in the states the pointers lead to.
     * @param rows Rows of this pass, at most the rows given to Reserve.
     * @return The output h' of every row, [reserved rows x width].
     * @throws std::invalid_argument when the first row continues a row that does not exist.
     */
    std::vector<float> const& Forward(float const* input, float const* const* states, std::size_t stateOffset,
        std::size_t rows = 1)
    {
        detail::RequireReservedRows(rows, reservedRows_);
        if (states != nullptr && states[0] == nullptr)
        {
            throw std::invalid_argument("PPOKit lstm: the first row of a pass must start from a state");
        }
        lastInput_ = input;
        rows_ = rows;
        for (std::size_t row = 0; row < rows; ++row)
        {
            continues_[row] = states != nullptr && states[row] == nullptr ? 1 : 0;
        }
        detail::FindSequences(continues_, rows, starts_);
        // Threads share the sequences: the rows of one depend on one another.
        Parallel* const threads = rows > 1 ? ParallelFor(layer_.Work(rows)) : nullptr;
        layer_.Begin(input, rows, threads);
        detail::Share(threads, starts_.size() - 1, [=](std::size_t first, std::size_t last) noexcept {
            for (std::size_t row = starts_[first]; row < starts_[last]; ++row)
            {
                float* const previous = &previous_[row * 2 * width_];
                if (continues_[row] != 0)
                {
                    std::copy_n(&next_[(row - 1) * 2 * width_], 2 * width_, previous);
                }
                else if (states != nullptr)
                {
                    std::copy_n(states[row] + stateOffset, 2 * width_, previous);
                }
                else
                {
                    std::fill_n(previous, 2 * width_, 0.F);
                }
                ForwardRow(row);
            }
        });
        return output_;
    }

    /** @brief The state after row `row` of the last Forward: `2 x width` values, the output then the cell. */
    float const* NextState(std::size_t row) const noexcept { return &next_[row * 2 * width_]; }

    /**
     * @brief Backward pass of the last Forward, through time inside each sequence.
     * @param outputGradient One gradient row per row of the last Forward.
     * @return d input, [reserved rows x inputs]. The state a sequence started from is a
     *         constant: it receives no gradient.
     */
    std::vector<float> const& Backward(float const* outputGradient)
    {
        Parallel* const threads = rows_ > 1 ? ParallelFor(layer_.Work(rows_)) : nullptr;
        detail::Share(threads, starts_.size() - 1, [this, outputGradient](std::size_t first, std::size_t last) noexcept {
            for (std::size_t sequence = first; sequence < last; ++sequence)
            {
                BackwardSequence(outputGradient, starts_[sequence], starts_[sequence + 1]);
            }
        });
        layer_.Accumulate(rows_, threads);
        return inputGradient_;
    }

    /** @brief Backward leaves d input at zero from now on: nobody reads it (Graph::SkipInputGradients). */
    void SkipInputGradient() noexcept { skipInputGradient_ = true; }

    /** @brief [4 x width x inputs]: the rows of the gates i, f, g, o, in that order (as PyTorch). */
    Parameter& InputWeights() noexcept { return layer_.inputWeights; }
    /** @brief [4 x width x width], in the same gate order. */
    Parameter& StateWeights() noexcept { return layer_.stateWeights; }
    /** @brief [4 x width]: the biases added to the input terms. */
    Parameter& InputBiases() noexcept { return layer_.inputBiases; }
    /** @brief [4 x width]: the biases added to the state terms. */
    Parameter& StateBiases() noexcept { return layer_.stateBiases; }

private:
    /** @brief The input gate i, the forget gate f, the candidate g and the output gate o. */
    static constexpr std::size_t GateCount = 4;

    static float Sigmoid(float x) noexcept { return 1.F / (1.F + std::exp(-x)); }

    /** @brief The gates, the cell and the output of one row, from its input and the state stored in previous_. */
    void ForwardRow(std::size_t row) noexcept
    {
        float const* const previousOutput = &previous_[row * 2 * width_];
        float const* const previousCell = previousOutput + width_;
        float* const gates = &gates_[row * GateCount * width_];
        float* const next = &next_[row * 2 * width_];
        float const* const inputTerms = layer_.InputTerms(row);
        float const* const stateTerms = layer_.StateTerms(row, previousOutput);
        auto const term = [&](std::size_t gate, std::size_t unit) noexcept {
            return inputTerms[gate * width_ + unit] + stateTerms[gate * width_ + unit];
        };
        for (std::size_t unit = 0; unit < width_; ++unit)
        {
            float const in = Sigmoid(term(0, unit));
            float const forget = Sigmoid(term(1, unit));
            float const candidate = std::tanh(term(2, unit));
            float const out = Sigmoid(term(3, unit));
            float const cell = forget * previousCell[unit] + in * candidate;
            float const cellTanh = std::tanh(cell);
            gates[unit] = in;
            gates[width_ + unit] = forget;
            gates[2 * width_ + unit] = candidate;
            gates[3 * width_ + unit] = out;
            cellTanh_[row * width_ + unit] = cellTanh;
            float const output = out * cellTanh;
            next[unit] = output;
            next[width_ + unit] = cell;
            output_[row * width_ + unit] = output;
        }
    }

    /**
     * @brief Backward pass of the rows `first .. last` of one sequence, from its last row to its
     *        first: writes d input and keeps the gradient of every gate term for GateLayer::Accumulate.
     */
    void BackwardSequence(float const* outputGradient, std::size_t first, std::size_t last) noexcept
    {
        // The gradients of the state a row started from (output, then cell), for the row before it.
        float* const carriedOutput = &carried_[first * 2 * width_];
        float* const carriedCell = carriedOutput + width_;
        std::fill_n(carriedOutput, 2 * width_, 0.F);
        for (std::size_t row = last; row-- > first;)
        {
            std::size_t const slot = first + (last - 1 - row);
            float const* const previousOutput = &previous_[row * 2 * width_];
            float const* const previousCell = previousOutput + width_;
            float const* const gates = &gates_[row * GateCount * width_];
            float* const deltas = layer_.InputDeltas(slot);
            for (std::size_t unit = 0; unit < width_; ++unit)
            {
                float const in = gates[unit];
                float const forget = gates[width_ + unit];
                float const candidate = gates[2 * width_ + unit];
                float const out = gates[3 * width_ + unit];
                float const cellTanh = cellTanh_[row * width_ + unit];
                // The output of a row is the state of the next: its gradient adds to that of the output.
                float const dOutput = outputGradient[row * width_ + unit] + carriedOutput[unit];
                float const dCell = dOutput * out * (1.F - cellTanh * cellTanh) + carriedCell[unit];
                deltas[unit] = dCell * candidate * in * (1.F - in);
                deltas[width_ + unit] = dCell * previousCell[unit] * forget * (1.F - forget);
                deltas[2 * width_ + unit] = dCell * in * (1.F - candidate * candidate);
                deltas[3 * width_ + unit] = dOutput * cellTanh * out * (1.F - out);
                carriedCell[unit] = dCell * forget;
            }
            // The terms of the input and of the state are added: one gradient for both.
            std::copy_n(deltas, GateCount * width_, layer_.StateDeltas(slot));
            std::fill_n(carriedOutput, width_, 0.F);
            layer_.Send(slot, lastInput_ + row * inputs_, previousOutput,
                skipInputGradient_ ? nullptr : &inputGradient_[row * inputs_], carriedOutput);
        }
    }

    std::size_t inputs_;
    std::size_t width_;
    /** @brief The weights and biases, and the sums they make. */
    detail::GateLayer layer_;
    bool skipInputGradient_ = false;
    std::size_t reservedRows_ = 1;
    /** @brief Rows of the last Forward. */
    std::size_t rows_ = 0;
    float const* lastInput_ = nullptr;
    /** @brief Per row of the last Forward: the state it started from (output, then cell). */
    std::vector<float> previous_;
    /** @brief Per row: the gates i, f, g, o after their activation, [4 x width]. */
    std::vector<float> gates_;
    /** @brief Per row: tanh of the next cell. */
    std::vector<float> cellTanh_;
    /** @brief Per row: the next state (output, then cell). */
    std::vector<float> next_;
    std::vector<float> output_;
    std::vector<float> inputGradient_;
    /** @brief 1 for a row that continued the row before it. */
    std::vector<std::uint8_t> continues_;
    /** @brief First row of every sequence of the last Forward, then its rows. */
    std::vector<std::size_t> starts_;
    /** @brief Scratch of BackwardSequence, in the first row of each sequence. */
    std::vector<float> carried_;
};

/**
 * @brief Single-head self-attention between the present entities of a set: each entity reads
 *        the others and itself.
 * @details For the present entities x_i of a row, with three learned matrices of `width` x
 * `width` values and no bias:
 * q_i = Wq x_i, k_j = Wk x_j, v_j = Wv x_j, p_ij = softmax_j(q_i . k_j / sqrt(width)) over
 * the present entities j, y_i = sum_j p_ij v_j, plus x_i with the residual option.
 * An absent entity takes no part: no present entity reads it, its output is zeros and it
 * receives no gradient, so the output is a set with the mask of the input. A present entity
 * always reads at least itself. The block is equivariant: entities in another order give the
 * same outputs in that order.
 *
 * The cost of a row grows with the square of the number of present entities.
 */
class SetAttention final
{
public:
    /**
     * @param capacity Entities per set.
     * @param width Values per entity, in the input and in the output.
     * @param residual Adds each entity to its output (y_i = x_i + attention): the block then learns a correction.
     */
    SetAttention(std::size_t capacity, std::size_t width, bool residual)
        : capacity_(capacity), width_(width), residual_(residual),
          queryWeights_(detail::CheckedProduct(width, width)), keyWeights_(detail::CheckedProduct(width, width)),
          valueWeights_(detail::CheckedProduct(width, width)), queryProjection_(width, width),
          keyProjection_(width, width), valueProjection_(width, width)
    {
        if (capacity == 0 || width == 0)
        {
            throw std::invalid_argument("PPOKit set_attention: sizes must be positive");
        }
        Reserve(1);
    }

    /** @brief Every weight uniform in +/- 1 / sqrt(width), the fan-in rule of Dense. */
    template<typename Engine>
    void Initialize(Engine& rng)
    {
        float const bound = 1.F / std::sqrt(static_cast<float>(width_));
        std::uniform_real_distribution<float> uniform(-bound, bound);
        for (Parameter* const parameter : {&queryWeights_, &keyWeights_, &valueWeights_})
        {
            for (float& value : parameter->value)
            {
                value = uniform(rng);
            }
        }
    }

    std::size_t Capacity() const noexcept { return capacity_; }
    std::size_t Width() const noexcept { return width_; }
    bool Residual() const noexcept { return residual_; }

    /** @brief Storage for passes of up to `rows` rows (one after construction); forgets the last pass. */
    void Reserve(std::size_t rows)
    {
        reservedRows_ = detail::RequireRows(rows);
        rows_ = 0;
        std::size_t const setSize = capacity_ * width_;
        queries_.assign(rows * setSize, 0.F);
        keys_.assign(rows * setSize, 0.F);
        values_.assign(rows * setSize, 0.F);
        attended_.assign(rows * setSize, 0.F);
        probabilities_.assign(rows * capacity_ * capacity_, 0.F);
        output_.assign(rows * setSize, 0.F);
        inputGradient_.assign(rows * setSize, 0.F);
        queryGradient_.assign(rows * setSize, 0.F);
        keyGradient_.assign(rows * setSize, 0.F);
        valueGradient_.assign(rows * setSize, 0.F);
        scoreGradient_.assign(rows * capacity_ * capacity_, 0.F);
    }

    /**
     * @brief Forward pass on `rows` sets [capacity x width] and their masks [capacity], one
     *        after the other; both must stay valid until Backward.
     * @return [reserved rows x capacity x width]; the rows of absent entities are zeros.
     */
    std::vector<float> const& Forward(float const* set, std::uint8_t const* mask, std::size_t rows = 1)
    {
        detail::RequireReservedRows(rows, reservedRows_);
        lastSet_ = set;
        lastMask_ = mask;
        rows_ = rows;
        Parallel* const threads = rows > 1 ? ParallelFor(Work()) : nullptr;
        queryProjection_.Begin(queryWeights_, rows * capacity_);
        keyProjection_.Begin(keyWeights_, rows * capacity_);
        valueProjection_.Begin(valueWeights_, rows * capacity_);
        detail::Share(threads, rows, [=](std::size_t first, std::size_t last) noexcept {
            for (std::size_t row = first; row < last; ++row)
            {
                ForwardRow(set + row * capacity_ * width_, mask + row * capacity_, row);
            }
        });
        return output_;
    }

    /**
     * @brief Backward pass of the last Forward: accumulates the gradients of the three matrices.
     * @param outputGradient One gradient per entity of every row of the last Forward; those of
     *        absent entities are ignored.
     * @return d set, [reserved rows x capacity x width]; zeros for absent entities.
     */
    std::vector<float> const& Backward(float const* outputGradient)
    {
        Parallel* const threads = rows_ > 1 ? ParallelFor(Work()) : nullptr;
        detail::Share(threads, rows_, [this, outputGradient](std::size_t first, std::size_t last) noexcept {
            for (std::size_t row = first; row < last; ++row)
            {
                BackwardRow(lastMask_ + row * capacity_, outputGradient + row * capacity_ * width_, row);
            }
        });
        detail::Share(threads, width_, [this](std::size_t first, std::size_t last) noexcept {
            detail::ForEachRun(lastMask_, rows_ * capacity_, [&](std::size_t from, std::size_t to) noexcept {
                float const* const entities = lastSet_ + from * width_;
                detail::AccumulateWeights(&queryGradient_[from * width_], width_, entities, width_, to - from, first,
                    last, queryWeights_.gradient.data());
                detail::AccumulateWeights(&keyGradient_[from * width_], width_, entities, width_, to - from, first,
                    last, keyWeights_.gradient.data());
                detail::AccumulateWeights(&valueGradient_[from * width_], width_, entities, width_, to - from, first,
                    last, valueWeights_.gradient.data());
            });
        });
        return inputGradient_;
    }

    /** @brief [width x width]: the projection of an entity into its query. */
    Parameter& QueryWeights() noexcept { return queryWeights_; }
    /** @brief [width x width]: the projection of an entity into its key. */
    Parameter& KeyWeights() noexcept { return keyWeights_; }
    /** @brief [width x width]: the projection of an entity into its value. */
    Parameter& ValueWeights() noexcept { return valueWeights_; }

private:
    /** @brief Multiplications of a pass (ParallelFor). */
    std::size_t Work() const noexcept { return rows_ * capacity_ * width_ * (3 * width_ + 2 * capacity_); }

    float Dot(float const* left, float const* right) const noexcept
    {
        float sum = 0.F;
        for (std::size_t index = 0; index < width_; ++index)
        {
            sum += left[index] * right[index];
        }
        return sum;
    }

    void ForwardRow(float const* set, std::uint8_t const* mask, std::size_t row) noexcept
    {
        std::size_t const setSize = capacity_ * width_;
        float* const queries = &queries_[row * setSize];
        float* const keys = &keys_[row * setSize];
        float* const values = &values_[row * setSize];
        float* const attended = &attended_[row * setSize];
        float* const output = &output_[row * setSize];
        float* const probabilities = &probabilities_[row * capacity_ * capacity_];
        float const scale = 1.F / std::sqrt(static_cast<float>(width_));
        detail::ForEachRun(mask, capacity_, [&](std::size_t first, std::size_t last) noexcept {
            std::size_t const at = first * width_;
            queryProjection_.Compute(queryWeights_, nullptr, set + at, last - first, queries + at);
            keyProjection_.Compute(keyWeights_, nullptr, set + at, last - first, keys + at);
            valueProjection_.Compute(valueWeights_, nullptr, set + at, last - first, values + at);
        });
        for (std::size_t reader = 0; reader < capacity_; ++reader)
        {
            float* const weights = probabilities + reader * capacity_;
            float* const sum = attended + reader * width_;
            float* const out = output + reader * width_;
            std::fill_n(sum, width_, 0.F);
            std::fill_n(out, width_, 0.F);
            if (mask[reader] == 0)
            {
                std::fill_n(weights, capacity_, 0.F);
                continue;
            }
            // Softmax over the present entities, shifted by the largest score for numerical stability.
            float largest = -std::numeric_limits<float>::infinity();
            kernels::Active().weightedSums(keys, nullptr, queries + reader * width_, width_, capacity_, weights);
            for (std::size_t read = 0; read < capacity_; ++read)
            {
                if (mask[read] == 0)
                {
                    weights[read] = 0.F;
                }
                else
                {
                    weights[read] *= scale;
                    largest = std::max(largest, weights[read]);
                }
            }
            float denominator = 0.F;
            for (std::size_t read = 0; read < capacity_; ++read)
            {
                if (mask[read] != 0)
                {
                    weights[read] = std::exp(weights[read] - largest);
                    denominator += weights[read];
                }
            }
            for (std::size_t read = 0; read < capacity_; ++read)
            {
                if (mask[read] != 0)
                {
                    weights[read] /= denominator;
                }
            }
            detail::ForEachRun(mask, capacity_, [&](std::size_t first, std::size_t last) noexcept {
                detail::AddScaledRows(values + first * width_, weights + first, last - first, width_, sum);
            });
            for (std::size_t d = 0; d < width_; ++d)
            {
                out[d] = residual_ ? set[reader * width_ + d] + sum[d] : sum[d];
            }
        }
    }

    /** @brief Of one row: d queries, d keys and d values of the present entities, and d set. */
    void BackwardRow(std::uint8_t const* mask, float const* outputGradient, std::size_t row) noexcept
    {
        std::size_t const setSize = capacity_ * width_;
        float const* const queries = &queries_[row * setSize];
        float const* const keys = &keys_[row * setSize];
        float const* const values = &values_[row * setSize];
        float const* const attended = &attended_[row * setSize];
        float const* const probabilities = &probabilities_[row * capacity_ * capacity_];
        float* const scores = &scoreGradient_[row * capacity_ * capacity_];
        float* const inputGradient = &inputGradient_[row * setSize];
        float* const queryGradient = &queryGradient_[row * setSize];
        float* const keyGradient = &keyGradient_[row * setSize];
        float* const valueGradient = &valueGradient_[row * setSize];
        float const scale = 1.F / std::sqrt(static_cast<float>(width_));
        std::fill_n(inputGradient, setSize, 0.F);
        std::fill_n(queryGradient, setSize, 0.F);
        std::fill_n(keyGradient, setSize, 0.F);
        std::fill_n(valueGradient, setSize, 0.F);
        kernels::Table const& loops = kernels::Active();
        for (std::size_t reader = 0; reader < capacity_; ++reader)
        {
            if (mask[reader] == 0)
            {
                continue;
            }
            // d score of (reader, read): the softmax sends back p (g . v - g . y), then the scale.
            float const* const gradient = outputGradient + reader * width_;
            float const expected = Dot(gradient, attended + reader * width_);
            float* const readerScores = scores + reader * capacity_;
            loops.weightedSums(values, nullptr, gradient, width_, capacity_, readerScores);
            for (std::size_t read = 0; read < capacity_; ++read)
            {
                readerScores[read]
                    = probabilities[reader * capacity_ + read] * (readerScores[read] - expected) * scale;
            }
            if (residual_)
            {
                for (std::size_t d = 0; d < width_; ++d)
                {
                    inputGradient[reader * width_ + d] += gradient[d];
                }
            }
        }
        detail::ForEachRun(mask, capacity_, [&](std::size_t first, std::size_t last) noexcept {
            detail::ForEachRun(mask, capacity_, [&](std::size_t from, std::size_t to) noexcept {
                // Readers first .. last, entities read from .. to.
                std::size_t const pair = first * capacity_ + from;
                loops.addProduct(probabilities + pair, 1, capacity_, to - from, outputGradient + first * width_,
                    last - first, width_, valueGradient + from * width_);
                loops.addProduct(scores + pair, capacity_, 1, last - first, keys + from * width_, to - from, width_,
                    queryGradient + first * width_);
                loops.addProduct(scores + pair, 1, capacity_, to - from, queries + first * width_, last - first,
                    width_, keyGradient + from * width_);
            });
        });
        detail::ForEachRun(mask, capacity_, [&](std::size_t first, std::size_t last) noexcept {
            std::size_t const at = first * width_;
            auto const sendBack = [&](Parameter const& weights, float const* deltas) noexcept {
                loops.addProduct(deltas + at, width_, 1, last - first, weights.value.data(), width_, width_,
                    inputGradient + at);
            };
            sendBack(queryWeights_, queryGradient);
            sendBack(keyWeights_, keyGradient);
            sendBack(valueWeights_, valueGradient);
        });
    }

    std::size_t capacity_;
    std::size_t width_;
    bool residual_;
    Parameter queryWeights_;
    Parameter keyWeights_;
    Parameter valueWeights_;
    detail::Projection queryProjection_;
    detail::Projection keyProjection_;
    detail::Projection valueProjection_;
    std::size_t reservedRows_ = 1;
    /** @brief Rows of the last Forward. */
    std::size_t rows_ = 0;
    float const* lastSet_ = nullptr;
    std::uint8_t const* lastMask_ = nullptr;
    /** @brief Per row of the last Forward: queries, keys and values of the present entities, [capacity x width] each. */
    std::vector<float> queries_;
    std::vector<float> keys_;
    std::vector<float> values_;
    /** @brief Per row: the attention output of each entity, before the residual. */
    std::vector<float> attended_;
    /** @brief Per row: p[reader][read], [capacity x capacity]; zero where either is absent. */
    std::vector<float> probabilities_;
    std::vector<float> output_;
    std::vector<float> inputGradient_;
    /** @brief Scratch of Backward, per row: the gradients of the queries, keys and values, and of the scores. */
    std::vector<float> queryGradient_;
    std::vector<float> keyGradient_;
    std::vector<float> valueGradient_;
    std::vector<float> scoreGradient_;
};

} // namespace ppokit::graph
