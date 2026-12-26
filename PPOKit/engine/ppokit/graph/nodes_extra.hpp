// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/graph/nodes_extra.hpp
 * @brief Graph nodes of the blocks added after the first version of the engine
 *        (ppokit/graph/blocks_extra.hpp): `layer_norm`, `add`, `embedding`, `pool2d`, `lstm` and `set_attention`.
 * @details Each node wires a block to the ports of a Graph (ppokit/graph/graph.hpp) and
 * follows the same rules: Backward adds the gradient of each input to the buffers it is
 * given, and neither pass allocates. User guide: reference/blocks.md on the website.
 */
#pragma once

#include "ppokit/graph/blocks_extra.hpp"
#include "ppokit/graph/graph.hpp"

#include <cstddef>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ppokit::graph {

/** @brief Layer normalization of a vector, with a learned gain and bias. */
class LayerNormNode final : public Node
{
public:
    LayerNormNode(std::size_t width, float epsilon) : norm_(width, epsilon) {}

    char const* Type() const noexcept override { return "layer_norm"; }
    std::vector<std::string> InputPorts() const override { return {"in"}; }
    std::vector<Shape> InputShapes() const override { return {Shape::Vector(norm_.Width())}; }
    Shape OutputShape() const override { return Shape::Vector(norm_.Width()); }

    void Reserve(std::size_t rows) override { norm_.Reserve(rows); }
    Signal Forward(Signal const* inputs, std::size_t rows) override
    {
        return {norm_.Forward(inputs[0].values, rows).data(), nullptr};
    }
    void Backward(float const* outputGradient, float* const* inputGradients, std::size_t rows) override
    {
        detail::Accumulate(inputGradients[0], norm_.Backward(outputGradient), rows * norm_.Width());
    }
    void Initialize(std::mt19937& rng) override { norm_.Initialize(rng); }
    void CollectParameters(std::vector<Parameter*>& parameters) override
    {
        parameters.push_back(&norm_.Gain());
        parameters.push_back(&norm_.Bias());
    }

    LayerNorm& Layer() noexcept { return norm_; }

private:
    LayerNorm norm_;
};

/**
 * @brief Sum of vectors of the same width, in port order `in1`, `in2`...: the block of a
 *        residual connection (`in1`: the signal, `in2`: what a few layers add to it).
 * @details Each output value is in1 + in2 + ... taken in that order; every input receives
 * the gradient of the output. No parameter.
 */
class AddVectorsNode final : public Node
{
public:
    /**
     * @param inputs Number of vectors summed, at least two.
     * @param width Values of each vector and of the sum.
     */
    AddVectorsNode(std::size_t inputs, std::size_t width) : inputs_(inputs), width_(width), output_(width)
    {
        if (inputs < 2)
        {
            throw std::invalid_argument("PPOKit add: at least two inputs are summed (wire in1 and in2); "
                                        "one input alone needs no block");
        }
        if (width == 0)
        {
            throw std::invalid_argument("PPOKit add: the width must be positive");
        }
    }

    char const* Type() const noexcept override { return "add"; }
    std::vector<std::string> InputPorts() const override
    {
        std::vector<std::string> ports;
        for (std::size_t index = 0; index < inputs_; ++index)
        {
            ports.push_back("in" + std::to_string(index + 1));
        }
        return ports;
    }
    std::vector<Shape> InputShapes() const override { return std::vector<Shape>(inputs_, Shape::Vector(width_)); }
    Shape OutputShape() const override { return Shape::Vector(width_); }

    void Reserve(std::size_t rows) override { output_.assign(rows * width_, 0.F); }
    Signal Forward(Signal const* inputs, std::size_t rows) override
    {
        std::size_t const count = rows * width_;
        std::copy_n(inputs[0].values, count, output_.data());
        for (std::size_t input = 1; input < inputs_; ++input)
        {
            float const* const values = inputs[input].values;
            for (std::size_t index = 0; index < count; ++index)
            {
                output_[index] += values[index];
            }
        }
        return {output_.data(), nullptr};
    }
    void Backward(float const* outputGradient, float* const* inputGradients, std::size_t rows) override
    {
        std::size_t const count = rows * width_;
        for (std::size_t input = 0; input < inputs_; ++input)
        {
            float* const gradient = inputGradients[input];
            for (std::size_t index = 0; index < count; ++index)
            {
                gradient[index] += outputGradient[index];
            }
        }
    }

private:
    std::size_t inputs_;
    std::size_t width_;
    std::vector<float> output_;
};

/**
 * @brief Embedding of a vector of category numbers: one learned vector per feature, concatenated.
 * @details The input receives no gradient. Forward refuses a value that is not the number of
 * a category (see Embedding).
 */
class EmbeddingNode final : public Node
{
public:
    /**
     * @param features Category numbers in a row.
     * @param categories Categories of each feature.
     * @param width Values of the vector of a category.
     * @param name Name of the node, for the message of a value out of range.
     */
    EmbeddingNode(std::size_t features, std::size_t categories, std::size_t width, std::string name = {})
        : embedding_(features, categories, width, std::move(name))
    {
    }

    char const* Type() const noexcept override { return "embedding"; }
    std::vector<std::string> InputPorts() const override { return {"in"}; }
    std::vector<Shape> InputShapes() const override { return {Shape::Vector(embedding_.Features())}; }
    Shape OutputShape() const override { return Shape::Vector(embedding_.Outputs()); }

    void Reserve(std::size_t rows) override { embedding_.Reserve(rows); }
    Signal Forward(Signal const* inputs, std::size_t rows) override
    {
        return {embedding_.Forward(inputs[0].values, rows).data(), nullptr};
    }
    void Backward(float const* outputGradient, float* const* /*inputGradients*/, std::size_t /*rows*/) override
    {
        embedding_.Backward(outputGradient);
    }
    void Initialize(std::mt19937& rng) override { embedding_.Initialize(rng); }
    void CollectParameters(std::vector<Parameter*>& parameters) override { parameters.push_back(&embedding_.Table()); }

    Embedding& Layer() noexcept { return embedding_; }

private:
    Embedding embedding_;
};

/**
 * @brief Pooling over a grid, after a conv2d: the input vector is `channels` grids of `height`
 *        rows of `width` values, as conv2d reads and writes them.
 */
class Pool2dNode final : public Node
{
public:
    /**
     * @param inputs Width of the input vector.
     * @param channels Grids in the input.
     * @param height, width Rows and columns of each grid.
     * @param kernel Side of the square pooling window.
     * @param stride Rows and columns between two outputs.
     * @param mode Mean or maximum over the window.
     * @throws std::invalid_argument when the vector is not `channels x height x width` values,
     *         or the kernel is larger than a grid.
     */
    Pool2dNode(std::size_t inputs, std::size_t channels, std::size_t height, std::size_t width, std::size_t kernel,
        std::size_t stride, PoolMode mode)
        : pool_(RequireGrid(inputs, channels, height, width), height, width, kernel, stride, mode)
    {
    }

    char const* Type() const noexcept override { return "pool2d"; }
    std::vector<std::string> InputPorts() const override { return {"in"}; }
    std::vector<Shape> InputShapes() const override { return {Shape::Vector(pool_.Inputs())}; }
    Shape OutputShape() const override { return Shape::Vector(pool_.Outputs()); }

    void Reserve(std::size_t rows) override { pool_.Reserve(rows); }
    Signal Forward(Signal const* inputs, std::size_t rows) override
    {
        return {pool_.Forward(inputs[0].values, rows).data(), nullptr};
    }
    void Backward(float const* outputGradient, float* const* inputGradients, std::size_t rows) override
    {
        detail::Accumulate(inputGradients[0], pool_.Backward(outputGradient), rows * pool_.Inputs());
    }

    Pool2d& Layer() noexcept { return pool_; }

private:
    /** @brief The channels, once an input of `inputs` values is known to hold `channels` grids. */
    static std::size_t RequireGrid(std::size_t inputs, std::size_t channels, std::size_t height, std::size_t width)
    {
        bool const fits = channels != 0 && height != 0 && width != 0 && inputs % channels == 0
            && (inputs / channels) % height == 0 && inputs / channels / height == width;
        if (!fits)
        {
            throw std::invalid_argument("PPOKit pool2d: input vector[" + std::to_string(inputs) + "] is not channels "
                + std::to_string(channels) + " x height " + std::to_string(height) + " x width "
                + std::to_string(width) + " (after a conv2d: \"channels\" is its \"filters\", \"height\" and "
                  "\"width\" are the rows and columns of its output)");
        }
        return channels;
    }

    Pool2d pool_;
};

/**
 * @brief Recurrent memory (LSTM): its output is h; its state, which the next step starts from,
 *        is h then its cell c.
 * @details Same protocol as GruNode: the state belongs to whoever runs the graph, which binds
 * the state each row starts from (Graph::BindStates) and reads the next one
 * (Graph::ReadStates, through NextState since the state is larger than the output). Without
 * bound states every row starts from the zero state.
 */
class LstmNode final : public Node
{
public:
    LstmNode(std::size_t inputs, std::size_t width) : lstm_(inputs, width) {}

    char const* Type() const noexcept override { return "lstm"; }
    std::vector<std::string> InputPorts() const override { return {"in"}; }
    std::vector<Shape> InputShapes() const override { return {Shape::Vector(lstm_.Inputs())}; }
    Shape OutputShape() const override { return Shape::Vector(lstm_.Width()); }
    std::size_t StateSize() const noexcept override { return lstm_.StateSize(); }
    void BindStates(float const* const* states, std::size_t offset) noexcept override
    {
        states_ = states;
        stateOffset_ = offset;
    }
    float const* NextState(std::size_t row) const noexcept override { return lstm_.NextState(row); }

    void Reserve(std::size_t rows) override { lstm_.Reserve(rows); }
    Signal Forward(Signal const* inputs, std::size_t rows) override
    {
        return {lstm_.Forward(inputs[0].values, states_, stateOffset_, rows).data(), nullptr};
    }
    void Backward(float const* outputGradient, float* const* inputGradients, std::size_t rows) override
    {
        detail::Accumulate(inputGradients[0], lstm_.Backward(outputGradient), rows * lstm_.Inputs());
    }
    void SkipInputGradient(std::size_t /*port*/) noexcept override { lstm_.SkipInputGradient(); }
    void Initialize(std::mt19937& rng) override { lstm_.Initialize(rng); }
    void CollectParameters(std::vector<Parameter*>& parameters) override
    {
        parameters.push_back(&lstm_.InputWeights());
        parameters.push_back(&lstm_.StateWeights());
        parameters.push_back(&lstm_.InputBiases());
        parameters.push_back(&lstm_.StateBiases());
    }

private:
    Lstm lstm_;
    /** @brief States bound by Graph::BindStates (null: zero states) and the place of this node's in them. */
    float const* const* states_ = nullptr;
    std::size_t stateOffset_ = 0;
};

/**
 * @brief Self-attention between the present entities of a set: a set of the same shape, with
 *        the mask of the input.
 */
class SetAttentionNode final : public Node
{
public:
    SetAttentionNode(std::size_t capacity, std::size_t width, bool residual) : attention_(capacity, width, residual) {}

    char const* Type() const noexcept override { return "set_attention"; }
    std::vector<std::string> InputPorts() const override { return {"in"}; }
    std::vector<Shape> InputShapes() const override
    {
        return {Shape::Set(attention_.Capacity(), attention_.Width())};
    }
    Shape OutputShape() const override { return Shape::Set(attention_.Capacity(), attention_.Width()); }

    void Reserve(std::size_t rows) override { attention_.Reserve(rows); }
    Signal Forward(Signal const* inputs, std::size_t rows) override
    {
        return {attention_.Forward(inputs[0].values, inputs[0].mask, rows).data(), inputs[0].mask};
    }
    void Backward(float const* outputGradient, float* const* inputGradients, std::size_t rows) override
    {
        detail::Accumulate(inputGradients[0], attention_.Backward(outputGradient),
            rows * attention_.Capacity() * attention_.Width());
    }
    void Initialize(std::mt19937& rng) override { attention_.Initialize(rng); }
    void CollectParameters(std::vector<Parameter*>& parameters) override
    {
        parameters.push_back(&attention_.QueryWeights());
        parameters.push_back(&attention_.KeyWeights());
        parameters.push_back(&attention_.ValueWeights());
    }

    SetAttention& Layer() noexcept { return attention_; }

private:
    SetAttention attention_;
};

} // namespace ppokit::graph
