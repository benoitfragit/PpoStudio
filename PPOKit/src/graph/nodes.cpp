// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The nodes of graph.hpp: each one wires a block of blocks.hpp to the ports of a graph.
 */
#include "ppokit/graph/graph.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace ppokit::graph {

InputNode::InputNode(Shape shape)
    : shape_(shape)
{
    if (shape.Size() == 0)
    {
        throw std::invalid_argument("PPOKit input: the size must be positive");
    }
}

Signal DenseNode::Forward(Signal const* inputs, std::size_t rows)
{
    return {dense_.Forward(inputs[0].values, rows).data(), nullptr};
}

void DenseNode::Backward(float const* outputGradient, float* const* inputGradients, std::size_t rows)
{
    detail::Accumulate(inputGradients[0], dense_.Backward(outputGradient), rows * dense_.Inputs());
}

void DenseNode::CollectParameters(std::vector<Parameter*>& parameters)
{
    parameters.push_back(&dense_.Weights());
    parameters.push_back(&dense_.Biases());
}

MlpNode::MlpNode(std::size_t inputs, std::size_t layers, std::size_t width, Activation activation)
{
    if (layers == 0)
    {
        throw std::invalid_argument("PPOKit mlp: at least one layer is required");
    }
    layers_.reserve(layers);
    for (std::size_t layer = 0; layer < layers; ++layer)
    {
        layers_.emplace_back(layer == 0 ? inputs : width, width, activation);
    }
}

void MlpNode::Reserve(std::size_t rows)
{
    for (Dense& layer : layers_)
    {
        layer.Reserve(rows);
    }
}

Signal MlpNode::Forward(Signal const* inputs, std::size_t rows)
{
    float const* values = inputs[0].values;
    for (Dense& layer : layers_)
    {
        values = layer.Forward(values, rows).data();
    }
    return {values, nullptr};
}

void MlpNode::Backward(float const* outputGradient, float* const* inputGradients, std::size_t rows)
{
    float const* gradient = outputGradient;
    for (auto layer = layers_.rbegin(); layer != layers_.rend(); ++layer)
    {
        gradient = layer->Backward(gradient).data();
    }
    for (std::size_t index = 0; index < rows * layers_.front().Inputs(); ++index)
    {
        inputGradients[0][index] += gradient[index];
    }
}

void MlpNode::SelectGradients(Gradients gradients) noexcept
{
    // Between two layers the gradient always passes: only that of the first input can be left out.
    for (Dense& layer : layers_)
    {
        bool const inside = gradients == Gradients::Parameters && &layer != &layers_.front();
        layer.SelectGradients(inside ? Gradients::All : gradients);
    }
}

void MlpNode::Initialize(std::mt19937& rng)
{
    for (Dense& layer : layers_)
    {
        layer.Initialize(rng);
    }
}

void MlpNode::CollectParameters(std::vector<Parameter*>& parameters)
{
    for (Dense& layer : layers_)
    {
        parameters.push_back(&layer.Weights());
        parameters.push_back(&layer.Biases());
    }
}

ConcatNode::ConcatNode(std::vector<std::size_t> widths)
    : widths_(std::move(widths))
{
    if (widths_.empty())
    {
        throw std::invalid_argument("PPOKit concat: at least one input is required");
    }
    for (std::size_t const width : widths_)
    {
        if (width == 0)
        {
            throw std::invalid_argument("PPOKit concat: input widths must be positive");
        }
        width_ += width;
    }
    output_.resize(width_);
}

std::vector<std::string> ConcatNode::InputPorts() const
{
    std::vector<std::string> ports;
    for (std::size_t index = 0; index < widths_.size(); ++index)
    {
        ports.push_back("in" + std::to_string(index + 1));
    }
    return ports;
}

std::vector<Shape> ConcatNode::InputShapes() const
{
    std::vector<Shape> shapes;
    for (std::size_t const width : widths_)
    {
        shapes.push_back(Shape::Vector(width));
    }
    return shapes;
}

Signal ConcatNode::Forward(Signal const* inputs, std::size_t rows)
{
    float* cursor = output_.data();
    for (std::size_t row = 0; row < rows; ++row)
    {
        for (std::size_t index = 0; index < widths_.size(); ++index)
        {
            float const* const values = inputs[index].values + row * widths_[index];
            cursor = std::copy(values, values + widths_[index], cursor);
        }
    }
    return {output_.data(), nullptr};
}

void ConcatNode::Backward(float const* outputGradient, float* const* inputGradients, std::size_t rows)
{
    for (std::size_t row = 0; row < rows; ++row)
    {
        for (std::size_t index = 0; index < widths_.size(); ++index)
        {
            float* const gradient = inputGradients[index] + row * widths_[index];
            for (std::size_t value = 0; value < widths_[index]; ++value)
            {
                gradient[value] += outputGradient[value];
            }
            outputGradient += widths_[index];
        }
    }
}

SelectNode::SelectNode(Shape input, std::vector<std::size_t> indices)
    : input_(input), indices_(std::move(indices)), output_(input_.capacity * indices_.size())
{
    if (indices_.empty())
    {
        throw std::invalid_argument("PPOKit select: at least one index is required");
    }
    for (std::size_t const index : indices_)
    {
        if (index >= input_.width)
        {
            throw std::invalid_argument("PPOKit select: index " + std::to_string(index)
                + " is outside an input of width " + std::to_string(input_.width));
        }
    }
}

SelectNode::SelectNode(std::size_t inputs, std::vector<std::size_t> indices)
    : SelectNode(Shape::Vector(inputs), std::move(indices))
{
}

Shape SelectNode::OutputShape() const
{
    // The capacity of a vector is one.
    return {input_.kind, input_.capacity, indices_.size()};
}

Signal SelectNode::Forward(Signal const* inputs, std::size_t rows)
{
    std::size_t const picks = rows * input_.capacity;
    for (std::size_t pick = 0; pick < picks; ++pick)
    {
        float const* const values = inputs[0].values + pick * input_.width;
        float* const output = &output_[pick * indices_.size()];
        for (std::size_t position = 0; position < indices_.size(); ++position)
        {
            output[position] = values[indices_[position]];
        }
    }
    return {output_.data(), input_.kind == SignalKind::Set ? inputs[0].mask : nullptr};
}

void SelectNode::Backward(float const* outputGradient, float* const* inputGradients, std::size_t rows)
{
    std::size_t const picks = rows * input_.capacity;
    for (std::size_t pick = 0; pick < picks; ++pick)
    {
        float const* const gradient = outputGradient + pick * indices_.size();
        float* const inputGradient = inputGradients[0] + pick * input_.width;
        for (std::size_t position = 0; position < indices_.size(); ++position)
        {
            inputGradient[indices_[position]] += gradient[position];
        }
    }
}

ConcatSetsNode::ConcatSetsNode(std::vector<std::size_t> capacities, std::size_t width)
    : capacities_(std::move(capacities)), width_(width)
{
    if (capacities_.empty() || width_ == 0)
    {
        throw std::invalid_argument("PPOKit concat_sets: at least one set of positive width is required");
    }
    for (std::size_t const capacity : capacities_)
    {
        if (capacity == 0)
        {
            throw std::invalid_argument("PPOKit concat_sets: capacities must be positive");
        }
        capacity_ += capacity;
    }
    values_.resize(capacity_ * width_);
    mask_.resize(capacity_);
}

std::vector<std::string> ConcatSetsNode::InputPorts() const
{
    std::vector<std::string> ports;
    for (std::size_t index = 0; index < capacities_.size(); ++index)
    {
        ports.push_back("in" + std::to_string(index + 1));
    }
    return ports;
}

std::vector<Shape> ConcatSetsNode::InputShapes() const
{
    std::vector<Shape> shapes;
    for (std::size_t const capacity : capacities_)
    {
        shapes.push_back(Shape::Set(capacity, width_));
    }
    return shapes;
}

void ConcatSetsNode::Reserve(std::size_t rows)
{
    values_.assign(rows * capacity_ * width_, 0.F);
    mask_.assign(rows * capacity_, 0);
}

Signal ConcatSetsNode::Forward(Signal const* inputs, std::size_t rows)
{
    float* values = values_.data();
    std::uint8_t* mask = mask_.data();
    for (std::size_t row = 0; row < rows; ++row)
    {
        for (std::size_t index = 0; index < capacities_.size(); ++index)
        {
            std::size_t const size = capacities_[index] * width_;
            float const* const inputValues = inputs[index].values + row * size;
            std::uint8_t const* const inputMask = inputs[index].mask + row * capacities_[index];
            values = std::copy(inputValues, inputValues + size, values);
            mask = std::copy(inputMask, inputMask + capacities_[index], mask);
        }
    }
    return {values_.data(), mask_.data()};
}

void ConcatSetsNode::Backward(float const* outputGradient, float* const* inputGradients, std::size_t rows)
{
    for (std::size_t row = 0; row < rows; ++row)
    {
        for (std::size_t index = 0; index < capacities_.size(); ++index)
        {
            std::size_t const size = capacities_[index] * width_;
            float* const gradient = inputGradients[index] + row * size;
            for (std::size_t value = 0; value < size; ++value)
            {
                gradient[value] += outputGradient[value];
            }
            outputGradient += size;
        }
    }
}

EntityEncoderNode::EntityEncoderNode(std::size_t capacity, std::size_t features, std::size_t width,
    Activation activation, bool encodeAbsent)
    : capacity_(capacity), features_(features), encoder_(capacity, features, width, activation, encodeAbsent)
{
}

Signal EntityEncoderNode::Forward(Signal const* inputs, std::size_t rows)
{
    return {encoder_.Forward(inputs[0].values, inputs[0].mask, rows).data(), inputs[0].mask};
}

void EntityEncoderNode::Backward(float const* outputGradient, float* const* inputGradients, std::size_t rows)
{
    detail::Accumulate(inputGradients[0], encoder_.Backward(outputGradient), rows * capacity_ * features_);
}

void EntityEncoderNode::CollectParameters(std::vector<Parameter*>& parameters)
{
    parameters.push_back(&encoder_.Layer().Weights());
    parameters.push_back(&encoder_.Layer().Biases());
}

MaskedAttentionNode::MaskedAttentionNode(std::size_t capacity, std::size_t width, bool separateKeys,
    std::optional<float> fill)
    : capacity_(capacity), width_(width), separateKeys_(separateKeys), attention_(capacity, width, fill)
{
}

std::vector<std::string> MaskedAttentionNode::InputPorts() const
{
    if (separateKeys_)
    {
        return {"query", "set", "keys"};
    }
    return {"query", "set"};
}

std::vector<Shape> MaskedAttentionNode::InputShapes() const
{
    if (separateKeys_)
    {
        return {Shape::Vector(width_), Shape::Set(capacity_, width_), Shape::Set(capacity_, width_)};
    }
    return {Shape::Vector(width_), Shape::Set(capacity_, width_)};
}

Signal MaskedAttentionNode::Forward(Signal const* inputs, std::size_t rows)
{
    float const* keys = separateKeys_ ? inputs[2].values : inputs[1].values;
    return {attention_.Forward(inputs[0].values, keys, inputs[1].values, inputs[1].mask, rows).data(), nullptr};
}

void MaskedAttentionNode::Backward(float const* outputGradient, float* const* inputGradients, std::size_t rows)
{
    std::size_t const setSize = rows * capacity_ * width_;
    attention_.Backward(outputGradient);
    detail::Accumulate(inputGradients[0], attention_.QueryGradient(), rows * width_);
    detail::Accumulate(inputGradients[1], attention_.SetGradient(), setSize);
    if (separateKeys_)
    {
        detail::Accumulate(inputGradients[2], attention_.KeyGradient(), setSize);
    }
}

MaskedPoolNode::MaskedPoolNode(std::size_t capacity, std::size_t width, PoolMode mode, std::optional<float> fill)
    : capacity_(capacity), width_(width), pool_(capacity, width, mode, fill)
{
}

Signal MaskedPoolNode::Forward(Signal const* inputs, std::size_t rows)
{
    return {pool_.Forward(inputs[0].values, inputs[0].mask, rows).data(), nullptr};
}

void MaskedPoolNode::Backward(float const* outputGradient, float* const* inputGradients, std::size_t rows)
{
    detail::Accumulate(inputGradients[0], pool_.Backward(outputGradient), rows * capacity_ * width_);
}

Conv1dNode::Conv1dNode(std::size_t inputs, std::size_t channels, std::size_t filters, std::size_t kernel,
    std::size_t stride, ConvPadding padding, Activation activation)
    : conv_(channels, LineLength(inputs, channels), filters, kernel, stride, padding, activation)
{
}

Signal Conv1dNode::Forward(Signal const* inputs, std::size_t rows)
{
    return {conv_.Forward(inputs[0].values, rows).data(), nullptr};
}

void Conv1dNode::Backward(float const* outputGradient, float* const* inputGradients, std::size_t rows)
{
    detail::Accumulate(inputGradients[0], conv_.Backward(outputGradient), rows * conv_.Inputs());
}

void Conv1dNode::CollectParameters(std::vector<Parameter*>& parameters)
{
    parameters.push_back(&conv_.Weights());
    parameters.push_back(&conv_.Biases());
}

std::size_t Conv1dNode::LineLength(std::size_t inputs, std::size_t channels)
{
    if (channels == 0 || inputs == 0 || inputs % channels != 0)
    {
        throw std::invalid_argument("PPOKit conv1d: input vector[" + std::to_string(inputs)
            + "] is not a multiple of channels " + std::to_string(channels)
            + " (the input holds its channels one after the other, all of the same length)");
    }
    return inputs / channels;
}

Conv2dNode::Conv2dNode(std::size_t inputs, std::size_t channels, std::size_t height, std::size_t width,
    std::size_t filters, std::size_t kernel, std::size_t stride, GridPadding padding, Activation activation)
    : conv_(RequireGrid(inputs, channels, height, width), height, width, filters, kernel, stride, padding,
          activation)
{
}

Signal Conv2dNode::Forward(Signal const* inputs, std::size_t rows)
{
    return {conv_.Forward(inputs[0].values, rows).data(), nullptr};
}

void Conv2dNode::Backward(float const* outputGradient, float* const* inputGradients, std::size_t rows)
{
    detail::Accumulate(inputGradients[0], conv_.Backward(outputGradient), rows * conv_.Inputs());
}

void Conv2dNode::CollectParameters(std::vector<Parameter*>& parameters)
{
    parameters.push_back(&conv_.Weights());
    parameters.push_back(&conv_.Biases());
}

std::size_t Conv2dNode::RequireGrid(std::size_t inputs, std::size_t channels, std::size_t height, std::size_t width)
{
    bool const fits = channels != 0 && height != 0 && width != 0 && inputs % channels == 0
        && (inputs / channels) % height == 0 && inputs / channels / height == width;
    if (!fits)
    {
        throw std::invalid_argument("PPOKit conv2d: input vector[" + std::to_string(inputs) + "] is not channels "
            + std::to_string(channels) + " x height " + std::to_string(height) + " x width "
            + std::to_string(width) + " (the input holds its channels one after the other, each one row "
              "after row: set \"height\" and \"width\" to the grid of the input)");
    }
    return channels;
}

void GruNode::BindStates(float const* const* states, std::size_t offset) noexcept
{
    states_ = states;
    stateOffset_ = offset;
}

Signal GruNode::Forward(Signal const* inputs, std::size_t rows)
{
    return {gru_.Forward(inputs[0].values, states_, stateOffset_, rows).data(), nullptr};
}

void GruNode::Backward(float const* outputGradient, float* const* inputGradients, std::size_t rows)
{
    detail::Accumulate(inputGradients[0], gru_.Backward(outputGradient), rows * gru_.Inputs());
}

void GruNode::CollectParameters(std::vector<Parameter*>& parameters)
{
    parameters.push_back(&gru_.InputWeights());
    parameters.push_back(&gru_.StateWeights());
    parameters.push_back(&gru_.InputBiases());
    parameters.push_back(&gru_.StateBiases());
}

HeadNode::HeadNode(HeadKind kind, std::size_t inputs, std::size_t outputs, float initialLogStd,
    LogStdSettings logStd)
    : kind_(kind), dense_(inputs, outputs, Activation::Identity),
      logStd_(kind == HeadKind::Gaussian && !logStd.stateDependent ? outputs : 0), logStdSettings_(logStd)
{
    if (kind == HeadKind::Value && outputs != 1)
    {
        throw std::invalid_argument("PPOKit value head: exactly one output is required");
    }
    if (logStd.stateDependent && kind != HeadKind::Gaussian)
    {
        throw std::invalid_argument("PPOKit head: only a Gaussian head has a log-std");
    }
    if (logStd.stateDependent)
    {
        if (!(logStd.minimum < logStd.maximum))
        {
            throw std::invalid_argument("PPOKit Gaussian head: the log-std bounds must be increasing");
        }
        logStdDense_ = std::make_unique<Dense>(inputs, outputs, Activation::Identity);
        currentLogStd_.assign(outputs, 0.F);
        logStdGradient_.assign(outputs, 0.F);
    }
    std::fill(logStd_.value.begin(), logStd_.value.end(), initialLogStd);
}

char const* HeadNode::Type() const noexcept
{
    switch (kind_)
    {
    case HeadKind::Gaussian:
        return "gaussian_head";
    case HeadKind::Bernoulli:
        return "bernoulli_head";
    case HeadKind::Categorical:
        return "categorical_head";
    case HeadKind::Value:
        break;
    }
    return "value";
}

void HeadNode::Reserve(std::size_t rows)
{
    dense_.Reserve(rows);
    if (logStdDense_ != nullptr)
    {
        logStdDense_->Reserve(rows);
        currentLogStd_.assign(rows * dense_.Outputs(), 0.F);
        logStdGradient_.assign(rows * dense_.Outputs(), 0.F);
    }
}

Signal HeadNode::Forward(Signal const* inputs, std::size_t rows)
{
    if (logStdDense_ != nullptr)
    {
        std::vector<float> const& raw = logStdDense_->Forward(inputs[0].values, rows);
        std::size_t const count = rows * dense_.Outputs();
        for (std::size_t output = 0; output < count; ++output)
        {
            currentLogStd_[output] = std::clamp(raw[output], logStdSettings_.minimum, logStdSettings_.maximum);
        }
        std::fill(logStdGradient_.begin(), logStdGradient_.begin() + count, 0.F);
    }
    return {dense_.Forward(inputs[0].values, rows).data(), nullptr};
}

void HeadNode::Backward(float const* outputGradient, float* const* inputGradients, std::size_t rows)
{
    std::size_t const inputSize = rows * dense_.Inputs();
    detail::Accumulate(inputGradients[0], dense_.Backward(outputGradient), inputSize);
    if (logStdDense_ == nullptr)
    {
        return;
    }
    // The clamp passes the gradient inside its bounds only (as torch.clamp).
    std::vector<float> const& raw = logStdDense_->Output();
    std::size_t const count = rows * dense_.Outputs();
    for (std::size_t output = 0; output < count; ++output)
    {
        bool const inside = raw[output] >= logStdSettings_.minimum && raw[output] <= logStdSettings_.maximum;
        if (!inside)
        {
            logStdGradient_[output] = 0.F;
        }
    }
    detail::Accumulate(inputGradients[0], logStdDense_->Backward(logStdGradient_.data()), inputSize);
}

void HeadNode::SelectGradients(Gradients gradients) noexcept
{
    dense_.SelectGradients(gradients);
    if (logStdDense_ != nullptr)
    {
        logStdDense_->SelectGradients(gradients);
    }
}

void HeadNode::Initialize(std::mt19937& rng)
{
    dense_.Initialize(rng);
    if (logStdDense_ != nullptr)
    {
        logStdDense_->Initialize(rng);
    }
}

void HeadNode::CollectParameters(std::vector<Parameter*>& parameters)
{
    parameters.push_back(&dense_.Weights());
    parameters.push_back(&dense_.Biases());
    if (logStdDense_ != nullptr)
    {
        parameters.push_back(&logStdDense_->Weights());
        parameters.push_back(&logStdDense_->Biases());
    }
    else if (kind_ == HeadKind::Gaussian)
    {
        parameters.push_back(&logStd_);
    }
}

float HeadNode::CurrentLogStd(std::size_t component) const
{
    if (logStdDense_ == nullptr)
    {
        return logStd_.value.at(component);
    }
    // The computed values hold every reserved row: the first row ends after the outputs.
    if (component >= dense_.Outputs())
    {
        throw std::out_of_range("PPOKit Gaussian head: no such component");
    }
    return currentLogStd_[component];
}

} // namespace ppokit::graph
