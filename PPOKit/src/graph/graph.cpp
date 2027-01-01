// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The graph itself: its construction, its storage, the forward and backward passes.
 */
#include "ppokit/graph/graph.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace ppokit::graph {

std::string Describe(Shape const& shape)
{
    if (shape.kind == SignalKind::Vector)
    {
        return "vector[" + std::to_string(shape.width) + "]";
    }
    return "set[" + std::to_string(shape.capacity) + " x " + std::to_string(shape.width) + "]";
}

double OrthogonalGain(Activation activation) noexcept
{
    switch (activation)
    {
    case Activation::Relu:
        return std::sqrt(2.0);
    case Activation::Tanh:
        return 5.0 / 3.0;
    // --- added activations: leaky relu as torch.nn.init.calculate_gain; elu and gelu, which it
    // does not list, take the gain of relu, the function they smooth; sigmoid 1 ---
    case Activation::LeakyRelu:
        return std::sqrt(2.0 / (1.0 + static_cast<double>(LeakyReluSlope) * static_cast<double>(LeakyReluSlope)));
    case Activation::Elu:
    case Activation::Gelu:
        return std::sqrt(2.0);
    case Activation::Sigmoid:
    // --- end of added activations ---
    case Activation::Identity:
        break;
    }
    return 1.0;
}

NodeId Graph::AddInput(std::string name, Shape shape)
{
    auto input = std::make_unique<InputNode>(shape);
    inputs_.push_back(input.get());
    return Append(std::move(name), std::move(input), {});
}

NodeId Graph::AddNode(std::string name, std::unique_ptr<Node> node, std::vector<NodeId> const& sources)
{
    if (!node)
    {
        throw std::invalid_argument("PPOKit graph: node '" + name + "' is empty");
    }
    auto const ports = node->InputPorts();
    auto const shapes = node->InputShapes();
    if (sources.size() != ports.size())
    {
        throw std::invalid_argument("PPOKit graph: node '" + name + "' (" + node->Type() + ") has "
            + std::to_string(ports.size()) + " input port(s), " + std::to_string(sources.size())
            + " source(s) given");
    }
    for (std::size_t port = 0; port < ports.size(); ++port)
    {
        if (sources[port] >= nodes_.size())
        {
            throw std::invalid_argument("PPOKit graph: port '" + name + "." + ports[port]
                + "' reads an unknown node (nodes must be added after their sources)");
        }
        Shape const given = nodes_[sources[port]].node->OutputShape();
        if (given != shapes[port])
        {
            throw std::invalid_argument("PPOKit graph: port '" + name + "." + ports[port] + "' expects "
                + Describe(shapes[port]) + ", node '" + nodes_[sources[port]].name + "' gives " + Describe(given));
        }
    }
    return Append(std::move(name), std::move(node), sources);
}

void Graph::AddOutput(NodeId node)
{
    if (node >= nodes_.size())
    {
        throw std::invalid_argument("PPOKit graph: unknown output node");
    }
    if (std::find(outputs_.begin(), outputs_.end(), node) != outputs_.end())
    {
        throw std::invalid_argument("PPOKit graph: node '" + nodes_[node].name + "' is already an output");
    }
    outputs_.push_back(node);
}

void Graph::Reserve(std::size_t rows)
{
    reservedRows_ = detail::RequireRows(rows);
    rows_ = 1;
    for (Entry& entry : nodes_)
    {
        entry.node->Reserve(rows);
        entry.outputGradient.assign(rows * entry.outputSize, 0.F);
    }
    // The gradient buffers moved: every node reads those of its sources again.
    for (Entry& entry : nodes_)
    {
        for (std::size_t port = 0; port < entry.sources.size(); ++port)
        {
            entry.inputGradients[port] = nodes_[entry.sources[port]].outputGradient.data();
        }
    }
}

void Graph::BindStates(float const* const* states) noexcept
{
    std::size_t offset = 0;
    for (NodeId const node : recurrent_)
    {
        nodes_[node].node->BindStates(states, offset);
        offset += nodes_[node].node->StateSize();
    }
}

void Graph::ReadStates(std::size_t row, float* states) const noexcept
{
    for (NodeId const node : recurrent_)
    {
        // The state of a node is its output (a gru) unless the node holds it apart (NextState: an lstm).
        float const* const held = nodes_[node].node->NextState(row);
        std::size_t const size = held != nullptr ? nodes_[node].node->StateSize() : nodes_[node].outputSize;
        states = std::copy_n(held != nullptr ? held : nodes_[node].output.values + row * size, size, states);
    }
}

std::size_t Graph::RowSize() const noexcept
{
    std::size_t size = 0;
    for (Entry const& entry : nodes_) size += entry.outputSize + entry.node->CacheSize();
    return size;
}

std::size_t Graph::ConvolutionPassRows(std::size_t requested) const noexcept
{
    // Target 64 MiB per graph for convolution buffers and node gradients. Other allocations
    // (e.g. the rollout) are independent. Chunk passes, never the optimizer's minibatch.
    constexpr std::size_t Budget = 64 * 1024 * 1024 / sizeof(float);
    std::size_t remaining = Budget;
    bool convolution = false;
    for (Entry const& entry : nodes_)
    {
        std::uint64_t const buffers = entry.node->ConvolutionSize();
        convolution = convolution || buffers != 0;
        remaining -= std::min(remaining, entry.outputSize);
        remaining -= static_cast<std::size_t>(std::min<std::uint64_t>(remaining, buffers));
    }
    return convolution ? std::min(requested, Budget / (Budget - remaining)) : requested;
}

void Graph::PrepareForInference() noexcept
{
    for (Entry& entry : nodes_) entry.node->PrepareForInference();
}

NodeId Graph::Find(std::string const& name) const
{
    for (NodeId node = 0; node < nodes_.size(); ++node)
    {
        if (nodes_[node].name == name)
        {
            return node;
        }
    }
    throw std::invalid_argument("PPOKit graph: no node named '" + name + "'");
}

void Graph::Initialize(std::mt19937& rng)
{
    for (auto& entry : nodes_)
    {
        if (initialization_ == graph::Initialization::Orthogonal)
        {
            if (InitializeOrthogonal(*entry.node, rng))
            {
                continue;
            }
        }
        entry.node->Initialize(rng);
    }
}

std::vector<Parameter*> Graph::Parameters()
{
    std::vector<Parameter*> parameters;
    for (auto& entry : nodes_)
    {
        entry.node->CollectParameters(parameters);
    }
    return parameters;
}

void Graph::ZeroGradients()
{
    zeroedParameters_.clear();
    for (auto& entry : nodes_)
    {
        entry.node->CollectParameters(zeroedParameters_);
    }
    for (Parameter* const parameter : zeroedParameters_)
    {
        parameter->ZeroGradient();
    }
}

Signal Graph::Forward(std::vector<Signal> const& inputs, std::size_t rows)
{
    detail::RequireReservedRows(rows, reservedRows_);
    if (inputs.size() != inputs_.size())
    {
        throw std::invalid_argument("PPOKit graph: " + std::to_string(inputs_.size()) + " input(s) expected, "
            + std::to_string(inputs.size()) + " given");
    }
    for (std::size_t index = 0; index < inputs.size(); ++index)
    {
        bool const isSet = inputs_[index]->OutputShape().kind == SignalKind::Set;
        if (inputs[index].values == nullptr || (isSet && inputs[index].mask == nullptr))
        {
            throw std::invalid_argument("PPOKit graph: input " + std::to_string(index + 1)
                + (isSet ? " needs values and a presence mask" : " needs values"));
        }
        inputs_[index]->Bind(inputs[index]);
    }
    for (auto& entry : nodes_)
    {
        for (std::size_t port = 0; port < entry.sources.size(); ++port)
        {
            entry.inputSignals[port] = nodes_[entry.sources[port]].output;
        }
        entry.output = entry.node->Forward(entry.inputSignals.data(), rows);
    }
    rows_ = rows;
    return nodes_[OutputNode(0)].output;
}

void Graph::Backward(float const* outputGradient)
{
    if (outputs_.size() != 1)
    {
        throw std::invalid_argument("PPOKit graph: one gradient per output is required");
    }
    Backward(&outputGradient, 1);
}

void Graph::Backward(float const* const* outputGradients, std::size_t count)
{
    if (count != outputs_.size() || outputs_.empty())
    {
        throw std::invalid_argument("PPOKit graph: " + std::to_string(outputs_.size()) + " output gradient(s) expected, "
            + std::to_string(count) + " given");
    }
    for (auto& entry : nodes_)
    {
        std::fill(entry.outputGradient.begin(), entry.outputGradient.begin() + rows_ * entry.outputSize, 0.F);
    }
    for (std::size_t output = 0; output < count; ++output)
    {
        if (outputGradients[output] != nullptr)
        {
            SeedGradient(outputs_[output], outputGradients[output]);
        }
    }
    for (auto entry = nodes_.rbegin(); entry != nodes_.rend(); ++entry)
    {
        if (entry->skipped)
        {
            continue;
        }
        entry->node->Backward(entry->outputGradient.data(), entry->inputGradients.data(), rows_);
    }
}

void Graph::SkipInputGradients()
{
    for (Entry& entry : nodes_)
    {
        std::vector<Parameter*> parameters;
        entry.node->CollectParameters(parameters);
        entry.skipped = parameters.empty();
        for (NodeId const source : entry.sources)
        {
            entry.skipped = entry.skipped && nodes_[source].skipped;
        }
        for (std::size_t port = 0; port < entry.sources.size(); ++port)
        {
            if (!entry.skipped && nodes_[entry.sources[port]].skipped)
            {
                entry.node->SkipInputGradient(port);
            }
        }
    }
}

void Graph::SeparateGradients(std::vector<std::size_t> const& inputs)
{
    for (Entry& entry : nodes_)
    {
        std::vector<Parameter*> parameters;
        entry.node->CollectParameters(parameters);
        entry.constant = parameters.empty();
        entry.reached = std::any_of(inputs.begin(), inputs.end(),
            [&](std::size_t input) { return inputs_.at(input) == entry.node.get(); });
        entry.passes = false;
        for (NodeId const source : entry.sources)
        {
            entry.reached = entry.reached || nodes_[source].reached;
            entry.passes = entry.passes || !nodes_[source].constant;
        }
        entry.constant = entry.constant && !entry.passes;
    }
}

void Graph::BackwardToParameters(float const* outputGradient)
{
    Differentiate(outputGradient, Gradients::Parameters);
}

NodeId Graph::InputId(std::size_t input) const
{
    Node const* const wanted = inputs_.at(input);
    NodeId node = 0;
    while (nodes_[node].node.get() != wanted) ++node;
    return node;
}

bool Graph::InitializeOrthogonal(Node& node, std::mt19937& rng)
{
    if (auto* const dense = dynamic_cast<DenseNode*>(&node))
    {
        dense->Layer().InitializeOrthogonal(rng, OrthogonalGain(dense->Layer().ActivationKind()));
        return true;
    }
    if (auto* const mlp = dynamic_cast<MlpNode*>(&node))
    {
        for (Dense& layer : mlp->Layers())
        {
            layer.InitializeOrthogonal(rng, OrthogonalGain(layer.ActivationKind()));
        }
        return true;
    }
    if (auto* const head = dynamic_cast<HeadNode*>(&node))
    {
        head->Layer().InitializeOrthogonal(rng, head->Kind() == HeadKind::Value ? ValueHeadGain : PolicyHeadGain);
        if (head->LogStdLayer() != nullptr)
        {
            head->LogStdLayer()->Initialize(rng);
        }
        return true;
    }
    return false;
}

NodeId Graph::Append(std::string name, std::unique_ptr<Node> node, std::vector<NodeId> const& sources)
{
    for (auto const& entry : nodes_)
    {
        if (entry.name == name)
        {
            throw std::invalid_argument("PPOKit graph: node '" + name + "' is defined twice");
        }
    }
    Entry entry;
    entry.name = std::move(name);
    entry.outputSize = node->OutputShape().Size();
    entry.outputGradient.assign(reservedRows_ * entry.outputSize, 0.F);
    node->Reserve(reservedRows_);
    entry.node = std::move(node);
    entry.sources = sources;
    entry.inputSignals.resize(sources.size());
    nodes_.push_back(std::move(entry));
    // Moving entries keeps the heap buffers of outputGradient, so pointers taken
    // before this push_back stay valid; only the new entry needs its own.
    auto& added = nodes_.back();
    for (NodeId const source : added.sources)
    {
        added.inputGradients.push_back(nodes_[source].outputGradient.data());
    }
    if (added.node->StateSize() != 0)
    {
        recurrent_.push_back(nodes_.size() - 1);
        stateSize_ += added.node->StateSize();
    }
    return nodes_.size() - 1;
}

NodeId Graph::OutputNode(std::size_t output) const
{
    if (output >= outputs_.size())
    {
        throw std::logic_error("PPOKit graph: output " + std::to_string(output) + " is not declared");
    }
    return outputs_[output];
}

void Graph::Differentiate(float const* outputGradient, Gradients wanted)
{
    if (outputs_.size() != 1)
    {
        throw std::invalid_argument("PPOKit graph: one gradient per output is required");
    }
    for (Entry& entry : nodes_)
    {
        std::fill(entry.outputGradient.begin(), entry.outputGradient.begin() + rows_ * entry.outputSize, 0.F);
    }
    SeedGradient(outputs_[0], outputGradient);
    for (auto entry = nodes_.rbegin(); entry != nodes_.rend(); ++entry)
    {
        bool const inputs = wanted == Gradients::Inputs;
        if (inputs ? !entry->reached : entry->constant)
        {
            continue;
        }
        /** Whatever happens, an ordinary Backward computes everything. */
        struct Selection final
        {
            Selection(Node& selected, Gradients gradients) noexcept : node(selected)
            {
                node.SelectGradients(gradients);
            }
            ~Selection() { node.SelectGradients(Gradients::All); }
            Selection(Selection const&) = delete;
            Selection& operator=(Selection const&) = delete;
            Node& node;
        };
        Selection const selection(*entry->node,
            inputs ? Gradients::Inputs : entry->passes ? Gradients::All : Gradients::Parameters);
        entry->node->Backward(entry->outputGradient.data(), entry->inputGradients.data(), rows_);
    }
}

void Graph::SeedGradient(NodeId node, float const* gradient) noexcept
{
    Entry& entry = nodes_[node];
    for (std::size_t index = 0; index < rows_ * entry.outputSize; ++index)
    {
        entry.outputGradient[index] += gradient[index];
    }
}

} // namespace ppokit::graph
