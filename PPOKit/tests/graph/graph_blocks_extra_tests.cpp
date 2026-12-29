// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/graph_blocks_extra_tests.cpp
 * @brief The blocks and activations added after the first sixteen (ppokit/graph/blocks_extra.hpp):
 *        the same proofs for each.
 * @details Every block goes through one harness, as a node of a graph:
 * - gradients of its inputs and parameters against centred finite differences of the loss
 *   L = sum_k c_k y_k (fixed random c), sets with absent entities and an empty row;
 * - a batch equals its rows passed one by one, bit for bit: outputs, input gradients and
 *   accumulated parameter gradients (the rule of the engine), and a pass does not allocate
 *   (the global operator new of this program counts its calls);
 * - a round trip of its parameters through the tensors of a checkpoint gives the same outputs;
 * then values computed by hand, a tiny training that learns, and, through `ppokit.graph/2`,
 * parameters read, shapes inferred, identity, and one message per refusal.
 */
#include "ppokit/editor/graph_document.hpp"
#include "ppokit/graph/adam.hpp"
#include "ppokit/graph/checkpoint_io.hpp"
#include "ppokit/schema/block_graph_schema.hpp"

#include "support/exact_values.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <new>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

/** @brief Calls of the global operator new of this program (see CheckBatches: a pass allocates nothing). */
std::atomic<long> allocations{0};

} // namespace

void* operator new(std::size_t size)
{
    ++allocations;
    if (void* const memory = std::malloc(size == 0 ? 1 : size))
    {
        return memory;
    }
    throw std::bad_alloc();
}

void operator delete(void* memory) noexcept
{
    std::free(memory);
}

void operator delete(void* memory, std::size_t) noexcept
{
    std::free(memory);
}

namespace {

using namespace ppokit;
using namespace ppokit::graph;
using schema::BlockGraphSchema;
using schema::SchemaError;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

bool Near(float value, double expected, double tolerance = 1e-6)
{
    return std::abs(static_cast<double>(value) - expected) <= tolerance;
}

bool SameBits(float const* left, float const* right, std::size_t count)
{
    return std::memcmp(left, right, count * sizeof(float)) == 0;
}

/** @brief Replaces the first occurrence of `from`; the test fails loudly if it is absent. */
std::string Replace(std::string text, std::string const& from, std::string const& to)
{
    std::size_t const position = text.find(from);
    if (position == std::string::npos)
    {
        std::cerr << "test setup: '" << from << "' not found\n";
        ++failures;
        return text;
    }
    return text.replace(position, from.size(), to);
}

schema::BlockSpec const* FindBlock(schema::BlockNetworkSpec const& network, std::string const& name)
{
    for (schema::BlockSpec const& block : network.blocks)
    {
        if (block.name == name)
        {
            return &block;
        }
    }
    return nullptr;
}

/** @brief The message of the SchemaError a network raises, empty when it is accepted. */
std::string RefusalOf(std::string const& text, schema::TaskSchema const& task)
{
    try
    {
        schema::ParseBlockGraph(text, "graph.json", task);
    }
    catch (SchemaError const& error)
    {
        return error.what();
    }
    return {};
}

void ExpectError(std::string const& text, schema::TaskSchema const& task, std::string const& description,
    std::string const& expected)
{
    std::string const message = RefusalOf(text, task);
    if (message.find(expected) == std::string::npos)
    {
        std::cerr << "FAILED: " << description << ": expected '" << expected << "', got '" << message << "'\n";
        ++failures;
    }
}

// ---------------------------------------------------------------------------------------
// Harness: one node between graph inputs and a graph output.
// ---------------------------------------------------------------------------------------

using NodeFactory = std::function<std::unique_ptr<Node>()>;

/** @brief What the harness may vary for a block. */
struct HarnessOptions final
{
    /** @brief Fills the rows of input `port`; uniform in [-1, 1] when empty. */
    std::function<void(std::vector<float>& values, std::size_t port, std::mt19937& rng)> fill;
    /** @brief False for inputs that are not differentiable (the indices of an embedding). */
    bool inputGradients = true;
    /** @brief Changes the parameters after their initialization (e.g. gains away from one). */
    std::function<void(Graph& graph, unsigned seed)> afterInitialize;
};

/** @brief A node wired to one graph input per port, and the rows of a pass. */
struct Harness final
{
    Graph graph;
    std::vector<NodeId> inputs;
    std::vector<Shape> shapes;
    NodeId node = 0;
    std::size_t outputSize = 0;
    std::vector<std::vector<float>> values;
    std::vector<std::vector<std::uint8_t>> masks;
    /** @brief dL/dy of every row. */
    std::vector<float> seed;

    /** @brief The signals of rows `first .. first + rows`. */
    std::vector<Signal> Signals(std::size_t first) const
    {
        std::vector<Signal> signals;
        for (std::size_t port = 0; port < shapes.size(); ++port)
        {
            Signal signal{values[port].data() + first * shapes[port].Size(), nullptr};
            if (shapes[port].kind == SignalKind::Set)
            {
                signal.mask = masks[port].data() + first * shapes[port].capacity;
            }
            signals.push_back(signal);
        }
        return signals;
    }

    /** @brief Forward and backward of rows `first .. first + rows`, parameter gradients accumulating. */
    void Run(std::size_t first, std::size_t rows)
    {
        graph.Forward(Signals(first), rows);
        graph.Backward(seed.data() + first * outputSize);
    }

    /** @brief L = sum of seed x output over rows `0 .. rows`. */
    double Loss(std::size_t rows)
    {
        float const* const output = graph.Forward(Signals(0), rows).values;
        double loss = 0.0;
        for (std::size_t index = 0; index < rows * outputSize; ++index)
        {
            loss += static_cast<double>(seed[index]) * output[index];
        }
        return loss;
    }
};

std::unique_ptr<Harness> MakeHarness(NodeFactory const& factory, std::size_t rows, unsigned seed,
    HarnessOptions const& options = {})
{
    auto harness = std::make_unique<Harness>();
    std::unique_ptr<Node> node = factory();
    harness->shapes = node->InputShapes();
    harness->outputSize = node->OutputShape().Size();
    std::vector<std::string> const ports = node->InputPorts();
    for (std::size_t port = 0; port < ports.size(); ++port)
    {
        harness->inputs.push_back(harness->graph.AddInput(ports[port], harness->shapes[port]));
    }
    harness->node = harness->graph.AddNode("block", std::move(node), harness->inputs);
    harness->graph.AddOutput(harness->node);
    harness->graph.Reserve(rows);
    std::mt19937 rng(seed);
    harness->graph.Initialize(rng);
    if (options.afterInitialize)
    {
        options.afterInitialize(harness->graph, seed);
    }
    std::uniform_real_distribution<float> uniform(-1.F, 1.F);
    for (std::size_t port = 0; port < ports.size(); ++port)
    {
        Shape const shape = harness->shapes[port];
        harness->values.emplace_back(rows * shape.Size());
        if (options.fill)
        {
            options.fill(harness->values.back(), port, rng);
        }
        else
        {
            for (float& value : harness->values.back())
            {
                value = uniform(rng);
            }
        }
        harness->masks.emplace_back(rows * shape.capacity, 1);
        if (shape.kind == SignalKind::Set)
        {
            for (std::size_t row = 0; row < rows; ++row)
            {
                for (std::size_t entity = 0; entity < shape.capacity; ++entity)
                {
                    // Row 1 is an empty set (when there is one); the others miss some entities.
                    bool const present = !(rows > 1 && row == 1) && (entity + row) % 3 != 1;
                    harness->masks.back()[row * shape.capacity + entity] = present ? 1 : 0;
                }
            }
        }
    }
    harness->seed.resize(rows * harness->outputSize);
    for (float& value : harness->seed)
    {
        value = uniform(rng);
    }
    return harness;
}

/** @brief Centred finite difference of the loss in `value` against `analytic`. */
bool MatchesFiniteDifference(Harness& harness, std::size_t rows, float& value, float analytic)
{
    constexpr float Step = 1e-3F;
    float const original = value;
    value = original + Step;
    double const plus = harness.Loss(rows);
    value = original - Step;
    double const minus = harness.Loss(rows);
    value = original;
    double const numerical = (plus - minus) / (2.0 * Step);
    bool const matches = std::abs(numerical - analytic) <= 2e-3 + 2e-2 * std::abs(numerical);
    if (!matches)
    {
        std::cerr << "  finite difference " << numerical << ", analytic " << analytic << '\n';
    }
    return matches;
}

/** @brief Gradients of every input value and every parameter of a pass of `rows` rows. */
void CheckGradients(std::string const& name, NodeFactory const& factory, std::size_t rows = 2, unsigned seed = 11,
    HarnessOptions const& options = {})
{
    auto const harness = MakeHarness(factory, rows, seed, options);
    harness->graph.ZeroGradients();
    harness->Run(0, rows);
    bool inputsMatch = true;
    for (std::size_t port = 0; port < harness->inputs.size() && options.inputGradients; ++port)
    {
        std::vector<float> const gradient = harness->graph.OutputGradient(harness->inputs[port]);
        for (std::size_t index = 0; index < rows * harness->shapes[port].Size(); ++index)
        {
            inputsMatch = MatchesFiniteDifference(*harness, rows, harness->values[port][index], gradient[index])
                && inputsMatch;
        }
    }
    Check(inputsMatch, name + ": input gradients match finite differences");
    // The accumulated gradients are copied first: the passes of the finite differences do not touch them.
    bool parametersMatch = true;
    std::size_t count = 0;
    for (Parameter* const parameter : harness->graph.Parameters())
    {
        std::vector<float> const gradient = parameter->gradient;
        for (std::size_t index = 0; index < gradient.size(); ++index)
        {
            parametersMatch =
                MatchesFiniteDifference(*harness, rows, parameter->value[index], gradient[index]) && parametersMatch;
            ++count;
        }
    }
    Check(parametersMatch, name + ": parameter gradients match finite differences");
    (void)count;
}

/** @brief A pass of several rows equals the same rows one by one, bit for bit. */
void CheckBatches(std::string const& name, NodeFactory const& factory, std::size_t rows = 5, unsigned seed = 23,
    HarnessOptions const& options = {})
{
    auto const harness = MakeHarness(factory, rows, seed, options);
    Graph& graph = harness->graph;
    graph.ZeroGradients();
    harness->Run(0, rows);
    std::vector<float> const outputs(graph.OutputOf(harness->node).values,
        graph.OutputOf(harness->node).values + rows * harness->outputSize);
    std::vector<std::vector<float>> inputGradients;
    for (NodeId const input : harness->inputs)
    {
        inputGradients.push_back(graph.OutputGradient(input));
    }
    std::vector<std::vector<float>> parameterGradients;
    for (Parameter* const parameter : graph.Parameters())
    {
        parameterGradients.push_back(parameter->gradient);
    }
    bool same = true;
    graph.ZeroGradients();
    for (std::size_t row = 0; row < rows; ++row)
    {
        harness->Run(row, 1);
        same = same && SameBits(graph.OutputOf(harness->node).values, &outputs[row * harness->outputSize],
            harness->outputSize);
        for (std::size_t port = 0; port < harness->inputs.size(); ++port)
        {
            std::size_t const size = harness->shapes[port].Size();
            same = same && SameBits(graph.OutputGradient(harness->inputs[port]).data(),
                &inputGradients[port][row * size], size);
        }
    }
    Check(same, name + ": a batch gives the outputs and input gradients of its rows one by one, bit for bit");
    bool sameParameters = true;
    std::size_t tensor = 0;
    for (Parameter* const parameter : graph.Parameters())
    {
        sameParameters = sameParameters && parameter->gradient.size() == parameterGradients[tensor].size()
            && SameBits(parameter->gradient.data(), parameterGradients[tensor].data(), parameter->gradient.size());
        ++tensor;
    }
    Check(sameParameters, name + ": a batch accumulates the parameter gradients of its rows one by one, bit for bit");
    // Fewer rows than reserved, then all of them again: nothing of a pass leaks into the next.
    harness->Run(0, 2);
    harness->Run(0, rows);
    // Every buffer has its size since Reserve: a pass allocates nothing.
    std::vector<Signal> const signals = harness->Signals(0);
    long const before = allocations;
    graph.Forward(signals, rows);
    graph.Backward(harness->seed.data());
    bool const allocated = allocations != before;
    Check(!allocated, name + ": a forward and a backward pass do not allocate");
    Check(SameBits(graph.OutputOf(harness->node).values, outputs.data(), outputs.size()),
        name + ": a pass does not depend on the passes before it");
}

/**
 * @brief The parameters written as checkpoint tensors and read into a second node, built the
 *        same way and initialized differently, give the same outputs bit for bit.
 * @param tensors Number of parameter tensors the block must write.
 */
void CheckRoundTrip(std::string const& name, NodeFactory const& factory, std::size_t tensors,
    HarnessOptions const& options = {})
{
    constexpr std::size_t Rows = 3;
    auto const saved = MakeHarness(factory, Rows, 31, options);
    auto const loaded = MakeHarness(factory, Rows, 32, options);
    loaded->values = saved->values;
    loaded->masks = saved->masks;
    std::stringstream file;
    checkpoint::WriteTensors(file, "actor", saved->graph.Parameters());
    std::vector<Parameter*> const parameters = loaded->graph.Parameters();
    Check(parameters.size() == tensors, name + ": " + std::to_string(tensors) + " parameter tensor(s) in a checkpoint");
    bool differs = tensors == 0;
    for (std::size_t tensor = 0; tensor < parameters.size(); ++tensor)
    {
        differs = differs || parameters[tensor]->value != saved->graph.Parameters()[tensor]->value;
    }
    Check(differs, name + ": test setup: the second node starts from other parameters");
    try
    {
        checkpoint::Apply(checkpoint::ReadTensors(file, "actor", checkpoint::SizesOf(parameters), "test"), parameters);
    }
    catch (std::exception const& error)
    {
        Check(false, name + ": checkpoint tensors read back: " + error.what());
        return;
    }
    float const* const expected = saved->graph.Forward(saved->Signals(0), Rows).values;
    float const* const found = loaded->graph.Forward(loaded->Signals(0), Rows).values;
    Check(SameBits(expected, found, Rows * saved->outputSize),
        name + ": saved and loaded parameters give the same outputs, bit for bit");
}

/** @brief The three proofs every block owes. */
void CheckBlock(std::string const& name, NodeFactory const& factory, std::size_t tensors,
    HarnessOptions const& options = {})
{
    CheckGradients(name, factory, 2, 11, options);
    CheckBatches(name, factory, 5, 23, options);
    CheckRoundTrip(name, factory, tensors, options);
}

/** @brief True when building the node throws std::invalid_argument containing `expected`. */
bool Refuses(NodeFactory const& factory, std::string const& expected)
{
    try
    {
        factory();
    }
    catch (std::invalid_argument const& error)
    {
        if (std::string(error.what()).find(expected) != std::string::npos)
        {
            return true;
        }
        std::cerr << "  refused with: " << error.what() << '\n';
    }
    return false;
}

/** @brief True when `action` throws std::invalid_argument containing `expected`. */
bool Throws(std::function<void()> const& action, std::string const& expected)
{
    try
    {
        action();
    }
    catch (std::invalid_argument const& error)
    {
        if (std::string(error.what()).find(expected) != std::string::npos)
        {
            return true;
        }
        std::cerr << "  refused with: " << error.what() << '\n';
    }
    return false;
}

// ---------------------------------------------------------------------------------------
// Activations: elu, leaky_relu, gelu, sigmoid
// ---------------------------------------------------------------------------------------

struct NamedActivation final
{
    char const* name;
    Activation activation;
};

constexpr NamedActivation AddedActivations[] = {
    {"elu", Activation::Elu},
    {"leaky_relu", Activation::LeakyRelu},
    {"gelu", Activation::Gelu},
    {"sigmoid", Activation::Sigmoid},
};

void ActivationsByHand()
{
    // The three first activations keep their numbers: they are part of the identity of a network.
    static_assert(static_cast<int>(Activation::Identity) == 0 && static_cast<int>(Activation::Relu) == 1
        && static_cast<int>(Activation::Tanh) == 2);
    Check(Activate(Activation::Elu, 2.F) == 2.F && Near(Activate(Activation::Elu, -1.F), std::exp(-1.0) - 1.0)
            && Activate(Activation::Elu, 0.F) == 0.F,
        "elu: x above zero, exp(x) - 1 below");
    Check(Activate(Activation::LeakyRelu, 3.F) == 3.F && Near(Activate(Activation::LeakyRelu, -2.F), -0.02),
        "leaky_relu: x above zero, 0.01 x below");
    // x Phi(x): Phi(1) = 0.8413447460685429, Phi(-2) = 0.0227501319481792.
    Check(Activate(Activation::Gelu, 0.F) == 0.F && Near(Activate(Activation::Gelu, 1.F), 0.8413447460685429)
            && Near(Activate(Activation::Gelu, -2.F), -2.0 * 0.0227501319481792),
        "gelu: x Phi(x), the exact form (erf)");
    Check(Activate(Activation::Sigmoid, 0.F) == 0.5F && Near(Activate(Activation::Sigmoid, 2.F), 1.0 / (1.0 + std::exp(-2.0))),
        "sigmoid: 1 / (1 + exp(-x))");
    // Slopes against a centred difference, on both sides of zero.
    for (NamedActivation const& added : AddedActivations)
    {
        bool matches = true;
        for (float const x : {-3.F, -0.7F, -0.05F, 0.05F, 0.4F, 2.5F})
        {
            constexpr double Step = 1e-3;
            double const numerical = (static_cast<double>(Activate(added.activation, x + static_cast<float>(Step)))
                                         - Activate(added.activation, x - static_cast<float>(Step)))
                / (2.0 * Step);
            float const slope = ActivationSlope(added.activation, x, Activate(added.activation, x));
            matches = matches && std::abs(numerical - slope) < 2e-3;
        }
        Check(matches, std::string(added.name) + ": the slope is the derivative");
    }
    Check(Near(static_cast<float>(OrthogonalGain(Activation::LeakyRelu)), std::sqrt(2.0 / 1.0001))
            && OrthogonalGain(Activation::Elu) == std::sqrt(2.0) && OrthogonalGain(Activation::Gelu) == std::sqrt(2.0)
            && OrthogonalGain(Activation::Sigmoid) == 1.0,
        "added activations: gains of the orthogonal initialization");
}

void ActivationsInBlocks()
{
    for (NamedActivation const& added : AddedActivations)
    {
        Activation const activation = added.activation;
        std::string const name = added.name;
        CheckBlock("dense " + name, [=] { return std::make_unique<DenseNode>(4, 3, activation); }, 2);
        CheckBlock("mlp " + name, [=] { return std::make_unique<MlpNode>(3, 2, 4, activation); }, 4);
        CheckBlock("entity_encoder " + name, [=] { return std::make_unique<EntityEncoderNode>(4, 3, 2, activation); },
            2);
        CheckBlock("conv1d " + name,
            [=] { return std::make_unique<Conv1dNode>(6, 1, 2, 3, 1, ConvPadding::Circular, activation); }, 2);
        CheckBlock("conv2d " + name,
            [=] { return std::make_unique<Conv2dNode>(9, 1, 3, 3, 2, 2, 1, GridPadding::Zero, activation); }, 2);
    }
}

/** @brief Adam fits y = |x| through one hidden layer of each added activation. */
void ActivationsLearn()
{
    for (NamedActivation const& added : AddedActivations)
    {
        std::mt19937 rng(7);
        Graph graph;
        NodeId const in = graph.AddInput("in", Shape::Vector(1));
        NodeId const hidden = graph.AddNode("hidden", std::make_unique<DenseNode>(1, 8, added.activation), {in});
        graph.AddOutput(graph.AddNode("head", std::make_unique<HeadNode>(HeadKind::Value, 8, 1), {hidden}));
        constexpr std::size_t Rows = 9;
        graph.Reserve(Rows);
        graph.Initialize(rng);
        std::vector<float> inputs(Rows);
        std::vector<float> targets(Rows);
        for (std::size_t row = 0; row < Rows; ++row)
        {
            inputs[row] = -1.F + 0.25F * static_cast<float>(row);
            targets[row] = std::abs(inputs[row]);
        }
        AdamSettings settings;
        settings.learningRate = 0.02F;
        Adam adam(graph.Parameters(), settings);
        std::vector<float> gradient(Rows);
        double first = 0.0;
        double last = 0.0;
        for (int step = 0; step < 1500; ++step)
        {
            float const* const output = graph.Forward({{inputs.data(), nullptr}}, Rows).values;
            last = 0.0;
            for (std::size_t row = 0; row < Rows; ++row)
            {
                float const error = output[row] - targets[row];
                gradient[row] = 2.F * error / static_cast<float>(Rows);
                last += static_cast<double>(error) * error / Rows;
            }
            first = step == 0 ? last : first;
            graph.ZeroGradients();
            graph.Backward(gradient.data());
            adam.Step();
        }
        Check(last < 0.01 && last < 0.1 * first,
            std::string(added.name) + ": a hidden layer learns |x| (error " + std::to_string(last) + ")");
    }
}

std::string const ActivationNetwork = R"({
  "schema": "ppokit.graph/2",
  "actor": {
    "nodes": {
      "own": { "type": "input", "from": "observation.own" },
      "lidar": { "type": "input", "from": "observation.lidar" },
      "red": { "type": "input", "from": "observation.red_tracks" },
      "scan": { "type": "conv1d", "filters": 2, "kernel": 3, "stride": 4, "activation": "elu" },
      "embed": { "type": "entity_encoder", "width": 4, "activation": "leaky_relu" },
      "pooled": { "type": "masked_pool", "mode": "mean" },
      "seen": { "type": "dense", "width": 8, "activation": "sigmoid" },
      "joined": { "type": "concat" },
      "trunk": { "type": "mlp", "layers": 2, "width": 16, "activation": "gelu" },
      "policy": { "type": "gaussian_head" }
    },
    "edges": [ ["lidar", "scan"], ["red", "embed"], ["embed", "pooled"], ["own", "seen"],
               ["seen", "joined.in1"], ["scan", "joined.in2"], ["pooled", "joined.in3"],
               ["joined", "trunk"], ["trunk", "policy"] ]
  },
  "critic": {
    "nodes": { "own": { "type": "input", "from": "observation.own" },
               "trunk": { "type": "mlp", "layers": 1, "width": 8, "activation": "elu" },
               "value": { "type": "value" } },
    "edges": [ ["own", "trunk"], ["trunk", "value"] ]
  }
})";

/** @brief Runs both networks of a schema once on fixed inputs; true when every output is finite. */
bool RunsFinite(schema::BlockNetworkSpec const& network, unsigned seed)
{
    Graph built = schema::BuildGraph(network);
    std::mt19937 rng(seed);
    built.Initialize(rng);
    std::uniform_real_distribution<float> uniform(-1.F, 1.F);
    std::vector<std::vector<float>> values;
    std::vector<std::vector<std::uint8_t>> masks;
    std::vector<Signal> signals;
    for (std::size_t input = 0; input < built.InputCount(); ++input)
    {
        Shape const shape = built.InputShape(input);
        values.emplace_back(shape.Size());
        for (float& value : values.back())
        {
            value = uniform(rng);
        }
        masks.emplace_back(shape.capacity, 1);
        masks.back().back() = shape.capacity > 1 ? 0 : 1;
    }
    for (std::size_t input = 0; input < built.InputCount(); ++input)
    {
        bool const isSet = built.InputShape(input).kind == SignalKind::Set;
        signals.push_back({values[input].data(), isSet ? masks[input].data() : nullptr});
    }
    built.Forward(signals);
    bool finite = true;
    for (std::size_t output = 0; output < built.OutputCount(); ++output)
    {
        for (std::size_t index = 0; index < built.OutputShape(output).Size(); ++index)
        {
            finite = finite && std::isfinite(built.Output(output).values[index]);
        }
    }
    return finite;
}

void ActivationsInSchema(schema::TaskSchema const& blue)
{
    BlockGraphSchema const graphs = schema::ParseBlockGraph(ActivationNetwork, "graph.json", blue);
    Check(FindBlock(graphs.actor, "scan")->activation == Activation::Elu
            && FindBlock(graphs.actor, "embed")->activation == Activation::LeakyRelu
            && FindBlock(graphs.actor, "seen")->activation == Activation::Sigmoid
            && FindBlock(graphs.actor, "trunk")->activation == Activation::Gelu,
        "activations: elu, leaky_relu, sigmoid and gelu read on conv1d, entity_encoder, dense and mlp");
    Check(RunsFinite(graphs.actor, 3) && RunsFinite(graphs.critic, 4), "activations: the built networks run");
    std::uint64_t const identity = schema::ArtifactIdentityOf(blue, graphs).graphHash;
    for (char const* const other : {"tanh", "relu", "identity", "elu", "leaky_relu", "sigmoid"})
    {
        BlockGraphSchema const changed = schema::ParseBlockGraph(
            Replace(ActivationNetwork, R"("activation": "gelu")", std::string(R"("activation": ")") + other + "\""),
            "graph.json", blue);
        Check(schema::ArtifactIdentityOf(blue, changed).graphHash != identity,
            std::string("activations: gelu and ") + other + " are two networks (identity)");
    }
    ExpectError(Replace(ActivationNetwork, R"("activation": "gelu")", R"("activation": "swish")"), blue,
        "unknown activation",
        "actor.nodes.trunk.activation: expected \"tanh\", \"relu\", \"identity\", \"elu\", \"leaky_relu\", \"gelu\" "
        "or \"sigmoid\"");
    // A critic layer shares an actor layer of the same activation only.
    std::string const shared = Replace(Replace(ActivationNetwork, R"("seen": { "type": "dense", "width": 8, "activation": "sigmoid" })",
                                           R"("seen": { "type": "dense", "width": 8, "activation": "elu" })"),
        R"("trunk": { "type": "mlp", "layers": 1, "width": 8, "activation": "elu" })",
        R"("trunk": { "type": "dense", "width": 8, "activation": "elu", "share": "seen" })");
    Check(RefusalOf(shared, blue).empty(), "activations: a critic layer shares an actor layer of the same activation");
    ExpectError(Replace(shared, R"("activation": "elu", "share": "seen")", R"("activation": "gelu", "share": "seen")"),
        blue, "share another activation", "is not the same layer");
}

// ---------------------------------------------------------------------------------------
// Editor: what the palette offers for a block of blocks_extra.hpp
// ---------------------------------------------------------------------------------------

using editor::GraphDocument;
using editor::Network;
using schema::BlockType;

/** @brief The palette offers the block with a family and an explanation that says when to use it. */
void CheckOffered(char const* type, char const* family)
{
    editor::BlockInfo const* const info = editor::FindBlock(type);
    Check(info != nullptr && std::string(info->category) == family && std::string(info->title).size() > 2
            && std::string(info->help).size() > 120 && std::string(info->help).find("Use it") != std::string::npos,
        std::string(type) + ": offered by the palette in the family " + family + ", with when to use it");
}

/**
 * @brief A document whose actor is own -> (the caller's blocks) -> policy and whose critic is
 *        own -> value; `build` wires from `own` and returns the block the policy reads.
 */
template<typename Build>
GraphDocument DocumentWith(Build const& build)
{
    GraphDocument document;
    std::string const own = document.AddNode(Network::Actor, BlockType::Input, {0, 0});
    document.SetParameter(Network::Actor, own, "from", "observation.own");
    std::string const last = build(document, own);
    std::string const policy = document.AddNode(Network::Actor, BlockType::GaussianHead, {960, 0});
    document.Connect(Network::Actor, last, policy, "");
    std::string const state = document.AddNode(Network::Critic, BlockType::Input, {0, 0});
    document.SetParameter(Network::Critic, state, "from", "observation.own");
    std::string const value = document.AddNode(Network::Critic, BlockType::Value, {240, 0});
    document.Connect(Network::Critic, state, value, "");
    return document;
}

/** @brief The document validates, and what it saves parses for training and reopens identical. */
void CheckDocument(std::string const& name, GraphDocument const& document, schema::TaskSchema const& task)
{
    editor::Validation const validation = document.Validate(task);
    Check(validation.valid, name + ": a block from the palette is valid as soon as it is wired, got: "
            + validation.message);
    std::string const saved = document.GraphJson();
    Check(RefusalOf(saved, task).empty(), name + ": the saved graph parses for training: " + RefusalOf(saved, task));
    Check(GraphDocument::Open(saved).GraphJson() == saved, name + ": the saved graph reopens identical");
}

// ---------------------------------------------------------------------------------------
// layer_norm and add
// ---------------------------------------------------------------------------------------

/** @brief Gains and biases away from one and zero, so that their gradients are not trivial. */
HarnessOptions PerturbedParameters()
{
    HarnessOptions options;
    options.afterInitialize = [](Graph& graph, unsigned seed) {
        std::mt19937 rng(97 + seed);
        std::uniform_real_distribution<float> uniform(-0.5F, 0.5F);
        for (Parameter* const parameter : graph.Parameters())
        {
            for (float& value : parameter->value)
            {
                value += uniform(rng);
            }
        }
    };
    return options;
}

void LayerNormBlock()
{
    LayerNorm norm(4, 1e-12F);
    std::vector<float> const input{1.F, 2.F, 3.F, 4.F};
    // Mean 2.5, variance 1.25.
    std::vector<float> const& plain = norm.Forward(input.data());
    double const deviation = std::sqrt(1.25);
    Check(Near(plain[0], -1.5 / deviation) && Near(plain[1], -0.5 / deviation) && Near(plain[2], 0.5 / deviation)
            && Near(plain[3], 1.5 / deviation),
        "layer_norm: (x - mean) / standard deviation, with a gain of one and a bias of zero at first");
    norm.Gain().value = {2.F, 2.F, 2.F, 2.F};
    norm.Bias().value = {0.F, 1.F, 0.F, -1.F};
    std::vector<float> const& scaled = norm.Forward(input.data());
    Check(Near(scaled[1], 2.0 * -0.5 / deviation + 1.0) && Near(scaled[3], 2.0 * 1.5 / deviation - 1.0),
        "layer_norm: the gain multiplies and the bias adds, value by value");
    std::vector<float> const larger{10.F, 20.F, 30.F, 40.F};
    std::vector<float> const first = norm.Forward(input.data());
    std::vector<float> const second = norm.Forward(larger.data());
    bool invariant = true;
    for (std::size_t index = 0; index < 4; ++index)
    {
        invariant = invariant && Near(first[index], second[index], 1e-5);
    }
    Check(invariant, "layer_norm: the output does not depend on the scale of the input");
    LayerNorm guarded(3);
    std::vector<float> const constant{5.F, 5.F, 5.F};
    std::vector<float> const& flat = guarded.Forward(constant.data());
    Check(flat[0] == 0.F && flat[1] == 0.F && flat[2] == 0.F && guarded.Epsilon() == 1e-5F,
        "layer_norm: a constant row gives zeros (epsilon, 1e-5 by default, bounds the division)");
    std::mt19937 rng(5);
    std::mt19937 const before = rng;
    guarded.Gain().value[0] = 3.F;
    guarded.Initialize(rng);
    Check(rng == before && guarded.Gain().value[0] == 1.F && guarded.Bias().value[0] == 0.F,
        "layer_norm: initialized to a gain of one and a bias of zero, without drawing a number");

    CheckBlock("layer_norm", [] { return std::make_unique<LayerNormNode>(5, 1e-5F); }, 2, PerturbedParameters());
    CheckBlock("layer_norm with a large epsilon", [] { return std::make_unique<LayerNormNode>(3, 0.5F); }, 2,
        PerturbedParameters());
    Check(Refuses([] { return std::make_unique<LayerNormNode>(1, 1e-5F); }, "at least 2 values"),
        "layer_norm: one value alone is refused");
    Check(Refuses([] { return std::make_unique<LayerNormNode>(4, 0.F); }, "epsilon must be a positive number")
            && Refuses([] { return std::make_unique<LayerNormNode>(4, -1e-5F); }, "epsilon must be a positive number")
            && Refuses([] { return std::make_unique<LayerNormNode>(4, std::nanf("")); }, "epsilon must be a positive"),
        "layer_norm: an epsilon that is not positive is refused");
}

void AddBlock()
{
    AddVectorsNode add(3, 2);
    std::vector<float> const a{1.F, 2.F, 10.F, 20.F};
    std::vector<float> const b{0.5F, -2.F, 1.F, 1.F};
    std::vector<float> const c{0.25F, 0.F, -11.F, 4.F};
    add.Reserve(2);
    Signal const inputs[] = {{a.data(), nullptr}, {b.data(), nullptr}, {c.data(), nullptr}};
    float const* const sum = add.Forward(inputs, 2).values;
    Check(sum[0] == 1.75F && sum[1] == 0.F && sum[2] == 0.F && sum[3] == 25.F, "add: in1 + in2 + in3, row by row");
    Check((add.InputPorts() == std::vector<std::string>{"in1", "in2", "in3"}) && add.OutputShape() == Shape::Vector(2),
        "add: numbered ports, the output has the width of the inputs");
    CheckBlock("add", [] { return std::make_unique<AddVectorsNode>(3, 4); }, 0);
    Check(Refuses([] { return std::make_unique<AddVectorsNode>(1, 4); }, "at least two inputs"),
        "add: one input alone is refused");

    // A residual connection: y = x + dense(x); the gradient of x is the sum of both paths.
    std::mt19937 rng(41);
    Graph graph;
    NodeId const in = graph.AddInput("in", Shape::Vector(3));
    NodeId const branch = graph.AddNode("branch", std::make_unique<DenseNode>(3, 3, Activation::Tanh), {in});
    NodeId const joined = graph.AddNode("joined", std::make_unique<AddVectorsNode>(2, 3), {in, branch});
    graph.AddOutput(joined);
    graph.Initialize(rng);
    std::vector<float> x{0.3F, -0.6F, 0.9F};
    std::vector<float> const seed{1.F, -2.F, 0.5F};
    auto const loss = [&] {
        float const* const output = graph.Forward({{x.data(), nullptr}}).values;
        return static_cast<double>(seed[0]) * output[0] + static_cast<double>(seed[1]) * output[1]
            + static_cast<double>(seed[2]) * output[2];
    };
    loss();
    graph.ZeroGradients();
    graph.Backward(seed.data());
    std::vector<float> const gradient = graph.OutputGradient(in);
    bool matches = true;
    for (std::size_t index = 0; index < 3; ++index)
    {
        float const original = x[index];
        x[index] = original + 1e-3F;
        double const plus = loss();
        x[index] = original - 1e-3F;
        double const minus = loss();
        x[index] = original;
        matches = matches && std::abs((plus - minus) / 2e-3 - gradient[index]) < 2e-3;
    }
    Check(matches, "add: a residual connection sends the gradient through both paths");
    Check(Throws([&] { graph.AddNode("wrong", std::make_unique<AddVectorsNode>(2, 4), {in, branch}); },
              "port 'wrong.in1' expects vector[4], node 'in' gives vector[3]"),
        "add: an input of another width is refused with its port");
}

/** @brief A residual, normalized network fits a curve a linear layer cannot. */
void ResidualNetworkLearns()
{
    std::mt19937 rng(13);
    Graph graph;
    NodeId const in = graph.AddInput("in", Shape::Vector(1));
    NodeId const lifted = graph.AddNode("lifted", std::make_unique<DenseNode>(1, 8, Activation::Tanh), {in});
    NodeId const branch = graph.AddNode("branch", std::make_unique<DenseNode>(8, 8, Activation::Tanh), {lifted});
    NodeId const joined = graph.AddNode("joined", std::make_unique<AddVectorsNode>(2, 8), {lifted, branch});
    NodeId const normalized = graph.AddNode("normalized", std::make_unique<LayerNormNode>(8, 1e-5F), {joined});
    graph.AddOutput(graph.AddNode("head", std::make_unique<HeadNode>(HeadKind::Value, 8, 1), {normalized}));
    constexpr std::size_t Rows = 17;
    graph.Reserve(Rows);
    graph.Initialize(rng);
    std::vector<float> inputs(Rows);
    std::vector<float> targets(Rows);
    for (std::size_t row = 0; row < Rows; ++row)
    {
        inputs[row] = -1.F + 0.125F * static_cast<float>(row);
        targets[row] = std::sin(3.F * inputs[row]);
    }
    AdamSettings settings;
    settings.learningRate = 0.01F;
    Adam adam(graph.Parameters(), settings);
    std::vector<float> gradient(Rows);
    double first = 0.0;
    double last = 0.0;
    for (int step = 0; step < 2000; ++step)
    {
        float const* const output = graph.Forward({{inputs.data(), nullptr}}, Rows).values;
        last = 0.0;
        for (std::size_t row = 0; row < Rows; ++row)
        {
            float const error = output[row] - targets[row];
            gradient[row] = 2.F * error / static_cast<float>(Rows);
            last += static_cast<double>(error) * error / Rows;
        }
        first = step == 0 ? last : first;
        graph.ZeroGradients();
        graph.Backward(gradient.data());
        adam.Step();
    }
    Check(last < 0.01 && last < 0.05 * first,
        "layer_norm and add: a residual, normalized network learns sin(3x) (error " + std::to_string(last) + ")");
}

std::string const ResidualNetwork = R"({
  "schema": "ppokit.graph/2",
  "actor": {
    "nodes": {
      "own": { "type": "input", "from": "observation.own" },
      "lifted": { "type": "dense", "width": 16 },
      "branch": { "type": "mlp", "layers": 2, "width": 16 },
      "joined": { "type": "add" },
      "normalized": { "type": "layer_norm", "epsilon": 0.001 },
      "policy": { "type": "gaussian_head" }
    },
    "edges": [ ["own", "lifted"], ["lifted", "branch"], ["lifted", "joined.in1"], ["branch", "joined.in2"],
               ["joined", "normalized"], ["normalized", "policy"] ]
  },
  "critic": {
    "nodes": { "own": { "type": "input", "from": "observation.own" },
               "normalized": { "type": "layer_norm" },
               "value": { "type": "value" } },
    "edges": [ ["own", "normalized"], ["normalized", "value"] ]
  }
})";

void LayerNormAndAddInSchema(schema::TaskSchema const& blue)
{
    BlockGraphSchema const graphs = schema::ParseBlockGraph(ResidualNetwork, "graph.json", blue);
    schema::BlockSpec const* const joined = FindBlock(graphs.actor, "joined");
    schema::BlockSpec const* const normalized = FindBlock(graphs.actor, "normalized");
    schema::BlockSpec const* const plain = FindBlock(graphs.critic, "normalized");
    Check(joined != nullptr && joined->type == BlockType::Add && joined->output == Shape::Vector(16)
            && (joined->sources == std::vector<std::string>{"lifted", "branch"}),
        "add: read, its output has the width of its inputs");
    Check(normalized != nullptr && normalized->type == BlockType::LayerNorm && normalized->epsilon == 0.001F
            && normalized->output == Shape::Vector(16) && plain != nullptr && plain->epsilon == 1e-5F
            && plain->output == Shape::Vector(7),
        "layer_norm: epsilon read, 1e-5 by default, the output keeps the width");
    Check(schema::BlockTypeFromName("layer_norm") == BlockType::LayerNorm
            && std::string(schema::BlockTypeName(BlockType::Add)) == "add" && schema::HasNumberedPorts(BlockType::Add)
            && (schema::BlockInputPorts(BlockType::Add, 2) == std::vector<std::string>{"in1", "in2"})
            && (schema::BlockInputPorts(BlockType::LayerNorm, 0) == std::vector<std::string>{"in"}),
        "layer_norm and add: block types, one port and numbered ports");
    Check(RunsFinite(graphs.actor, 5) && RunsFinite(graphs.critic, 6), "layer_norm and add: the built networks run");
    Graph actor = schema::BuildGraph(graphs.actor);
    Check(actor.Parameters().size() == 2 + 4 + 2 + 3, "layer_norm: gain and bias are parameters of the network");

    std::uint64_t const identity = schema::ArtifactIdentityOf(blue, graphs).graphHash;
    auto const identityOf = [&](std::string const& text) {
        return schema::ArtifactIdentityOf(blue, schema::ParseBlockGraph(text, "graph.json", blue)).graphHash;
    };
    Check(identityOf(Replace(ResidualNetwork, R"("epsilon": 0.001)", R"("epsilon": 0.002)")) != identity,
        "layer_norm: epsilon is part of the network identity");
    Check(identityOf(Replace(ResidualNetwork, R"({ "type": "layer_norm" })", R"({ "type": "layer_norm", "epsilon": 1e-5 })"))
            == identity,
        "layer_norm: the default epsilon written out is the same network");
    Check(identityOf(Replace(ResidualNetwork, R"(["lifted", "joined.in1"], ["branch", "joined.in2"])",
              R"(["lifted", "joined.in2"], ["branch", "joined.in1"])"))
            != identity,
        "add: the order of the ports is part of the network identity");

    ExpectError(Replace(ResidualNetwork, R"("epsilon": 0.001)", R"("epsilon": 0)"), blue, "epsilon of zero",
        "actor.nodes.normalized.epsilon: expected a positive number, e.g. 1e-5");
    ExpectError(Replace(ResidualNetwork, R"("epsilon": 0.001)", R"("epsilon": "small")"), blue, "epsilon as text",
        "actor.nodes.normalized.epsilon: expected a positive number");
    ExpectError(Replace(ResidualNetwork, R"("epsilon": 0.001)", R"("width": 16)"), blue, "width on a layer_norm",
        "actor.nodes.normalized");
    ExpectError(Replace(ResidualNetwork, R"({ "type": "layer_norm" })", R"({ "type": "layer_norm", "share": "normalized" })"),
        blue, "share on a layer_norm", "critic.nodes.normalized");
    ExpectError(Replace(ResidualNetwork, R"("branch": { "type": "mlp", "layers": 2, "width": 16 })",
                    R"("branch": { "type": "mlp", "layers": 2, "width": 12 })"),
        blue, "add of two widths", "actor.nodes.joined.in2: expects vector[16], node 'branch' gives vector[12]");
    ExpectError(Replace(ResidualNetwork, R"(["lifted", "joined.in1"], ["branch", "joined.in2"])",
                    R"(["branch", "joined.in1"])"),
        blue, "add of one input", "actor.nodes.joined: PPOKit add: at least two inputs are summed");
    ExpectError(Replace(ResidualNetwork, R"(["branch", "joined.in2"])", R"(["branch", "joined.in3"])"), blue,
        "add with a gap in its ports", "node 'joined' has no port 'in3' (add ports are in1..inN without gaps)");
    ExpectError(Replace(ResidualNetwork, R"(["branch", "joined.in2"])", R"(["branch", "joined"])"), blue,
        "add without a port name", "node 'joined' has several ports, name one (in1, in2...)");
    ExpectError(Replace(ResidualNetwork, R"("joined": { "type": "add" })", R"("joined": { "type": "add", "width": 16 })"),
        blue, "width on an add", "actor.nodes.joined");
    std::string const onSet = Replace(Replace(ResidualNetwork, R"("own": { "type": "input", "from": "observation.own" },
      "lifted")", R"("own": { "type": "input", "from": "observation.own" },
      "red": { "type": "input", "from": "observation.red_tracks" },
      "lifted")"), R"(["branch", "joined.in2"])", R"(["red", "joined.in2"])");
    ExpectError(onSet, blue, "add of a set", "actor.nodes.joined.in2: expects a vector, node 'red' gives set[10 x 13]");
    std::string const scalar = Replace(Replace(ResidualNetwork, R"("lifted": { "type": "dense", "width": 16 })",
                                           R"("lifted": { "type": "dense", "width": 1 })"),
        R"("branch": { "type": "mlp", "layers": 2, "width": 16 })", R"("branch": { "type": "mlp", "layers": 2, "width": 1 })");
    ExpectError(scalar, blue, "layer_norm of one value",
        "actor.nodes.normalized: PPOKit layer_norm: the input needs at least 2 values (it has 1)");
}

void LayerNormAndAddInEditor(schema::TaskSchema const& blue)
{
    CheckOffered("layer_norm", "Dense");
    CheckOffered("add", "Combine");
    GraphDocument const document = DocumentWith([](GraphDocument& edited, std::string const& own) {
        std::string const branch = edited.AddNode(Network::Actor, BlockType::Dense, {240, 120});
        edited.SetParameter(Network::Actor, branch, "width", 7);
        std::string const joined = edited.AddNode(Network::Actor, BlockType::Add, {480, 0});
        std::string const normalized = edited.AddNode(Network::Actor, BlockType::LayerNorm, {720, 0});
        edited.Connect(Network::Actor, own, branch, "");
        edited.Connect(Network::Actor, own, joined, edited.NextNumberedPort(Network::Actor, joined));
        edited.Connect(Network::Actor, branch, joined, edited.NextNumberedPort(Network::Actor, joined));
        edited.Connect(Network::Actor, joined, normalized, "");
        return normalized;
    });
    CheckDocument("layer_norm and add", document, blue);
    editor::Validation const validation = document.Validate(blue);
    Check(validation.valid && validation.actorShapes.at("add_1") == Shape::Vector(7)
            && validation.actorShapes.at("layer_norm_1") == Shape::Vector(7),
        "layer_norm and add: the editor shows their output shapes");
    GraphDocument wrong = document;
    wrong.SetParameter(Network::Actor, "dense_1", "width", 9);
    editor::Validation const refused = wrong.Validate(blue);
    Check(!refused.valid && refused.node == "add_1" && refused.field == "in2",
        "add: inputs of two widths are reported on the port, got: " + refused.message);
}

// ---------------------------------------------------------------------------------------
// embedding
// ---------------------------------------------------------------------------------------

/** @brief Inputs that are category numbers: whole numbers from 0 to `categories - 1`. */
HarnessOptions CategoryInputs(std::size_t categories)
{
    HarnessOptions options;
    options.inputGradients = false;
    options.fill = [categories](std::vector<float>& values, std::size_t /*port*/, std::mt19937& rng) {
        std::uniform_int_distribution<std::size_t> uniform(0, categories - 1);
        for (float& value : values)
        {
            value = static_cast<float>(uniform(rng));
        }
    };
    return options;
}

/** @brief The message of the std::invalid_argument an action throws, empty when it does not. */
std::string MessageOf(std::function<void()> const& action)
{
    try
    {
        action();
    }
    catch (std::invalid_argument const& error)
    {
        return error.what();
    }
    return {};
}

void EmbeddingBlock()
{
    // Two features of three categories, vectors of two values: table[feature][category] = {10 f + c, -(10 f + c)}.
    Embedding embedding(2, 3, 2, "kind");
    for (std::size_t feature = 0; feature < 2; ++feature)
    {
        for (std::size_t category = 0; category < 3; ++category)
        {
            float const value = static_cast<float>(10 * feature + category);
            embedding.Table().value[(feature * 3 + category) * 2] = value;
            embedding.Table().value[(feature * 3 + category) * 2 + 1] = -value;
        }
    }
    embedding.Reserve(2);
    std::vector<float> const input{2.F, 0.F, 2.F, 1.F};
    std::vector<float> const& output = embedding.Forward(input.data(), 2);
    Check(output[0] == 2.F && output[1] == -2.F && output[2] == 10.F && output[3] == -10.F && output[4] == 2.F
            && output[6] == 11.F && embedding.Outputs() == 4,
        "embedding: the vector of each feature's category, one feature after the other");
    std::vector<float> const gradient{1.F, 2.F, 3.F, 4.F, 5.F, 6.F, 7.F, 8.F};
    embedding.Table().ZeroGradient();
    embedding.Backward(gradient.data());
    std::vector<float> const& table = embedding.Table().gradient;
    // Feature 0 read category 2 in both rows; feature 1 read category 0 then category 1.
    Check(table[(0 * 3 + 2) * 2] == 6.F && table[(0 * 3 + 2) * 2 + 1] == 8.F && table[(1 * 3 + 0) * 2] == 3.F
            && table[(1 * 3 + 1) * 2 + 1] == 8.F && table[0] == 0.F && table[(1 * 3 + 2) * 2] == 0.F,
        "embedding: only the vectors that were read receive a gradient, summed over the rows");

    std::vector<float> wrong{1.F, 3.F};
    std::string const above = MessageOf([&] { embedding.Forward(wrong.data()); });
    Check(above.find("PPOKit embedding 'kind': feature 1 of its input holds 3.0") != std::string::npos
            && above.find("a whole number from 0 to 2 (categories: 3)") != std::string::npos,
        "embedding: a number past the categories is refused, with the feature and the value: " + above);
    wrong = {-1.F, 0.F};
    Check(MessageOf([&] { embedding.Forward(wrong.data()); }).find("feature 0 of its input holds -1.0") != std::string::npos,
        "embedding: a negative number is refused");
    wrong = {1.F, 0.5F};
    Check(MessageOf([&] { embedding.Forward(wrong.data()); }).find("feature 1 of its input holds 0.5") != std::string::npos,
        "embedding: a fraction is refused, not rounded");
    wrong = {std::nanf(""), 0.F};
    Check(!MessageOf([&] { embedding.Forward(wrong.data()); }).empty(), "embedding: a NaN is refused");
    wrong = {2.F, 2.F};
    Check(MessageOf([&] { embedding.Forward(wrong.data()); }).empty(), "embedding: the last category is accepted");

    NodeFactory const factory = [] { return std::make_unique<EmbeddingNode>(3, 4, 2); };
    CheckBlock("embedding", factory, 1, CategoryInputs(4));
    auto const harness = MakeHarness(factory, 2, 3, CategoryInputs(4));
    harness->Run(0, 2);
    bool noInputGradient = true;
    for (float const value : harness->graph.OutputGradient(harness->inputs[0]))
    {
        noInputGradient = noInputGradient && value == 0.F;
    }
    Check(noInputGradient, "embedding: a category number receives no gradient");
    Check(Refuses([] { return std::make_unique<EmbeddingNode>(3, 0, 2); }, "sizes must be positive")
            && Refuses([] { return std::make_unique<EmbeddingNode>(3, 4, 0); }, "sizes must be positive"),
        "embedding: no category or no width is refused");
}

/** @brief A value that depends on a category without any order: what a dense layer of one input cannot fit. */
void EmbeddingLearns()
{
    std::mt19937 rng(3);
    Graph graph;
    NodeId const in = graph.AddInput("in", Shape::Vector(1));
    NodeId const embedded = graph.AddNode("embedded", std::make_unique<EmbeddingNode>(1, 5, 4), {in});
    graph.AddOutput(graph.AddNode("head", std::make_unique<HeadNode>(HeadKind::Value, 4, 1), {embedded}));
    constexpr std::size_t Rows = 5;
    graph.Reserve(Rows);
    graph.Initialize(rng);
    std::vector<float> const inputs{0.F, 1.F, 2.F, 3.F, 4.F};
    std::vector<float> const targets{1.F, -1.F, 0.5F, -0.75F, 2.F};
    AdamSettings settings;
    settings.learningRate = 0.02F;
    Adam adam(graph.Parameters(), settings);
    std::vector<float> gradient(Rows);
    double first = 0.0;
    double last = 0.0;
    for (int step = 0; step < 800; ++step)
    {
        float const* const output = graph.Forward({{inputs.data(), nullptr}}, Rows).values;
        last = 0.0;
        for (std::size_t row = 0; row < Rows; ++row)
        {
            float const error = output[row] - targets[row];
            gradient[row] = 2.F * error / static_cast<float>(Rows);
            last += static_cast<double>(error) * error / Rows;
        }
        first = step == 0 ? last : first;
        graph.ZeroGradients();
        graph.Backward(gradient.data());
        adam.Step();
    }
    Check(last < 1e-3 && last < 0.01 * first,
        "embedding: learns one value per category (error " + std::to_string(last) + ")");
}

std::string const EmbeddingNetwork = R"({
  "schema": "ppokit.graph/2",
  "actor": {
    "nodes": {
      "own": { "type": "input", "from": "observation.own" },
      "role": { "type": "input", "from": "observation.role" },
      "kind": { "type": "embedding", "categories": 3, "width": 4 },
      "joined": { "type": "concat" },
      "trunk": { "type": "mlp", "layers": 1, "width": 16 },
      "policy": { "type": "gaussian_head" }
    },
    "edges": [ ["role", "kind"], ["own", "joined.in1"], ["kind", "joined.in2"], ["joined", "trunk"],
               ["trunk", "policy"] ]
  },
  "critic": {
    "nodes": { "role": { "type": "input", "from": "observation.role" },
               "first": { "type": "select", "indices": [0] },
               "kind": { "type": "embedding", "categories": 2, "width": 3 },
               "value": { "type": "value" } },
    "edges": [ ["role", "first"], ["first", "kind"], ["kind", "value"] ]
  }
})";

void EmbeddingInSchema(schema::TaskSchema const& blue)
{
    BlockGraphSchema const graphs = schema::ParseBlockGraph(EmbeddingNetwork, "graph.json", blue);
    schema::BlockSpec const* const kind = FindBlock(graphs.actor, "kind");
    Check(kind != nullptr && kind->type == BlockType::Embedding && kind->categories == 3 && kind->width == 4
            && kind->output == Shape::Vector(2 * 4) && FindBlock(graphs.critic, "kind")->output == Shape::Vector(3),
        "embedding: categories and width read, the output holds one vector per feature");
    Check(schema::BlockTypeFromName("embedding") == BlockType::Embedding
            && (schema::BlockInputPorts(BlockType::Embedding, 0) == std::vector<std::string>{"in"}),
        "embedding: a block type with one input port");

    // The built actor runs on category numbers and names its node when one is out of range.
    Graph actor = schema::BuildGraph(graphs.actor);
    std::mt19937 rng(8);
    actor.Initialize(rng);
    std::vector<float> const own(7, 0.25F);
    std::vector<float> role{2.F, 0.F};
    float const* const means = actor.Forward({{own.data(), nullptr}, {role.data(), nullptr}}).values;
    Check(std::isfinite(means[0]) && std::isfinite(means[1]) && actor.Parameters().size() == 1 + 2 + 3,
        "embedding: the built network runs, its table is a parameter");
    role[1] = 3.F;
    std::string const message = MessageOf([&] { actor.Forward({{own.data(), nullptr}, {role.data(), nullptr}}); });
    Check(message.find("PPOKit embedding 'kind': feature 1 of its input holds 3.0") != std::string::npos,
        "embedding: in a network, a value out of range names the node: " + message);

    std::uint64_t const identity = schema::ArtifactIdentityOf(blue, graphs).graphHash;
    for (auto const& [from, to] : {std::pair<char const*, char const*>{R"("categories": 3)", R"("categories": 4)"},
             {R"("width": 4 })", R"("width": 5 })"}})
    {
        BlockGraphSchema const changed = schema::ParseBlockGraph(Replace(EmbeddingNetwork, from, to), "graph.json", blue);
        Check(schema::ArtifactIdentityOf(blue, changed).graphHash != identity,
            std::string("embedding: part of the network identity: ") + from);
    }

    ExpectError(Replace(EmbeddingNetwork, R"("categories": 3, )", ""), blue, "no categories",
        "actor.nodes.kind.categories: missing (a positive integer): how many categories");
    ExpectError(Replace(EmbeddingNetwork, R"("categories": 3)", R"("categories": 0)"), blue, "zero categories",
        "actor.nodes.kind.categories");
    ExpectError(Replace(EmbeddingNetwork, R"("categories": 3)", R"("categories": 2.5)"), blue, "categories not whole",
        "actor.nodes.kind.categories");
    ExpectError(Replace(EmbeddingNetwork, R"("categories": 3)", R"("categories": 100000000)"), blue,
        "too many categories", "actor.nodes.kind.categories: at most 16777216 categories");
    ExpectError(Replace(EmbeddingNetwork, R"(, "width": 4 })", " }"), blue, "no width", "actor.nodes.kind.width: missing");
    ExpectError(Replace(EmbeddingNetwork, R"("width": 4 })", R"("width": 4, "activation": "tanh" })"), blue,
        "activation on an embedding", "actor.nodes.kind");
    std::string const afterLayer = Replace(EmbeddingNetwork, R"("first": { "type": "select", "indices": [0] })",
        R"("first": { "type": "dense", "width": 2 })");
    ExpectError(afterLayer, blue, "embedding of the output of a layer",
        "critic.nodes.kind.in: an embedding reads category numbers (whole numbers from 0) from an input of task.json, "
        "directly or through select and concat blocks; node 'first' is a dense block");
    std::string const ofSet = Replace(EmbeddingNetwork, R"("role": { "type": "input", "from": "observation.role" },
      "kind")", R"("role": { "type": "input", "from": "observation.red_tracks" },
      "kind")");
    ExpectError(ofSet, blue, "embedding of a set", "actor.nodes.kind.in: expects a vector, node 'role' gives set[10 x 13]");

    // A normalized group no longer holds category numbers.
    schema::TaskSchema const normalized = schema::ParseTaskSchema(R"({
      "schema": "ppokit.task/1", "name": "modes", "namespace": "ppokit::tests::modes",
      "observation": { "state": { "fields": ["position", "speed"] },
                       "mode": { "fields": ["phase"], "normalize": "running" },
                       "kind": { "fields": ["kind"] } },
      "actions": { "move": { "head": "gaussian", "names": ["step"], "bounds": [-1, 1], "map": "clip" } },
      "rewards": { "Goal": { "label": "Goal reached" } }
    })", "task.json");
    std::string const modes = R"({
      "schema": "ppokit.graph/2",
      "actor": {
        "nodes": { "state": { "type": "input", "from": "observation.state" },
                   "mode": { "type": "input", "from": "observation.kind" },
                   "embedded": { "type": "embedding", "categories": 3, "width": 2 },
                   "joined": { "type": "concat" },
                   "policy": { "type": "gaussian_head" } },
        "edges": [ ["mode", "embedded"], ["state", "joined.in1"], ["embedded", "joined.in2"], ["joined", "policy"] ]
      },
      "critic": { "nodes": { "state": { "type": "input", "from": "observation.state" }, "value": { "type": "value" } },
                  "edges": [ ["state", "value"] ] }
    })";
    Check(RefusalOf(modes, normalized).empty(), "embedding: a group without normalization is accepted: "
            + RefusalOf(modes, normalized));
    ExpectError(Replace(modes, "observation.kind", "observation.mode"), normalized, "embedding of a normalized group",
        "actor.nodes.embedded.in: an embedding reads category numbers as the environment writes them; the group "
        "'mode' read by node 'mode' is normalized");
}

void EmbeddingInEditor(schema::TaskSchema const& blue)
{
    CheckOffered("embedding", "Dense");
    GraphDocument const document = DocumentWith([](GraphDocument& edited, std::string const& own) {
        std::string const role = edited.AddNode(Network::Actor, BlockType::Input, {0, 120});
        edited.SetParameter(Network::Actor, role, "from", "observation.role");
        std::string const kind = edited.AddNode(Network::Actor, BlockType::Embedding, {240, 120});
        std::string const joined = edited.AddNode(Network::Actor, BlockType::Concat, {480, 0});
        edited.Connect(Network::Actor, role, kind, "");
        edited.Connect(Network::Actor, own, joined, "in1");
        edited.Connect(Network::Actor, kind, joined, "in2");
        return joined;
    });
    CheckDocument("embedding", document, blue);
    editor::Validation const validation = document.Validate(blue);
    Check(validation.valid && validation.actorShapes.at("embedding_1") == Shape::Vector(2 * 8)
            && document.At(Network::Actor).nodes[2].parameters.size() == 2,
        "embedding: a new block comes with its categories and its width, and shows its output shape");
    GraphDocument wrong = document;
    wrong.SetParameter(Network::Actor, "embedding_1", "categories", 0);
    editor::Validation const refused = wrong.Validate(blue);
    Check(!refused.valid && refused.node == "embedding_1" && refused.field == "categories",
        "embedding: a wrong setting is reported on the node, got: " + refused.message);
}

// ---------------------------------------------------------------------------------------
// pool2d
// ---------------------------------------------------------------------------------------

void Pool2dByHand()
{
    // One channel of 4 x 4, windows of 2 x 2 side by side.
    std::vector<float> const grid{
        1.F, 2.F, 0.F, -1.F,
        3.F, 4.F, -2.F, -3.F,
        5.F, 5.F, 9.F, 8.F,
        5.F, 0.F, 7.F, 6.F};
    Pool2d maximum(1, 4, 4, 2, 2, PoolMode::Max);
    std::vector<float> const& highest = maximum.Forward(grid.data());
    Check(maximum.Outputs() == 4 && highest[0] == 4.F && highest[1] == 0.F && highest[2] == 5.F && highest[3] == 9.F,
        "pool2d max: the maximum of each window of 2 x 2");
    std::vector<float> const seed{1.F, 2.F, 3.F, 4.F};
    std::vector<float> const& toHighest = maximum.Backward(seed.data());
    // The window of 5, 5, 5, 0 has three maxima: the first one, row after row, takes the gradient.
    Check(toHighest[5] == 1.F && toHighest[2] == 2.F && toHighest[8] == 3.F && toHighest[9] == 0.F
            && toHighest[12] == 0.F && toHighest[10] == 4.F && toHighest[0] == 0.F,
        "pool2d max: the gradient goes to the maximum, the first one in case of a tie");
    Pool2d mean(1, 4, 4, 2, 2, PoolMode::Mean);
    std::vector<float> const& average = mean.Forward(grid.data());
    Check(average[0] == 2.5F && average[1] == -1.5F && average[2] == 3.75F && average[3] == 7.5F,
        "pool2d mean: the mean of each window of 2 x 2");
    std::vector<float> const& toAverage = mean.Backward(seed.data());
    Check(toAverage[0] == 0.25F && toAverage[5] == 0.25F && toAverage[3] == 0.5F && toAverage[15] == 1.F,
        "pool2d mean: the gradient is shared by the values of the window");

    // Two channels of 3 x 3, windows of 2 x 2 that overlap (stride 1): each channel alone.
    std::vector<float> const two{
        1.F, 2.F, 3.F, 4.F, 5.F, 6.F, 7.F, 8.F, 9.F,
        -1.F, -2.F, -3.F, -4.F, -5.F, -6.F, -7.F, -8.F, -9.F};
    Pool2d overlapping(2, 3, 3, 2, 1, PoolMode::Max);
    std::vector<float> const& pooled = overlapping.Forward(two.data());
    Check(overlapping.Outputs() == 8 && pooled[0] == 5.F && pooled[1] == 6.F && pooled[2] == 8.F && pooled[3] == 9.F
            && pooled[4] == -1.F && pooled[5] == -2.F && pooled[6] == -4.F && pooled[7] == -5.F,
        "pool2d: channels are pooled one by one, the output holds them one after the other");
    std::vector<float> const ones(8, 1.F);
    Pool2d sharing(2, 3, 3, 2, 1, PoolMode::Mean);
    sharing.Forward(two.data());
    std::vector<float> const& shared = sharing.Backward(ones.data());
    Check(shared[0] == 0.25F && shared[1] == 0.5F && shared[4] == 1.F && shared[13] == 1.F,
        "pool2d: a value in several windows receives the gradient of each");

    // 5 x 5 with windows of 2 side by side: the last row and column are not read.
    Pool2d partial(1, 5, 5, 2, 2, PoolMode::Max);
    Check(partial.OutputHeight() == 2 && partial.OutputWidth() == 2 && partial.Outputs() == 4,
        "pool2d: output size (size - kernel) / stride + 1, what is left after the last window is not read");
    Pool2d wide(3, 2, 7, 2, 3, PoolMode::Mean);
    Check(wide.OutputHeight() == 1 && wide.OutputWidth() == 2 && wide.Outputs() == 6 && wide.Inputs() == 42,
        "pool2d: a grid that is not square");
}

void Pool2dBlock()
{
    CheckBlock("pool2d max", [] { return std::make_unique<Pool2dNode>(2 * 4 * 5, 2, 4, 5, 2, 2, PoolMode::Max); }, 0);
    CheckBlock("pool2d mean", [] { return std::make_unique<Pool2dNode>(2 * 4 * 5, 2, 4, 5, 2, 2, PoolMode::Mean); }, 0);
    CheckBlock("pool2d max, windows that overlap",
        [] { return std::make_unique<Pool2dNode>(1 * 5 * 4, 1, 5, 4, 3, 1, PoolMode::Max); }, 0);
    CheckBlock("pool2d mean, windows that overlap",
        [] { return std::make_unique<Pool2dNode>(3 * 3 * 4, 3, 3, 4, 2, 1, PoolMode::Mean); }, 0);
    Check(Refuses([] { return std::make_unique<Pool2dNode>(18, 2, 3, 3, 4, 1, PoolMode::Max); },
              "PPOKit pool2d: a kernel of 4 x 4 is larger than the grid of 3 row(s) x 3 column(s) of each channel"),
        "pool2d: a kernel larger than the grid is refused");
    Check(Refuses([] { return std::make_unique<Pool2dNode>(20, 2, 3, 3, 2, 2, PoolMode::Max); },
              "PPOKit pool2d: input vector[20] is not channels 2 x height 3 x width 3"),
        "pool2d: an input that is not channels x height x width is refused");
    Check(Refuses([] { return std::make_unique<Pool2dNode>(18, 2, 3, 3, 2, 0, PoolMode::Max); }, "sizes must be positive"),
        "pool2d: a stride of zero is refused");
}

/** @brief A conv2d and a max pool detect a pattern wherever it is on the grid. */
void Pool2dLearns()
{
    std::mt19937 rng(21);
    constexpr std::size_t Side = 4;
    // Several filters: one whose weights start negative sees the empty windows first and stays blind.
    constexpr std::size_t Filters = 4;
    Graph graph;
    NodeId const in = graph.AddInput("in", Shape::Vector(Side * Side));
    NodeId const scan = graph.AddNode("scan",
        std::make_unique<Conv2dNode>(Side * Side, 1, Side, Side, Filters, 2, 1, GridPadding::None, Activation::Tanh),
        {in});
    NodeId const pooled = graph.AddNode("pooled",
        std::make_unique<Pool2dNode>(Filters * 3 * 3, Filters, 3, 3, 3, 3, PoolMode::Max), {scan});
    graph.AddOutput(graph.AddNode("head", std::make_unique<HeadNode>(HeadKind::Value, Filters, 1), {pooled}));
    // A 2 x 2 square of ones at each of the 9 places (target 1), and grids without a square (target 0).
    std::vector<float> inputs;
    std::vector<float> targets;
    for (std::size_t line = 0; line + 1 < Side; ++line)
    {
        for (std::size_t column = 0; column + 1 < Side; ++column)
        {
            std::vector<float> grid(Side * Side, 0.F);
            grid[line * Side + column] = grid[line * Side + column + 1] = 1.F;
            grid[(line + 1) * Side + column] = grid[(line + 1) * Side + column + 1] = 1.F;
            inputs.insert(inputs.end(), grid.begin(), grid.end());
            targets.push_back(1.F);
        }
    }
    for (std::size_t lone = 0; lone < Side * Side; lone += 3)
    {
        std::vector<float> grid(Side * Side, 0.F);
        grid[lone] = lone % 2 == 0 ? 1.F : 0.F;
        inputs.insert(inputs.end(), grid.begin(), grid.end());
        targets.push_back(0.F);
    }
    std::size_t const rows = targets.size();
    graph.Reserve(rows);
    graph.Initialize(rng);
    AdamSettings settings;
    settings.learningRate = 0.02F;
    Adam adam(graph.Parameters(), settings);
    std::vector<float> gradient(rows);
    double first = 0.0;
    double last = 0.0;
    for (int step = 0; step < 1500; ++step)
    {
        float const* const output = graph.Forward({{inputs.data(), nullptr}}, rows).values;
        last = 0.0;
        for (std::size_t row = 0; row < rows; ++row)
        {
            float const error = output[row] - targets[row];
            gradient[row] = 2.F * error / static_cast<float>(rows);
            last += static_cast<double>(error) * error / static_cast<double>(rows);
        }
        first = step == 0 ? last : first;
        graph.ZeroGradients();
        graph.Backward(gradient.data());
        adam.Step();
    }
    Check(last < 0.01 && last < 0.05 * first,
        "pool2d: a convolution and a max pool learn a pattern wherever it is (error " + std::to_string(last) + ")");
}

std::string const PoolNetwork = R"({
  "schema": "ppokit.graph/2",
  "actor": {
    "nodes": {
      "patrol": { "type": "input", "from": "observation.patrol" },
      "scan": { "type": "conv2d", "height": 2, "width": 5, "filters": 4, "kernel": 2, "padding": "zero" },
      "pooled": { "type": "pool2d", "mode": "max", "channels": 4, "height": 2, "width": 5, "kernel": 2 },
      "trunk": { "type": "mlp", "layers": 1, "width": 16 },
      "policy": { "type": "gaussian_head" }
    },
    "edges": [ ["patrol", "scan"], ["scan", "pooled"], ["pooled", "trunk"], ["trunk", "policy"] ]
  },
  "critic": {
    "nodes": { "patrol": { "type": "input", "from": "observation.patrol" },
               "pooled": { "type": "pool2d", "mode": "mean", "height": 2, "width": 5, "kernel": 2, "stride": 1 },
               "value": { "type": "value" } },
    "edges": [ ["patrol", "pooled"], ["pooled", "value"] ]
  }
})";

void Pool2dInSchema(schema::TaskSchema const& blue)
{
    BlockGraphSchema const graphs = schema::ParseBlockGraph(PoolNetwork, "graph.json", blue);
    schema::BlockSpec const* const pooled = FindBlock(graphs.actor, "pooled");
    schema::BlockSpec const* const smoothed = FindBlock(graphs.critic, "pooled");
    Check(pooled != nullptr && pooled->type == BlockType::Pool2d && pooled->pool == PoolMode::Max
            && pooled->convolution.channels == 4 && pooled->convolution.height == 2 && pooled->convolution.width == 5
            && pooled->convolution.kernel == 2 && pooled->convolution.stride == 2
            && pooled->output == Shape::Vector(4 * 1 * 2),
        "pool2d: parameters read, the stride is the kernel by default, 4 channels of 2 x 5 give 4 x 1 x 2");
    Check(smoothed != nullptr && smoothed->pool == PoolMode::Mean && smoothed->convolution.channels == 1
            && smoothed->convolution.stride == 1 && smoothed->output == Shape::Vector(1 * 1 * 4),
        "pool2d: one channel by default, a stride of 1 gives windows that overlap");
    Check(schema::BlockTypeFromName("pool2d") == BlockType::Pool2d
            && (schema::BlockInputPorts(BlockType::Pool2d, 0) == std::vector<std::string>{"in"}),
        "pool2d: a block type with one input port");
    Check(RunsFinite(graphs.actor, 9) && RunsFinite(graphs.critic, 10), "pool2d: the built networks run");
    Graph actor = schema::BuildGraph(graphs.actor);
    Check(actor.Parameters().size() == 2 + 2 + 3, "pool2d: no parameter");

    std::uint64_t const identity = schema::ArtifactIdentityOf(blue, graphs).graphHash;
    auto const identityOf = [&](std::string const& text) {
        return schema::ArtifactIdentityOf(blue, schema::ParseBlockGraph(text, "graph.json", blue)).graphHash;
    };
    Check(identityOf(Replace(PoolNetwork, R"("mode": "max")", R"("mode": "mean")")) != identity
            && identityOf(Replace(PoolNetwork, R"("kernel": 2 },
      "trunk")", R"("kernel": 2, "stride": 1 },
      "trunk")")) != identity
            && identityOf(Replace(PoolNetwork, R"("kernel": 2, "stride": 1 })", R"("kernel": 1, "stride": 1 })")) != identity,
        "pool2d: mode, stride and kernel are part of the network identity");
    Check(identityOf(Replace(PoolNetwork, R"("kernel": 2 },
      "trunk")", R"("kernel": 2, "stride": 2 },
      "trunk")")) == identity,
        "pool2d: the default stride written out is the same network");

    ExpectError(Replace(PoolNetwork, R"("mode": "max", )", ""), blue, "no mode",
        "actor.nodes.pooled.mode: expected \"max\" or \"mean\"");
    ExpectError(Replace(PoolNetwork, R"("mode": "max")", R"("mode": "sum")"), blue, "unknown mode",
        "actor.nodes.pooled.mode: expected \"max\" or \"mean\"");
    ExpectError(Replace(PoolNetwork, R"("channels": 4, "height": 2, )", R"("channels": 4, )"), blue, "no height",
        "actor.nodes.pooled.height: missing");
    ExpectError(Replace(PoolNetwork, R"("width": 5, "kernel": 2 },
      "trunk")", R"("width": 5 },
      "trunk")"), blue, "no kernel", "actor.nodes.pooled.kernel: missing");
    ExpectError(Replace(PoolNetwork, R"("channels": 4, "height": 2, "width": 5)", R"("channels": 2, "height": 2, "width": 5)"),
        blue, "channels that are not the filters before",
        "actor.nodes.pooled: PPOKit pool2d: input vector[40] is not channels 2 x height 2 x width 5 (after a conv2d");
    ExpectError(Replace(PoolNetwork, R"("width": 5, "kernel": 2 },
      "trunk")", R"("width": 5, "kernel": 3 },
      "trunk")"), blue, "kernel larger than the grid",
        "actor.nodes.pooled: PPOKit pool2d: a kernel of 3 x 3 is larger than the grid of 2 row(s) x 5 column(s)");
    ExpectError(Replace(PoolNetwork, R"("mode": "max", "channels": 4)", R"("mode": "max", "padding": "zero", "channels": 4)"),
        blue, "padding on a pool2d", "actor.nodes.pooled");
    ExpectError(Replace(PoolNetwork, R"("kernel": 2, "stride": 1 })", R"("kernel": 2, "stride": 0 })"), blue,
        "stride of zero", "critic.nodes.pooled.stride");
    ExpectError(Replace(PoolNetwork, R"("patrol": { "type": "input", "from": "observation.patrol" },
               "pooled")", R"("patrol": { "type": "input", "from": "observation.red_tracks" },
               "pooled")"), blue, "pool2d of a set",
        "critic.nodes.pooled.in: expects a vector, node 'patrol' gives set[10 x 13]");
}

void Pool2dInEditor(schema::TaskSchema const& blue)
{
    CheckOffered("pool2d", "Convolution");
    GraphDocument document;
    std::string const patrol = document.AddNode(Network::Actor, BlockType::Input, {0, 0});
    document.SetParameter(Network::Actor, patrol, "from", "observation.patrol");
    std::string const scan = document.AddNode(Network::Actor, BlockType::Conv2d, {240, 0});
    document.SetParameters(Network::Actor, scan, nlohmann::ordered_json{{"height", 2}, {"width", 5}, {"kernel", 2}});
    std::string const pooled = document.AddNode(Network::Actor, BlockType::Pool2d, {480, 0});
    std::string const policy = document.AddNode(Network::Actor, BlockType::GaussianHead, {720, 0});
    document.Connect(Network::Actor, patrol, scan, "");
    document.Connect(Network::Actor, scan, pooled, "");
    document.Connect(Network::Actor, pooled, policy, "");
    std::string const state = document.AddNode(Network::Critic, BlockType::Input, {0, 0});
    document.SetParameter(Network::Critic, state, "from", "observation.own");
    std::string const value = document.AddNode(Network::Critic, BlockType::Value, {240, 0});
    document.Connect(Network::Critic, state, value, "");

    // The palette's grid of 3 x 3 is not the output of the convolution: the message says what to set.
    editor::Validation validation = document.Validate(blue);
    Check(!validation.valid && validation.node == pooled
            && validation.message.find("is not channels 1 x height 3 x width 3") != std::string::npos,
        "pool2d: a new block says which settings to change for its input, got: " + validation.message);
    document.SetParameters(Network::Actor, pooled, nlohmann::ordered_json{{"channels", 8}, {"height", 2}, {"width", 5}});
    CheckDocument("pool2d", document, blue);
    validation = document.Validate(blue);
    Check(validation.valid && validation.actorShapes.at(pooled) == Shape::Vector(8 * 1 * 2)
            && validation.actorLayouts.at(pooled) == "8 channels x 1 rows x 2 columns",
        "pool2d: the editor shows how to read its output, got: " + validation.message);
    Check(document.At(Network::Actor).nodes[2].parameters.size() == 6,
        "pool2d: a new block writes all its settings (mode, channels, height, width, kernel, stride)");
}

// ---------------------------------------------------------------------------------------
// lstm
// ---------------------------------------------------------------------------------------

double SigmoidOf(double x)
{
    return 1.0 / (1.0 + std::exp(-x));
}

void LstmByHand()
{
    // One input, one unit; gates in the order i, f, g, o.
    Lstm lstm(1, 1);
    lstm.InputWeights().value = {0.5F, -1.F, 2.F, 0.25F};
    lstm.StateWeights().value = {1.F, 0.5F, -0.5F, 2.F};
    lstm.InputBiases().value = {0.1F, 0.2F, -0.1F, 0.F};
    lstm.StateBiases().value = {0.F, -0.2F, 0.3F, 0.1F};
    constexpr double X = 0.8;
    constexpr double H = -0.4;
    constexpr double C = 0.6;
    double const in = SigmoidOf(0.5 * X + 0.1 + 1.0 * H + 0.0);
    double const forget = SigmoidOf(-1.0 * X + 0.2 + 0.5 * H - 0.2);
    double const candidate = std::tanh(2.0 * X - 0.1 - 0.5 * H + 0.3);
    double const out = SigmoidOf(0.25 * X + 0.0 + 2.0 * H + 0.1);
    double const cell = forget * C + in * candidate;
    double const output = out * std::tanh(cell);
    std::vector<float> const input{static_cast<float>(X)};
    std::vector<float> const state{7.F, static_cast<float>(H), static_cast<float>(C)};
    float const* const from[] = {state.data()};
    // The state of the block is one value after the start of the states: the output, then the cell.
    std::vector<float> const& given = lstm.Forward(input.data(), from, 1);
    Check(Near(given[0], output) && Near(lstm.NextState(0)[0], output) && Near(lstm.NextState(0)[1], cell)
            && lstm.StateSize() == 2,
        "lstm: c' = f c + i g and h' = o tanh(c'), the state is the output then the cell");
    std::vector<float> const& zero = lstm.Forward(input.data(), nullptr, 0);
    double const fromZero = SigmoidOf(0.25 * X + 0.1) * std::tanh(SigmoidOf(0.5 * X + 0.1) * std::tanh(2.0 * X - 0.1 + 0.3));
    Check(Near(zero[0], fromZero), "lstm: without states a row starts from the zero state");
    float const* const continued[] = {nullptr};
    Check(Throws([&] { lstm.Forward(input.data(), continued, 0); }, "the first row of a pass must start from a state"),
        "lstm: a first row that continues nothing is refused");
    Check(Refuses([] { return std::make_unique<LstmNode>(3, 0); }, "PPOKit lstm: sizes must be positive"),
        "lstm: a width of zero is refused");
}

/** @brief A graph input -> lstm -> output, with the rows and the states of a pass of sequences. */
struct LstmSequences final
{
    static constexpr std::size_t Inputs = 3;
    static constexpr std::size_t Width = 4;
    static constexpr std::size_t Rows = 7;

    LstmSequences()
    {
        in = graph.AddInput("in", Shape::Vector(Inputs));
        memory = graph.AddNode("memory", std::make_unique<LstmNode>(Inputs, Width), {in});
        graph.AddOutput(memory);
        graph.Reserve(Rows);
        std::mt19937 rng(77);
        graph.Initialize(rng);
        std::uniform_real_distribution<float> uniform(-1.F, 1.F);
        for (std::vector<float>* const values : {&inputs, &seed, &firstState, &secondState})
        {
            for (float& value : *values)
            {
                value = uniform(rng);
            }
        }
        // Rows 0..2: a sequence from a given state. Rows 3..4: another, from another state (an
        // episode that starts in the middle of the pass). Rows 5..6: a third, from the first state.
        states = {firstState.data(), nullptr, nullptr, secondState.data(), nullptr, firstState.data(), nullptr};
    }

    /** @brief Forward and backward of rows `first .. first + rows`, which must begin a sequence. */
    void Run(std::size_t first, std::size_t rows)
    {
        graph.BindStates(states.data() + first);
        graph.Forward({{inputs.data() + first * Inputs, nullptr}}, rows);
        graph.Backward(seed.data() + first * Width);
    }

    double Loss()
    {
        graph.BindStates(states.data());
        float const* const output = graph.Forward({{inputs.data(), nullptr}}, Rows).values;
        double loss = 0.0;
        for (std::size_t index = 0; index < Rows * Width; ++index)
        {
            loss += static_cast<double>(seed[index]) * output[index];
        }
        return loss;
    }

    bool Matches(float& value, float analytic)
    {
        constexpr float Step = 1e-3F;
        float const original = value;
        value = original + Step;
        double const plus = Loss();
        value = original - Step;
        double const minus = Loss();
        value = original;
        double const numerical = (plus - minus) / (2.0 * Step);
        return std::abs(numerical - analytic) <= 2e-3 + 2e-2 * std::abs(numerical);
    }

    Graph graph;
    NodeId in = 0;
    NodeId memory = 0;
    std::vector<float> inputs = std::vector<float>(Rows * Inputs);
    std::vector<float> seed = std::vector<float>(Rows * Width);
    std::vector<float> firstState = std::vector<float>(2 * Width);
    std::vector<float> secondState = std::vector<float>(2 * Width);
    std::vector<float const*> states;
};

void LstmThroughTime()
{
    LstmSequences sequences;
    Graph& graph = sequences.graph;
    Check(graph.StateSize() == 2 * LstmSequences::Width, "lstm: a graph carries its output and its cell");
    graph.ZeroGradients();
    sequences.Run(0, LstmSequences::Rows);
    std::vector<float> const outputs(graph.OutputOf(sequences.memory).values,
        graph.OutputOf(sequences.memory).values + LstmSequences::Rows * LstmSequences::Width);
    std::vector<float> const inputGradient = graph.OutputGradient(sequences.in);
    std::vector<std::vector<float>> parameterGradients;
    for (Parameter* const parameter : graph.Parameters())
    {
        parameterGradients.push_back(parameter->gradient);
    }
    bool inputsMatch = true;
    for (std::size_t index = 0; index < sequences.inputs.size(); ++index)
    {
        inputsMatch = sequences.Matches(sequences.inputs[index], inputGradient[index]) && inputsMatch;
    }
    Check(inputsMatch, "lstm: input gradients through time match finite differences (three sequences in a pass)");
    bool parametersMatch = true;
    std::size_t tensor = 0;
    for (Parameter* const parameter : graph.Parameters())
    {
        for (std::size_t index = 0; index < parameter->value.size(); ++index)
        {
            parametersMatch =
                sequences.Matches(parameter->value[index], parameterGradients[tensor][index]) && parametersMatch;
        }
        ++tensor;
    }
    Check(parametersMatch && tensor == 4,
        "lstm: parameter gradients through time match finite differences (output and cell paths)");
    // An early input acts on a later output of its sequence, through the output and through the cell.
    std::vector<float> lateOnly(sequences.seed.size(), 0.F);
    std::copy_n(sequences.seed.data() + 2 * LstmSequences::Width, LstmSequences::Width,
        lateOnly.data() + 2 * LstmSequences::Width);
    graph.BindStates(sequences.states.data());
    graph.Forward({{sequences.inputs.data(), nullptr}}, LstmSequences::Rows);
    graph.Backward(lateOnly.data());
    std::vector<float> const fromLate = graph.OutputGradient(sequences.in);
    bool reaches = false;
    bool stops = true;
    for (std::size_t index = 0; index < LstmSequences::Inputs; ++index)
    {
        reaches = reaches || fromLate[index] != 0.F;
        stops = stops && fromLate[3 * LstmSequences::Inputs + index] == 0.F;
    }
    Check(reaches && stops, "lstm: the gradient goes back to the start of its sequence and not into another");

    // The three sequences one at a time: same outputs, same input gradients, same accumulated gradients.
    graph.ZeroGradients();
    bool same = true;
    for (auto const& [first, rows] : {std::pair<std::size_t, std::size_t>{0, 3}, {3, 2}, {5, 2}})
    {
        sequences.Run(first, rows);
        same = same && SameBits(graph.OutputOf(sequences.memory).values, &outputs[first * LstmSequences::Width],
                           rows * LstmSequences::Width)
            && SameBits(graph.OutputGradient(sequences.in).data(), &inputGradient[first * LstmSequences::Inputs],
                rows * LstmSequences::Inputs);
    }
    tensor = 0;
    for (Parameter* const parameter : graph.Parameters())
    {
        same = same && SameBits(parameter->gradient.data(), parameterGradients[tensor].data(), parameter->gradient.size());
        ++tensor;
    }
    Check(same, "lstm: several sequences in a pass compute what they compute one sequence at a time, bit for bit");

    // One step at a time from the states read after the step before: what a collection does.
    std::vector<float> carried = sequences.firstState;
    float const* const from[] = {carried.data()};
    bool stepwise = true;
    for (std::size_t step = 0; step < 3; ++step)
    {
        graph.BindStates(from);
        float const* const output = graph.Forward({{sequences.inputs.data() + step * LstmSequences::Inputs, nullptr}}).values;
        stepwise = stepwise && SameBits(output, &outputs[step * LstmSequences::Width], LstmSequences::Width);
        graph.ReadStates(0, carried.data());
        stepwise = stepwise && SameBits(carried.data(), output, LstmSequences::Width);
    }
    graph.BindStates(sequences.states.data());
    graph.Forward({{sequences.inputs.data(), nullptr}}, LstmSequences::Rows);
    std::vector<float> after(2 * LstmSequences::Width);
    graph.ReadStates(2, after.data());
    Check(stepwise && after == carried,
        "lstm: steps taken one at a time from the states read (output, cell) give the sequence, bit for bit");
    graph.BindStates(nullptr);

    // A gru then an lstm: the states of a graph are those of its memories, one after the other.
    Graph both;
    NodeId const input = both.AddInput("in", Shape::Vector(2));
    NodeId const first = both.AddNode("first", std::make_unique<GruNode>(2, 3), {input});
    NodeId const second = both.AddNode("second", std::make_unique<LstmNode>(3, 2), {first});
    both.AddOutput(second);
    std::mt19937 rng(4);
    both.Initialize(rng);
    std::vector<float> const x{0.2F, -0.9F};
    std::vector<float> start{0.1F, 0.2F, 0.3F, 0.4F, 0.5F, 0.6F, 0.7F};
    float const* const startRows[] = {start.data()};
    both.BindStates(startRows);
    float const* const output = both.Forward({{x.data(), nullptr}}).values;
    std::vector<float> next(7);
    both.ReadStates(0, next.data());
    Check(both.StateSize() == 3 + 4 && SameBits(next.data(), both.OutputOf(first).values, 3)
            && SameBits(next.data() + 3, output, 2) && next[5] != 0.F && next[5] != start[5],
        "lstm after a gru: the states are the gru's output, then the lstm's output and cell");
}

/**
 * @brief An LSTM of 1 to 9 inputs, units and rows (one sequence, then a second one started in the pass)
 *        gives the bytes of its formulas written one addition after the other, extreme values included.
 */
void LstmIsPlainArithmetic()
{
    using ppokit::tests::ExactValues;
    using ppokit::tests::Extremes;
    using ppokit::tests::SameValues;
    auto const sigmoid = [](float x) { return 1.F / (1.F + std::exp(-x)); };
    std::mt19937 rng(59);
    bool same = true;
    for (std::size_t size = 0; size < 2 * 9 * 9 * 9; ++size)
    {
        Extremes const extremes = size % 2 == 0 ? Extremes::Finite : Extremes::NonFinite;
        std::size_t const inputs = 1 + size / 2 % 9;
        std::size_t const width = 1 + size / 18 % 9;
        std::size_t const rows = 1 + size / 162;
        std::size_t const gates = 4 * width;
        Lstm lstm(inputs, width);
        lstm.Reserve(rows);
        Parameter* const parameters[] = {&lstm.InputWeights(), &lstm.StateWeights(), &lstm.InputBiases(),
            &lstm.StateBiases()};
        std::vector<float> gradients[4];
        for (std::size_t tensor = 0; tensor < 4; ++tensor)
        {
            parameters[tensor]->value = ExactValues(parameters[tensor]->value.size(), rng, extremes);
            parameters[tensor]->gradient = ExactValues(parameters[tensor]->value.size(), rng, extremes);
            gradients[tensor] = parameters[tensor]->gradient;
        }
        std::vector<float> const& inputWeights = lstm.InputWeights().value;
        std::vector<float> const& stateWeights = lstm.StateWeights().value;
        std::vector<float> const input = ExactValues(rows * inputs, rng, extremes);
        std::vector<float> const outputGradient = ExactValues(rows * width, rng, extremes);
        std::vector<float> const start = ExactValues(2 * width, rng, extremes);
        std::vector<float const*> states(rows, nullptr);
        states[0] = states[rows / 2] = start.data();

        // Per row: the state it starts from, its gates, its next state (each state: output, then cell).
        std::vector<float> previous(rows * 2 * width);
        std::vector<float> gate(rows * gates);
        std::vector<float> next(rows * 2 * width);
        std::vector<float> output(rows * width);
        for (std::size_t row = 0; row < rows; ++row)
        {
            float* const from = &previous[row * 2 * width];
            std::copy_n(states[row] != nullptr ? states[row] : &next[(row - 1) * 2 * width], 2 * width, from);
            for (std::size_t out = 0; out < gates; ++out)
            {
                float inputTerm = lstm.InputBiases().value[out];
                float stateTerm = lstm.StateBiases().value[out];
                for (std::size_t in = 0; in < inputs; ++in)
                {
                    inputTerm += inputWeights[out * inputs + in] * input[row * inputs + in];
                }
                for (std::size_t in = 0; in < width; ++in)
                {
                    stateTerm += stateWeights[out * width + in] * from[in];
                }
                float const term = inputTerm + stateTerm;
                gate[row * gates + out] = out / width == 2 ? std::tanh(term) : sigmoid(term);
            }
            for (std::size_t unit = 0; unit < width; ++unit)
            {
                float const* const of = &gate[row * gates + unit];
                float const cell = of[width] * from[width + unit] + of[0] * of[2 * width];
                next[(row * 2 + 1) * width + unit] = cell;
                next[row * 2 * width + unit] = output[row * width + unit] = of[3 * width] * std::tanh(cell);
            }
        }

        // Sequence after sequence, each from its last row to its first.
        std::vector<float> inputGradient(rows * inputs, 0.F);
        std::vector<float> delta(gates);
        for (std::size_t first = 0, last = 0; first < rows; first = last)
        {
            for (last = first + 1; last < rows && states[last] == nullptr;) ++last;
            std::vector<float> carriedOutput(width, 0.F);
            std::vector<float> carriedCell(width, 0.F);
            for (std::size_t row = last; row-- > first;)
            {
                float const* const from = &previous[row * 2 * width];
                for (std::size_t unit = 0; unit < width; ++unit)
                {
                    float const* const of = &gate[row * gates + unit];
                    float const cellTanh = std::tanh(next[(row * 2 + 1) * width + unit]);
                    float const dOutput = outputGradient[row * width + unit] + carriedOutput[unit];
                    float const dCell = dOutput * of[3 * width] * (1.F - cellTanh * cellTanh) + carriedCell[unit];
                    delta[unit] = dCell * of[2 * width] * of[0] * (1.F - of[0]);
                    delta[width + unit] = dCell * from[width + unit] * of[width] * (1.F - of[width]);
                    delta[2 * width + unit] = dCell * of[0] * (1.F - of[2 * width] * of[2 * width]);
                    delta[3 * width + unit] = dOutput * cellTanh * of[3 * width] * (1.F - of[3 * width]);
                    carriedCell[unit] = dCell * of[width];
                }
                std::fill(carriedOutput.begin(), carriedOutput.end(), 0.F);
                for (std::size_t out = 0; out < gates; ++out)
                {
                    gradients[2][out] += delta[out];
                    gradients[3][out] += delta[out];
                    for (std::size_t in = 0; in < inputs; ++in)
                    {
                        gradients[0][out * inputs + in] += delta[out] * input[row * inputs + in];
                        inputGradient[row * inputs + in] += inputWeights[out * inputs + in] * delta[out];
                    }
                    for (std::size_t in = 0; in < width; ++in)
                    {
                        gradients[1][out * width + in] += delta[out] * from[in];
                        carriedOutput[in] += stateWeights[out * width + in] * delta[out];
                    }
                }
            }
        }

        same = SameValues(lstm.Forward(input.data(), states.data(), 0, rows), output)
            && SameValues(lstm.NextState(0), next.data(), next.size())
            && SameValues(lstm.Backward(outputGradient.data()), inputGradient) && same;
        for (std::size_t tensor = 0; tensor < 4; ++tensor)
        {
            same = same && SameValues(parameters[tensor]->gradient, gradients[tensor]);
        }
    }
    Check(same, "lstm: 1 to 9 inputs, units and rows give the bytes of the plain formulas");
}

void LstmBlock()
{
    CheckBlock("lstm", [] { return std::make_unique<LstmNode>(3, 4); }, 4);
    CheckBlock("lstm wider than its input", [] { return std::make_unique<LstmNode>(1, 5); }, 4);
}

/**
 * @brief A sum over a sequence: the target of the last step is the sum of the inputs of all
 *        the steps, which no layer without memory can give.
 */
void LstmLearns()
{
    constexpr std::size_t Steps = 5;
    constexpr std::size_t Sequences = 16;
    constexpr std::size_t Rows = Steps * Sequences;
    std::mt19937 rng(17);
    Graph graph;
    NodeId const in = graph.AddInput("in", Shape::Vector(1));
    NodeId const memory = graph.AddNode("memory", std::make_unique<LstmNode>(1, 8), {in});
    graph.AddOutput(graph.AddNode("head", std::make_unique<HeadNode>(HeadKind::Value, 8, 1), {memory}));
    graph.Reserve(Rows);
    graph.Initialize(rng);
    std::vector<float> inputs(Rows);
    std::vector<float> targets(Rows, 0.F);
    std::vector<float> const zeroState(graph.StateSize(), 0.F);
    std::vector<float const*> states(Rows, nullptr);
    std::uniform_real_distribution<float> uniform(-0.5F, 0.5F);
    for (std::size_t sequence = 0; sequence < Sequences; ++sequence)
    {
        float sum = 0.F;
        states[sequence * Steps] = zeroState.data();
        for (std::size_t step = 0; step < Steps; ++step)
        {
            inputs[sequence * Steps + step] = uniform(rng);
            sum += inputs[sequence * Steps + step];
        }
        targets[sequence * Steps + Steps - 1] = sum;
    }
    AdamSettings settings;
    settings.learningRate = 0.01F;
    Adam adam(graph.Parameters(), settings);
    std::vector<float> gradient(Rows, 0.F);
    double first = 0.0;
    double last = 0.0;
    for (int step = 0; step < 1500; ++step)
    {
        graph.BindStates(states.data());
        float const* const output = graph.Forward({{inputs.data(), nullptr}}, Rows).values;
        last = 0.0;
        // Only the last step of each sequence is judged.
        for (std::size_t sequence = 0; sequence < Sequences; ++sequence)
        {
            std::size_t const row = sequence * Steps + Steps - 1;
            float const error = output[row] - targets[row];
            gradient[row] = 2.F * error / static_cast<float>(Sequences);
            last += static_cast<double>(error) * error / Sequences;
        }
        first = step == 0 ? last : first;
        graph.ZeroGradients();
        graph.Backward(gradient.data());
        adam.Step();
    }
    graph.BindStates(nullptr);
    Check(last < 0.01 && last < 0.05 * first,
        "lstm: learns the sum of the inputs of a sequence, through time (error " + std::to_string(last) + ")");
}

std::string const LstmNetwork = R"({
  "schema": "ppokit.graph/2",
  "actor": {
    "nodes": {
      "own": { "type": "input", "from": "observation.own" },
      "seen": { "type": "dense", "width": 8 },
      "memory": { "type": "lstm", "width": 6 },
      "policy": { "type": "gaussian_head" }
    },
    "edges": [ ["own", "seen"], ["seen", "memory"], ["memory", "policy"] ]
  },
  "critic": {
    "nodes": { "own": { "type": "input", "from": "observation.own" },
               "memory": { "type": "lstm", "width": 4 },
               "past": { "type": "gru", "width": 3 },
               "value": { "type": "value" } },
    "edges": [ ["own", "memory"], ["memory", "past"], ["past", "value"] ]
  }
})";

void LstmInSchema(schema::TaskSchema const& blue)
{
    BlockGraphSchema const graphs = schema::ParseBlockGraph(LstmNetwork, "graph.json", blue);
    schema::BlockSpec const* const memory = FindBlock(graphs.actor, "memory");
    Check(memory != nullptr && memory->type == BlockType::Lstm && memory->width == 6
            && memory->output == Shape::Vector(6),
        "lstm: width read, the output has the width");
    Check(schema::BlockTypeFromName("lstm") == BlockType::Lstm
            && (schema::BlockInputPorts(BlockType::Lstm, 0) == std::vector<std::string>{"in"}),
        "lstm: a block type with one input port");
    Graph actor = schema::BuildGraph(graphs.actor);
    Graph critic = schema::BuildGraph(graphs.critic);
    Check(actor.StateSize() == 12 && critic.StateSize() == 8 + 3 && actor.Parameters().size() == 2 + 4 + 3,
        "lstm: the built networks carry an output and a cell per lstm; four parameter tensors");
    Check(RunsFinite(graphs.actor, 12) && RunsFinite(graphs.critic, 13), "lstm: the built networks run");

    std::uint64_t const identity = schema::ArtifactIdentityOf(blue, graphs).graphHash;
    for (auto const& [from, to] : {std::pair<char const*, char const*>{R"("lstm", "width": 6)", R"("lstm", "width": 7)"},
             {R"({ "type": "lstm", "width": 6 })", R"({ "type": "gru", "width": 6 })"}})
    {
        BlockGraphSchema const changed = schema::ParseBlockGraph(Replace(LstmNetwork, from, to), "graph.json", blue);
        Check(schema::ArtifactIdentityOf(blue, changed).graphHash != identity,
            std::string("lstm: part of the network identity: ") + from);
    }
    ExpectError(Replace(LstmNetwork, R"("lstm", "width": 6)", R"("lstm")"), blue, "no width",
        "actor.nodes.memory.width: missing");
    ExpectError(Replace(LstmNetwork, R"("lstm", "width": 6)", R"("lstm", "width": 0)"), blue, "width of zero",
        "actor.nodes.memory.width");
    ExpectError(Replace(LstmNetwork, R"("lstm", "width": 6)", R"("lstm", "width": 6, "activation": "tanh")"), blue,
        "activation on an lstm", "actor.nodes.memory");
    ExpectError(Replace(LstmNetwork, R"("lstm", "width": 4)", R"("lstm", "width": 4, "share": "memory")"), blue,
        "share on an lstm", "critic.nodes.memory");
    ExpectError(Replace(LstmNetwork, R"("own": { "type": "input", "from": "observation.own" },
      "seen")", R"("own": { "type": "input", "from": "observation.red_tracks" },
      "seen")"), blue, "a set before the layers", "actor.nodes.seen.in: expects a vector");
}

void LstmInEditor(schema::TaskSchema const& blue)
{
    CheckOffered("lstm", "Memory");
    GraphDocument const document = DocumentWith([](GraphDocument& edited, std::string const& own) {
        std::string const memory = edited.AddNode(Network::Actor, BlockType::Lstm, {240, 0});
        edited.Connect(Network::Actor, own, memory, "");
        return memory;
    });
    CheckDocument("lstm", document, blue);
    editor::Validation const validation = document.Validate(blue);
    Check(validation.valid && validation.actorShapes.at("lstm_1") == Shape::Vector(32)
            && validation.actorLayouts.at("lstm_1") == "memory of 64 values (output and cell of 32), cleared at each episode",
        "lstm: the editor says what it remembers, got: " + validation.message);
    GraphDocument wrong = document;
    wrong.SetParameter(Network::Actor, "lstm_1", "width", 0);
    editor::Validation const refused = wrong.Validate(blue);
    Check(!refused.valid && refused.node == "lstm_1" && refused.field == "width",
        "lstm: without a memory, the setting to change is named, got: " + refused.message);
}

// ---------------------------------------------------------------------------------------
// set_attention
// ---------------------------------------------------------------------------------------

void SetAttentionByHand()
{
    // Three entities of two values, the second absent. Queries and keys at zero: every present
    // entity weighs the present entities equally. Values through the identity.
    SetAttention attention(3, 2, false);
    attention.ValueWeights().value = {1.F, 0.F, 0.F, 1.F};
    std::vector<float> set{1.F, 2.F, 100.F, -100.F, 3.F, 6.F};
    std::vector<std::uint8_t> mask{1, 0, 1};
    std::vector<float> const plain = attention.Forward(set.data(), mask.data());
    Check(plain[0] == 2.F && plain[1] == 4.F && plain[4] == 2.F && plain[5] == 4.F,
        "set_attention: with equal scores each present entity takes the mean of the present entities");
    Check(plain[2] == 0.F && plain[3] == 0.F, "set_attention: an absent entity outputs zeros");
    set[2] = -7.F;
    set[3] = 55.F;
    std::vector<float> const other = attention.Forward(set.data(), mask.data());
    Check(SameBits(plain.data(), other.data(), 6), "set_attention: the values of an absent entity change nothing");

    SetAttention residual(3, 2, true);
    residual.ValueWeights().value = {1.F, 0.F, 0.F, 1.F};
    std::vector<float> const added = residual.Forward(set.data(), mask.data());
    Check(added[0] == 3.F && added[1] == 6.F && added[4] == 5.F && added[5] == 10.F && added[2] == 0.F,
        "set_attention: the residual adds each present entity to its output");

    // Scores that differ: q_i . k_j = x_i0 * x_j0 (first value only), scaled by 1 / sqrt(2).
    SetAttention scored(3, 2, false);
    scored.QueryWeights().value = {1.F, 0.F, 0.F, 0.F};
    scored.KeyWeights().value = {1.F, 0.F, 0.F, 0.F};
    scored.ValueWeights().value = {1.F, 0.F, 0.F, 1.F};
    std::vector<float> const sharp = scored.Forward(set.data(), mask.data());
    double const scale = 1.0 / std::sqrt(2.0);
    double const toFirst = std::exp(1.0 * 1.0 * scale);
    double const toThird = std::exp(1.0 * 3.0 * scale);
    double const weight = toThird / (toFirst + toThird);
    Check(Near(sharp[0], (1.0 - weight) * 1.0 + weight * 3.0, 1e-5) && Near(sharp[1], (1.0 - weight) * 2.0 + weight * 6.0, 1e-5),
        "set_attention: softmax of q . k / sqrt(width) over the present entities");
    std::vector<std::uint8_t> const none{0, 0, 0};
    std::vector<float> const empty = scored.Forward(set.data(), none.data());
    bool zeros = true;
    for (std::size_t index = 0; index < 6; ++index)
    {
        zeros = zeros && empty[index] == 0.F;
    }
    Check(zeros, "set_attention: an empty set outputs zeros");

    // Entities in another order give the same outputs in that order.
    std::mt19937 rng(6);
    SetAttention shuffled(3, 2, true);
    shuffled.Initialize(rng);
    std::vector<float> const ordered{0.3F, -0.8F, 0.5F, 0.1F, -0.6F, 0.9F};
    std::vector<float> const swapped{-0.6F, 0.9F, 0.5F, 0.1F, 0.3F, -0.8F};
    std::vector<std::uint8_t> const all{1, 1, 1};
    std::vector<float> const first = shuffled.Forward(ordered.data(), all.data());
    std::vector<float> const second = shuffled.Forward(swapped.data(), all.data());
    Check(Near(first[0], second[4], 1e-6) && Near(first[1], second[5], 1e-6) && Near(first[2], second[2], 1e-6)
            && Near(first[4], second[0], 1e-6),
        "set_attention: the order of the entities does not matter (equivariance)");
    Check(Refuses([] { return std::make_unique<SetAttentionNode>(0, 2, false); }, "PPOKit set_attention: sizes must be positive"),
        "set_attention: an empty capacity is refused");
}

void SetAttentionBlock()
{
    CheckBlock("set_attention", [] { return std::make_unique<SetAttentionNode>(4, 3, false); }, 3);
    CheckBlock("set_attention with residual", [] { return std::make_unique<SetAttentionNode>(5, 2, true); }, 3);
    CheckBlock("set_attention of one entity", [] { return std::make_unique<SetAttentionNode>(1, 3, true); }, 3);
    // The mask of the output is the mask of the input, and an absent entity receives no gradient.
    auto const harness = MakeHarness([] { return std::make_unique<SetAttentionNode>(4, 3, true); }, 3, 5);
    harness->Run(0, 3);
    Check(harness->graph.OutputOf(harness->node).mask == harness->masks[0].data(),
        "set_attention: the output set carries the mask of the input");
    bool untouched = true;
    std::vector<float> const& gradient = harness->graph.OutputGradient(harness->inputs[0]);
    for (std::size_t entity = 0; entity < 3 * 4; ++entity)
    {
        for (std::size_t d = 0; d < 3 && harness->masks[0][entity] == 0; ++d)
        {
            untouched = untouched && gradient[entity * 3 + d] == 0.F
                && harness->graph.OutputOf(harness->node).values[entity * 3 + d] == 0.F;
        }
    }
    Check(untouched, "set_attention: an absent entity outputs zeros and receives no gradient");
}

/** @brief Every entity learns the mean of the present entities: what an entity cannot know alone. */
void SetAttentionLearns()
{
    constexpr std::size_t Capacity = 4;
    constexpr std::size_t Width = 2;
    constexpr std::size_t Rows = 24;
    std::mt19937 rng(29);
    Graph graph;
    NodeId const in = graph.AddInput("in", Shape::Set(Capacity, Width));
    graph.AddOutput(graph.AddNode("attend", std::make_unique<SetAttentionNode>(Capacity, Width, false), {in}));
    graph.Reserve(Rows);
    graph.Initialize(rng);
    std::uniform_real_distribution<float> uniform(-1.F, 1.F);
    std::vector<float> sets(Rows * Capacity * Width);
    std::vector<std::uint8_t> masks(Rows * Capacity, 1);
    std::vector<float> targets(Rows * Capacity * Width, 0.F);
    std::size_t present = 0;
    for (std::size_t row = 0; row < Rows; ++row)
    {
        float sum[Width] = {};
        std::size_t count = 0;
        for (std::size_t entity = 0; entity < Capacity; ++entity)
        {
            masks[row * Capacity + entity] = (row + entity) % 4 == 3 ? 0 : 1;
            for (std::size_t d = 0; d < Width; ++d)
            {
                sets[(row * Capacity + entity) * Width + d] = uniform(rng);
                sum[d] += masks[row * Capacity + entity] != 0 ? sets[(row * Capacity + entity) * Width + d] : 0.F;
            }
            count += masks[row * Capacity + entity];
        }
        present += count;
        for (std::size_t entity = 0; entity < Capacity; ++entity)
        {
            for (std::size_t d = 0; d < Width && masks[row * Capacity + entity] != 0; ++d)
            {
                targets[(row * Capacity + entity) * Width + d] = sum[d] / static_cast<float>(count);
            }
        }
    }
    AdamSettings settings;
    settings.learningRate = 0.02F;
    Adam adam(graph.Parameters(), settings);
    std::vector<float> gradient(targets.size(), 0.F);
    double const values = static_cast<double>(present * Width);
    double first = 0.0;
    double last = 0.0;
    for (int step = 0; step < 1500; ++step)
    {
        float const* const output = graph.Forward({{sets.data(), masks.data()}}, Rows).values;
        last = 0.0;
        for (std::size_t index = 0; index < targets.size(); ++index)
        {
            bool const here = masks[index / Width] != 0;
            float const error = here ? output[index] - targets[index] : 0.F;
            gradient[index] = 2.F * error / static_cast<float>(values);
            last += static_cast<double>(error) * error / values;
        }
        first = step == 0 ? last : first;
        graph.ZeroGradients();
        graph.Backward(gradient.data());
        adam.Step();
    }
    Check(last < 0.005 && last < 0.05 * first,
        "set_attention: every entity learns the mean of the present entities (error " + std::to_string(last) + ")");
}

std::string const SetAttentionNetwork = R"({
  "schema": "ppokit.graph/2",
  "actor": {
    "nodes": {
      "own": { "type": "input", "from": "observation.own" },
      "red": { "type": "input", "from": "observation.red_tracks" },
      "embed": { "type": "entity_encoder", "width": 8 },
      "among": { "type": "set_attention", "residual": true },
      "pooled": { "type": "masked_pool", "mode": "max" },
      "joined": { "type": "concat" },
      "policy": { "type": "gaussian_head" }
    },
    "edges": [ ["red", "embed"], ["embed", "among"], ["among", "pooled"], ["own", "joined.in1"],
               ["pooled", "joined.in2"], ["joined", "policy"] ]
  },
  "critic": {
    "nodes": { "red": { "type": "input", "from": "observation.red_tracks" },
               "among": { "type": "set_attention" },
               "pooled": { "type": "masked_pool", "mode": "mean" },
               "value": { "type": "value" } },
    "edges": [ ["red", "among"], ["among", "pooled"], ["pooled", "value"] ]
  }
})";

void SetAttentionInSchema(schema::TaskSchema const& blue)
{
    BlockGraphSchema const graphs = schema::ParseBlockGraph(SetAttentionNetwork, "graph.json", blue);
    schema::BlockSpec const* const among = FindBlock(graphs.actor, "among");
    schema::BlockSpec const* const plain = FindBlock(graphs.critic, "among");
    Check(among != nullptr && among->type == BlockType::SetAttention && among->residual
            && among->output == Shape::Set(10, 8) && plain != nullptr && !plain->residual
            && plain->output == Shape::Set(10, 13),
        "set_attention: residual read (off by default), the output is a set of the shape of the input");
    Check(schema::BlockTypeFromName("set_attention") == BlockType::SetAttention
            && (schema::BlockInputPorts(BlockType::SetAttention, 0) == std::vector<std::string>{"in"}),
        "set_attention: a block type with one input port");
    Check(RunsFinite(graphs.actor, 14) && RunsFinite(graphs.critic, 15), "set_attention: the built networks run");
    Graph actor = schema::BuildGraph(graphs.actor);
    Check(actor.Parameters().size() == 2 + 3 + 3, "set_attention: three matrices are parameters of the network");

    std::uint64_t const identity = schema::ArtifactIdentityOf(blue, graphs).graphHash;
    auto const identityOf = [&](std::string const& text) {
        return schema::ArtifactIdentityOf(blue, schema::ParseBlockGraph(text, "graph.json", blue)).graphHash;
    };
    Check(identityOf(Replace(SetAttentionNetwork, R"("set_attention", "residual": true)", R"("set_attention")")) != identity,
        "set_attention: residual is part of the network identity");
    Check(identityOf(Replace(SetAttentionNetwork, R"({ "type": "set_attention" })", R"({ "type": "set_attention", "residual": false })"))
            == identity,
        "set_attention: residual written off is the same network");

    ExpectError(Replace(SetAttentionNetwork, R"("residual": true)", R"("residual": 1)"), blue, "residual not a boolean",
        "actor.nodes.among.residual: expected true or false");
    ExpectError(Replace(SetAttentionNetwork, R"("residual": true)", R"("width": 8)"), blue, "width on a set_attention",
        "actor.nodes.among");
    ExpectError(Replace(SetAttentionNetwork, R"({ "type": "set_attention" })", R"({ "type": "set_attention", "share": "among" })"),
        blue, "share on a set_attention", "critic.nodes.among");
    ExpectError(Replace(SetAttentionNetwork, R"(["red", "embed"], ["embed", "among"], ["among", "pooled"], ["own", "joined.in1"])",
                    R"(["red", "embed"], ["own", "among"], ["embed", "pooled"], ["among", "joined.in1"])"),
        blue, "set_attention of a vector", "actor.nodes.among.in: expects a set, node 'own' gives vector[7]");
    ExpectError(Replace(SetAttentionNetwork, R"(["among", "pooled"], ["own", "joined.in1"],
               ["pooled", "joined.in2"])", R"(["embed", "pooled"], ["own", "joined.in1"],
               ["among", "joined.in2"])"),
        blue, "a set into a concat", "actor.nodes.joined.in2: expects a vector, node 'among' gives set[10 x 8]");
}

void SetAttentionInEditor(schema::TaskSchema const& blue)
{
    CheckOffered("set_attention", "Sets");
    GraphDocument const document = DocumentWith([](GraphDocument& edited, std::string const& own) {
        std::string const red = edited.AddNode(Network::Actor, BlockType::Input, {0, 120});
        edited.SetParameter(Network::Actor, red, "from", "observation.red_tracks");
        std::string const embed = edited.AddNode(Network::Actor, BlockType::EntityEncoder, {240, 120});
        std::string const among = edited.AddNode(Network::Actor, BlockType::SetAttention, {480, 120});
        std::string const pooled = edited.AddNode(Network::Actor, BlockType::MaskedPool, {720, 120});
        std::string const joined = edited.AddNode(Network::Actor, BlockType::Concat, {840, 0});
        edited.Connect(Network::Actor, red, embed, "");
        edited.Connect(Network::Actor, embed, among, "");
        edited.Connect(Network::Actor, among, pooled, "");
        edited.Connect(Network::Actor, own, joined, "in1");
        edited.Connect(Network::Actor, pooled, joined, "in2");
        return joined;
    });
    CheckDocument("set_attention", document, blue);
    editor::Validation const validation = document.Validate(blue);
    Check(validation.valid && validation.actorShapes.at("set_attention_1") == Shape::Set(10, 8)
            && document.At(Network::Actor).nodes[3].parameters.value("residual", false),
        "set_attention: a new block has its residual on and shows a set of the shape of its input");
    GraphDocument wrong = document;
    wrong.Disconnect(Network::Actor, "set_attention_1", "");
    wrong.Connect(Network::Actor, "input_1", "set_attention_1", "");
    editor::Validation const refused = wrong.Validate(blue);
    Check(!refused.valid && refused.node == "set_attention_1" && refused.message.find("expects a set") != std::string::npos,
        "set_attention: a vector on its port is reported there, got: " + refused.message);
}

// ---------------------------------------------------------------------------------------
// select on a set: the same columns of every entity
// ---------------------------------------------------------------------------------------

/** @brief The columns 2, 0, 2 of a set of 4 entities of 3 values; the presence column is not kept. */
std::unique_ptr<Node> ColumnsOfASet()
{
    return std::make_unique<SelectNode>(Shape::Set(4, 3), std::vector<std::size_t>{2, 0, 2});
}

void SelectOfASetBlock()
{
    CheckBlock("select of a set", ColumnsOfASet, 0);
    CheckBlock("select of a set of one entity",
        [] { return std::make_unique<SelectNode>(Shape::Set(1, 5), std::vector<std::size_t>{4}); }, 0);

    auto const harness = MakeHarness(ColumnsOfASet, 3, 5);
    Signal const output = harness->graph.Forward(harness->Signals(0), 3);
    bool copied = true;
    for (std::size_t entity = 0; entity < 3 * 4; ++entity)
    {
        float const* const from = &harness->values[0][entity * 3];
        float const* const to = output.values + entity * 3;
        copied = copied && to[0] == from[2] && to[1] == from[0] && to[2] == from[2];
    }
    Check(copied, "select of a set: every entity of every row gives the chosen columns, in the chosen order");
    Check(output.mask != nullptr
            && std::equal(output.mask, output.mask + 3 * 4, harness->masks[0].begin(), harness->masks[0].end()),
        "select of a set: the entities present are those of the input, whatever the columns kept");
    Check(harness->graph.At(harness->node).OutputShape() == Shape::Set(4, 3),
        "select of a set: the output is a set of the same entities");
    Check(Refuses([] { return std::make_unique<SelectNode>(Shape::Set(4, 3), std::vector<std::size_t>{3}); },
              "index 3 is outside an input of width 3"),
        "select of a set: an index counts the values of one entity");
}

/** @brief The kinematics of every track without its presence column, then the usual blocks. */
std::string const SelectOfASetNetwork = R"({
  "schema": "ppokit.graph/2",
  "actor": {
    "nodes": {
      "own": { "type": "input", "from": "observation.own" },
      "red": { "type": "input", "from": "observation.red_tracks" },
      "columns": { "type": "select", "indices": [3, 0] },
      "embed": { "type": "entity_encoder", "width": 8 },
      "pooled": { "type": "masked_pool", "mode": "max" },
      "joined": { "type": "concat" },
      "policy": { "type": "gaussian_head" }
    },
    "edges": [ ["red", "columns"], ["columns", "embed"], ["embed", "pooled"], ["own", "joined.in1"],
               ["pooled", "joined.in2"], ["joined", "policy"] ]
  },
  "critic": {
    "nodes": { "own": { "type": "input", "from": "observation.own" },
               "some": { "type": "select", "indices": [1, 4] },
               "value": { "type": "value" } },
    "edges": [ ["own", "some"], ["some", "value"] ]
  }
})";

void SelectOfASetInSchema(schema::TaskSchema const& blue)
{
    std::string const refusal = RefusalOf(SelectOfASetNetwork, blue);
    Check(refusal.empty(), "select of a set: accepted by the schema, got: " + refusal);
    if (!refusal.empty())
    {
        return;
    }
    BlockGraphSchema const graphs = schema::ParseBlockGraph(SelectOfASetNetwork, "graph.json", blue);
    Check(FindBlock(graphs.actor, "columns")->output == Shape::Set(10, 2)
            && FindBlock(graphs.critic, "some")->output == Shape::Vector(2),
        "select: a set gives a set of the same entities, a vector gives a vector");
    Check(RunsFinite(graphs.actor, 16) && RunsFinite(graphs.critic, 17), "select of a set: the built networks run");
    auto const identityOf = [&](std::string const& text) {
        return schema::ArtifactIdentityOf(blue, schema::ParseBlockGraph(text, "graph.json", blue)).graphHash;
    };
    Check(identityOf(Replace(SelectOfASetNetwork, "[3, 0]", "[0, 3]")) != identityOf(SelectOfASetNetwork),
        "select of a set: the columns and their order are part of the network identity");
    ExpectError(Replace(SelectOfASetNetwork, "[3, 0]", "[3, 13]"), blue, "column outside an entity",
        "index 13 is outside an input of width 13");
    ExpectError(Replace(SelectOfASetNetwork, R"(["embed", "pooled"], ["own", "joined.in1"],
               ["pooled", "joined.in2"])", R"(["embed", "pooled"], ["own", "joined.in1"],
               ["columns", "joined.in2"])"),
        blue, "a selected set into a concat", "actor.nodes.joined.in2: expects a vector, node 'columns' gives set[10 x 2]");
}

void SelectOfASetInEditor(schema::TaskSchema const& blue)
{
    GraphDocument const document = DocumentWith([](GraphDocument& edited, std::string const& own) {
        std::string const red = edited.AddNode(Network::Actor, BlockType::Input, {0, 120});
        edited.SetParameter(Network::Actor, red, "from", "observation.red_tracks");
        std::string const columns = edited.AddNode(Network::Actor, BlockType::Select, {240, 120});
        std::string const pooled = edited.AddNode(Network::Actor, BlockType::MaskedPool, {480, 120});
        std::string const joined = edited.AddNode(Network::Actor, BlockType::Concat, {840, 0});
        edited.Connect(Network::Actor, red, columns, "");
        edited.Connect(Network::Actor, columns, pooled, "");
        edited.Connect(Network::Actor, own, joined, "in1");
        edited.Connect(Network::Actor, pooled, joined, "in2");
        return joined;
    });
    CheckDocument("select of a set", document, blue);
    editor::Validation const validation = document.Validate(blue);
    Check(validation.valid && validation.actorShapes.at("select_1") == Shape::Set(10, 1),
        "select of a set: the editor shows a set of the same entities");
}

} // namespace

int main()
{
    try
    {
        schema::TaskSchema const blue = schema::LoadTaskSchema(PPOKIT_BLUE_TASK);
        ActivationsByHand();
        ActivationsInBlocks();
        ActivationsLearn();
        ActivationsInSchema(blue);
        LayerNormBlock();
        AddBlock();
        ResidualNetworkLearns();
        LayerNormAndAddInSchema(blue);
        LayerNormAndAddInEditor(blue);
        EmbeddingBlock();
        EmbeddingLearns();
        EmbeddingInSchema(blue);
        EmbeddingInEditor(blue);
        Pool2dByHand();
        Pool2dBlock();
        Pool2dLearns();
        Pool2dInSchema(blue);
        Pool2dInEditor(blue);
        LstmByHand();
        LstmThroughTime();
        LstmIsPlainArithmetic();
        LstmBlock();
        LstmLearns();
        LstmInSchema(blue);
        LstmInEditor(blue);
        SetAttentionByHand();
        SetAttentionBlock();
        SetAttentionLearns();
        SetAttentionInSchema(blue);
        SetAttentionInEditor(blue);
        SelectOfASetBlock();
        SelectOfASetInSchema(blue);
        SelectOfASetInEditor(blue);
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: unexpected exception: " << error.what() << '\n';
        ++failures;
    }
    if (failures != 0)
    {
        std::cerr << failures << " extra block check(s) failed\n";
        return 1;
    }
    std::cout << "PPOKit extra graph block tests passed\n";
    return 0;
}
