// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief A deterministic decision of one agent as standard ONNX operators (opset 17).
 * @details Vectors are rows, sets are matrices with a separate column of presence flags.
 * Recurrent state follows Graph::BindStates: each GRU contributes h, each LSTM h then c.
 * We keep the original parameter layout. As in the C export, only the means of a Gaussian
 * head enter a decision. A runtime may round a reduction or activation differently.
 */
#include "onnx_model.hpp"
#include "policy_export_companions.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace ppokit::tools::onnx {

namespace {

using schema::BlockSpec;
using schema::BlockType;
using Index = std::int64_t;
using Indices = std::vector<Index>;
using Names = std::vector<std::string>;

// TensorProto.DataType numbers used by Cast.
constexpr Index Float = 1;
constexpr Index Int64 = 7;
constexpr Index Bool = 9;
constexpr Index Double = 11;

Index Dimension(std::size_t value)
{
    if (value > static_cast<std::size_t>(std::numeric_limits<Index>::max()))
    {
        throw PolicyExportError("ONNX: dimension outside the int64 range");
    }
    return static_cast<Index>(value);
}

struct Signal final
{
    std::string values;
    Index width;
    std::string mask;
};

class ActorWriter final
{
public:
    explicit ActorWriter(PolicyExportModel const& model) : model_(model) {}

    Graph Write()
    {
        auto const observations = Dimension(model_.task->observation.size);
        auto const memory = Dimension(model_.graph->StateSize());
        graph_.inputs.push_back({"observation", {1, observations}});
        inputValid_ = Finite("observation");
        if (memory != 0)
        {
            graph_.inputs.push_back({"memory", {1, memory}});
            inputValid_ = Op("And", {inputValid_, Finite("memory")});
        }
        std::string const observation = Normalize();
        for (auto const& block : model_.actor->blocks)
        {
            if (block.type == BlockType::Component || block.type == BlockType::Value)
            {
                throw PolicyExportError("ONNX: unsupported actor block '" + block.name + "' ("
                    + schema::BlockTypeName(block.type) + ")");
            }
            parameters_.clear();
            model_.graph->At(model_.graph->Find(block.name)).CollectParameters(parameters_);
            signals_.emplace(block.name, Emit(block, observation));
        }
        if (memory != stateOffset_)
        {
            throw PolicyExportError("ONNX: inconsistent actor state size");
        }
        Decisions();
        return std::move(graph_);
    }

private:
    // Assign names in emission order. Braced input lists sequence nested emissions
    // left to right, so a round trip does not depend on argument evaluation order.
    std::string Op(std::string op, Names inputs, std::vector<Attribute> attributes = {})
    {
        std::string const result = "v" + std::to_string(graph_.nodes.size());
        graph_.nodes.push_back({std::move(op), std::move(inputs), {result}, std::move(attributes)});
        return result;
    }

    void Output(std::string const& name, std::string const& value, Index width)
    {
        graph_.nodes.push_back({"Identity", {value}, {name}, {}});
        graph_.outputs.push_back({name, {1, width}});
    }

    template<typename T>
    std::string Vector(std::vector<T> data)
    {
        std::string const name = "c" + std::to_string(graph_.initializers.size());
        graph_.initializers.push_back({name, {Dimension(data.size())}, std::move(data)});
        return name;
    }

    std::string Number(float value) { return Vector<float>({value}); }

    std::string Weight(BlockSpec const& block, std::size_t index, Indices shape)
    {
        auto const& values = parameters_.at(index)->value;
        auto remaining = Dimension(values.size());
        for (Index const dimension : shape)
        {
            if (dimension <= 0 || remaining % dimension != 0)
            {
                throw PolicyExportError("ONNX: inconsistent tensor shape in block '" + block.name + "'");
            }
            remaining /= dimension;
        }
        if (remaining != 1 || !std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); }))
        {
            throw PolicyExportError("ONNX: invalid parameters in block '" + block.name + "'");
        }
        std::string const name = "w" + std::to_string(signals_.size()) + "_" + std::to_string(index);
        graph_.initializers.push_back({name, std::move(shape), values});
        return name;
    }

    std::string Cast(std::string const& x, Index type) { return Op("Cast", {x}, {{"to", type}}); }

    std::string Concat(Names values, Index axis = 1)
    {
        if (values.empty()) throw PolicyExportError("ONNX: empty actor signal");
        if (values.size() == 1) return values.front();
        return Op("Concat", std::move(values), {{"axis", axis}});
    }

    std::string Columns(std::string const& x, Index start, Index size)
    {
        if (start < 0 || size <= 0 || start > std::numeric_limits<Index>::max() - size)
        {
            throw PolicyExportError("ONNX: invalid column range");
        }
        return Op("Slice", {x, Vector<Index>({start}), Vector<Index>({start + size}), Vector<Index>({1})});
    }

    std::string Gather(std::string const& x, Indices indices, Index axis = 1)
    {
        return Op("Gather", {x, Vector(std::move(indices))}, {{"axis", axis}});
    }

    std::string All(std::string const& flags) { return Cast(Op("ReduceMin", {Cast(flags, Float)}), Bool); }
    std::string Any(std::string const& flags) { return Cast(Op("ReduceMax", {Cast(flags, Float)}), Bool); }

    std::string Finite(std::string const& x)
    {
        return Op("Not", {Any(Op("Or", {Op("IsNaN", {x}), Op("IsInf", {x})}))});
    }

    std::string Present(std::string const& x) { return Op("Greater", {x, Number(0.5F)}); }

    // Only the network reads normalized values. Running features with fewer than
    // two samples pass through, as do missing entities, even if a clip was set.
    std::string Normalize()
    {
        auto const* normalizer = model_.normalizer;
        if (normalizer == nullptr || !normalizer->Enabled()) return "observation";
        auto const size = model_.task->observation.size;
        if (normalizer->Size() != size) throw PolicyExportError("ONNX: wrong observation statistics size");

        auto const& spec = normalizer->Spec();
        auto const raw = core::ObservationNormalizationSpec::Raw;
        std::vector<double> center(size, 0.), scale(size, 1.), clip(size, std::numeric_limits<float>::max());
        Indices flags(size, 0);
        std::vector<float> alwaysPresent(size, 1.F);
        bool hasFlags = false;
        for (std::size_t i = 0; i < size; ++i)
        {
            auto const feature = spec.featureOf[i];
            if (feature == raw || !normalizer->Known(feature)) continue;
            center[i] = normalizer->Center(feature);
            scale[i] = normalizer->Scale(feature);
            clip[i] = spec.features[feature].clip;
            if (!std::isfinite(center[i]) || !std::isfinite(scale[i]) || scale[i] <= 0.)
            {
                throw PolicyExportError("ONNX: invalid observation statistics");
            }
            if (spec.presenceOf[i] != raw)
            {
                flags[i] = Dimension(spec.presenceOf[i]);
                alwaysPresent[i] = 0.F;
                hasFlags = true;
            }
        }
        auto const centered = Op("Sub", {Cast("observation", Double), Vector(std::move(center))});
        auto const scaled = Op("Div", {centered, Vector(std::move(scale))});
        auto const limit = Vector(std::move(clip));
        auto const clipped = Op("Max", {Op("Min", {scaled, limit}), Op("Neg", {limit})});
        auto const normalized = Cast(clipped, Float);
        if (!hasFlags) return normalized;
        auto const present = Op("Or", {Present(Gather("observation", std::move(flags))),
            Cast(Vector(std::move(alwaysPresent)), Bool)});
        return Op("Where", {present, normalized, "observation"});
    }

    Signal Input(BlockSpec const& block, std::string const& observation)
    {
        auto const& names = model_.actor->inputs;
        auto const position = std::find(names.begin(), names.end(), block.name);
        if (position == names.end()) throw PolicyExportError("ONNX: unbound input '" + block.name + "'");
        auto const& slice = model_.inputs.at(static_cast<std::size_t>(position - names.begin()));
        auto const size = model_.task->observation.size;
        auto const count = block.output.Size();
        if (slice.action || slice.shape != block.output || slice.offset > size || count > size - slice.offset)
        {
            throw PolicyExportError("ONNX: invalid observation slice for '" + block.name + "'");
        }
        auto const width = Dimension(block.output.width);
        auto const values = count == size ? observation : Columns(observation, Dimension(slice.offset), Dimension(count));
        if (block.output.kind == graph::SignalKind::Vector) return {values, width, {}};
        if (!slice.maskFeature || *slice.maskFeature >= block.output.width)
        {
            throw PolicyExportError("ONNX: invalid presence flag for '" + block.name + "'");
        }
        auto const set = Op("Reshape", {values, Vector<Index>({Dimension(block.output.capacity), width})});
        return {set, width, Present(Columns(set, Dimension(*slice.maskFeature), 1))};
    }

    std::string Activate(std::string const& x, graph::Activation activation)
    {
        switch (activation)
        {
        case graph::Activation::Identity: return x;
        case graph::Activation::Relu: return Op("Relu", {x});
        case graph::Activation::Tanh: return Op("Tanh", {x});
        case graph::Activation::Elu: return Op("Elu", {x});
        case graph::Activation::LeakyRelu: return Op("LeakyRelu", {x}, {{"alpha", graph::LeakyReluSlope}});
        case graph::Activation::Sigmoid: return Op("Sigmoid", {x});
        case graph::Activation::Gelu:
        {
            auto const erf = Op("Erf", {Op("Mul", {x, Number(0.70710678118654752440F)})});
            return Op("Mul", {Op("Mul", {Number(0.5F), x}), Op("Add", {Number(1.F), erf})});
        }
        }
        throw PolicyExportError("ONNX: unsupported activation");
    }

    std::string Affine(BlockSpec const& block, std::string const& x, Index inputs, Index outputs,
        std::size_t weights, std::size_t biases)
    {
        return Op("Gemm", {x, Weight(block, weights, {outputs, inputs}), Weight(block, biases, {outputs})},
            {{"transB", Index{1}}});
    }

    std::string LayerNorm(BlockSpec const& block, Signal const& input)
    {
        auto const& x = input.values;
        auto const centered = Op("Sub", {x, Op("ReduceMean", {x})});
        auto const variance = Op("ReduceMean", {Op("Mul", {centered, centered})});
        auto const deviation = Op("Sqrt", {Op("Add", {variance, Number(block.epsilon)})});
        auto const scaled = Op("Mul", {Weight(block, 0, {input.width}), Op("Div", {centered, deviation})});
        return Op("Add", {scaled, Weight(block, 1, {input.width})});
    }

    std::string Embedding(BlockSpec const& block, Signal const& input)
    {
        auto const& x = input.values;
        auto const categories = Dimension(block.categories);
        auto const range = Op("And", {Op("GreaterOrEqual", {x, Number(0.F)}),
            Op("Less", {x, Number(static_cast<float>(categories))})});
        auto const valid = Op("And", {range, Op("Equal", {x, Op("Floor", {x})})});
        inputValid_ = Op("And", {inputValid_, All(valid)});

        // Gather always executes, even on a refusal. Select a safe index before
        // converting to int64. Each feature has its own table of categories.
        auto const safe = Cast(Op("Where", {valid, x, Number(0.F)}), Int64);
        Indices offsets;
        for (Index i = 0; i < input.width; ++i) offsets.push_back(i * categories);
        auto const indices = Op("Add", {safe, Vector(std::move(offsets))});
        auto const table = Weight(block, 0, {input.width * categories, Dimension(block.width)});
        return Op("Flatten", {Op("Gather", {table, indices})});
    }

    // In double, as the library: a float subtraction loses a narrow interval and overflows on a huge one.
    std::string DynamicRange(BlockSpec const& block, std::string const& value, std::string const& minimum,
        std::string const& maximum)
    {
        auto const ordered = Op("Less", {minimum, maximum});
        auto const x = Cast(value, Double);
        auto const low = Cast(minimum, Double);
        auto const high = Cast(maximum, Double);
        auto const above = Op("Sub", {x, low});
        std::string result;
        if (block.rangeMode == graph::DynamicRangeMode::Margins)
        {
            auto const margins = Concat({above, Op("Sub", {high, x})});
            result = Op("Div", {margins, Vector<double>({static_cast<double>(block.scale)})});
        }
        else
        {
            // Every node executes, even on a refusal: never divide by an empty interval.
            auto const width = Op("Where", {ordered, Op("Sub", {high, low}), Vector<double>({1.})});
            result = Op("Div", {above, width});
            if (block.rangeMode == graph::DynamicRangeMode::Centered)
                result = Op("Sub", {Op("Mul", {Vector<double>({2.}), result}), Vector<double>({1.})});
        }
        // Compared before the conversion, which has no defined result past the largest float.
        auto const largest = Vector<double>({static_cast<double>(std::numeric_limits<float>::max())});
        auto const valid = Op("And", {ordered, Op("LessOrEqual", {Op("Abs", {result}), largest})});
        inputValid_ = Op("And", {inputValid_, All(valid)});
        return Cast(Op("Where", {valid, result, Vector<double>({0.})}), Float);
    }

    Names Gates(std::string const& x, std::size_t count)
    {
        Names gates;
        for (std::size_t i = 0; i < count; ++i)
        {
            gates.push_back("gate" + std::to_string(graph_.nodes.size()) + "_" + std::to_string(i));
        }
        graph_.nodes.push_back({"Split", {x}, gates, {{"axis", Index{1}}}});
        return gates;
    }

    // One step, using the PPOKit gate order and applying the GRU reset *after*
    // the state projection. This also keeps the two bias tensors distinct.
    std::string Recurrent(BlockSpec const& block, Signal const& input)
    {
        bool const lstm = block.type == BlockType::Lstm;
        auto const width = Dimension(block.width);
        auto const outputs = width * (lstm ? 4 : 3);
        auto const h = Columns("memory", stateOffset_, width);
        stateOffset_ += width;
        auto const x = Affine(block, input.values, input.width, outputs, 0, 2);
        auto const state = Affine(block, h, width, outputs, 1, 3);
        if (lstm)
        {
            auto const oldCell = Columns("memory", stateOffset_, width);
            stateOffset_ += width;
            auto const gates = Gates(Op("Add", {x, state}), 4);
            auto const retained = Op("Mul", {Op("Sigmoid", {gates[1]}), oldCell});
            auto const added = Op("Mul", {Op("Sigmoid", {gates[0]}), Op("Tanh", {gates[2]})});
            auto const cell = Op("Add", {retained, added});
            auto const next = Op("Mul", {Op("Sigmoid", {gates[3]}), Op("Tanh", {cell})});
            nextState_.push_back(next);
            nextState_.push_back(cell);
            return next;
        }
        auto const fromInput = Gates(x, 3);
        auto const fromState = Gates(state, 3);
        auto const reset = Op("Sigmoid", {Op("Add", {fromInput[0], fromState[0]})});
        auto const update = Op("Sigmoid", {Op("Add", {fromInput[1], fromState[1]})});
        auto const candidate = Op("Tanh", {Op("Add", {fromInput[2], Op("Mul", {reset, fromState[2]})})});
        auto const added = Op("Mul", {Op("Sub", {Number(1.F), update}), candidate});
        auto const next = Op("Add", {added, Op("Mul", {update, h})});
        nextState_.push_back(next);
        return next;
    }

    // A conv1d is a grid with one row. Explicit pads also cover even kernels.
    std::string Grid(BlockSpec const& block, Signal const& input)
    {
        auto const& spec = block.convolution;
        bool const line = block.type == BlockType::Conv1d;
        auto const channels = Dimension(spec.channels);
        auto const height = line ? 1 : Dimension(spec.height);
        if (channels == 0 || height == 0 || input.width == 0 || input.width % channels != 0
            || (input.width / channels) % height != 0)
        {
            throw PolicyExportError("ONNX: inconsistent grid dimensions in block '" + block.name + "'");
        }
        auto const width = input.width / channels / height;
        auto const stride = Dimension(spec.stride);
        auto const kernel = Dimension(spec.kernel);
        auto grid = Op("Reshape", {input.values, Vector<Index>({1, channels, height, width})});
        if (block.type == BlockType::Pool2d)
        {
            auto const pool = block.pool == graph::PoolMode::Max ? "MaxPool" : "AveragePool";
            return Op("Flatten", {Op(pool, {grid}, {{"kernel_shape", Indices{kernel, kernel}},
                {"strides", Indices{stride, stride}}})});
        }
        auto const vertical = line ? graph::ConvPadding::None : graph::VerticalPadding(spec.gridPadding);
        auto const horizontal = line ? spec.padding : graph::HorizontalPadding(spec.gridPadding);
        auto const top = Dimension(graph::ConvPaddingBefore(spec.kernel, vertical));
        auto const bottom = Dimension(graph::ConvPaddingAfter(spec.kernel, vertical));
        auto left = Dimension(graph::ConvPaddingBefore(spec.kernel, horizontal));
        auto right = Dimension(graph::ConvPaddingAfter(spec.kernel, horizontal));
        if (horizontal == graph::ConvPadding::Circular)
        {
            Indices columns;
            for (Index i = -left; i < width + right; ++i) columns.push_back((i + width) % width);
            grid = Gather(grid, std::move(columns), 3);
            left = right = 0;
        }
        auto const filters = Dimension(spec.filters);
        auto const weights = Weight(block, 0, {filters, channels, line ? 1 : kernel, kernel});
        auto const convolved = Op("Conv", {grid, weights, Weight(block, 1, {filters})},
            {{"pads", Indices{top, left, bottom, right}}, {"strides", Indices{stride, stride}}});
        return Op("Flatten", {Activate(convolved, block.activation)});
    }

    std::string MaskedPool(BlockSpec const& block, Signal const& set)
    {
        if (block.pool == graph::PoolMode::Max)
        {
            auto const floor = Number(block.maskFill.value_or(std::numeric_limits<float>::lowest()));
            auto const result = Op("ReduceMax", {Op("Where", {set.mask, set.values, floor})}, {{"axes", Indices{0}}});
            // With a fill the maximum starts there, including when every entity is present.
            if (block.maskFill) return Op("Max", {result, floor});
            return Op("Where", {Any(set.mask), result, Number(0.F)});
        }
        auto const sum = Op("ReduceSum", {Op("Where", {set.mask, set.values, Number(0.F)}), Vector<Index>({0})});
        auto const count = Op("ReduceSum", {Cast(set.mask, Float)});
        return Op("Div", {sum, Op("Max", {count, Number(1.F)})});
    }

    // MaskedAttention and SetAttention share the same softmax over present
    // entities. With a mask fill even absent entities take part in the sum.
    std::string Attention(BlockSpec const& block, Signal const& set, std::string const& query,
        std::string const& keys, std::string const& values)
    {
        auto const scores = Op("MatMul", {query, Op("Transpose", {keys})});
        auto const root = Op("Sqrt", {Number(static_cast<float>(set.width))});
        auto const present = Op("Transpose", {set.mask});
        if (block.maskFill)
        {
            auto const fill = Op("Where", {present, Number(0.F), Number(*block.maskFill)});
            auto const logits = Op("Add", {Op("Div", {scores, root}), fill});
            return Op("MatMul", {Op("Softmax", {logits}), values});
        }
        auto const scaled = Op("Mul", {scores, Op("Div", {Number(1.F), root})});
        auto const masked = Op("Where", {present, scaled, Number(std::numeric_limits<float>::lowest())});
        auto const largest = Op("ReduceMax", {masked}, {{"axes", Indices{1}}});
        auto const terms = Op("Where", {present, Op("Exp", {Op("Sub", {masked, largest})}), Number(0.F)});
        // A nonempty row includes exp(0) = 1. An empty set must return zeros.
        auto const sum = Op("ReduceSum", {terms, Vector<Index>({1})});
        auto const weights = Op("Div", {terms, Op("Max", {sum, Number(1.F)})});
        return Op("MatMul", {weights, Op("Where", {set.mask, values, Number(0.F)})});
    }

    std::string SetAttention(BlockSpec const& block, Signal const& set)
    {
        auto const project = [&](std::size_t index) {
            return Op("Gemm", {set.values, Weight(block, index, {set.width, set.width})}, {{"transB", Index{1}}});
        };
        auto const query = project(0);
        auto const keys = project(1);
        auto const values = project(2);
        auto result = Attention(block, set, query, keys, values);
        if (block.residual) result = Op("Add", {set.values, result});
        return Op("Where", {set.mask, result, Number(0.F)});
    }

    Signal Emit(BlockSpec const& block, std::string const& observation)
    {
        if (block.type == BlockType::Input) return Input(block, observation);
        auto const source = [&](std::size_t i) -> Signal const& { return signals_.at(block.sources.at(i)); };
        auto const& input = source(0);
        auto const& x = input.values;
        auto const width = Dimension(block.output.width);
        switch (block.type)
        {
        case BlockType::GaussianHead:
        case BlockType::BernoulliHead:
        case BlockType::CategoricalHead:
            return {Affine(block, x, input.width, width, 0, 1), width, {}};
        case BlockType::Dense:
        case BlockType::Mlp:
        case BlockType::EntityEncoder:
        {
            std::size_t const count = block.type == BlockType::Mlp ? block.layers : 1;
            auto y = x;
            for (std::size_t i = 0; i < count; ++i)
            {
                auto const layer = Affine(block, y, i == 0 ? input.width : width, width, 2 * i, 2 * i + 1);
                y = Activate(layer, block.activation);
            }
            if (!input.mask.empty() && !block.encodeAbsent) y = Op("Where", {input.mask, y, Number(0.F)});
            return {y, width, input.mask};
        }
        case BlockType::Select:
            return {Gather(x, Indices(block.indices.begin(), block.indices.end())), width, input.mask};
        case BlockType::Concat:
        case BlockType::ConcatSets:
        {
            Names values, masks;
            for (auto const& name : block.sources)
            {
                auto const& signal = signals_.at(name);
                values.push_back(signal.values);
                if (!signal.mask.empty()) masks.push_back(signal.mask);
            }
            if (block.type == BlockType::ConcatSets) return {Concat(values, 0), width, Concat(masks, 0)};
            return {Concat(values), width, {}};
        }
        case BlockType::Add:
        {
            auto sum = x;
            for (std::size_t i = 1; i < block.sources.size(); ++i) sum = Op("Add", {sum, source(i).values});
            return {sum, width, {}};
        }
        case BlockType::LayerNorm: return {LayerNorm(block, input), width, {}};
        case BlockType::Embedding: return {Embedding(block, input), width, {}};
        case BlockType::DynamicRange: return {DynamicRange(block, x, source(1).values, source(2).values), width, {}};
        case BlockType::Gru:
        case BlockType::Lstm: return {Recurrent(block, input), width, {}};
        case BlockType::Conv1d:
        case BlockType::Conv2d:
        case BlockType::Pool2d: return {Grid(block, input), width, {}};
        case BlockType::MaskedPool: return {MaskedPool(block, input), width, {}};
        case BlockType::MaskedAttention:
        {
            auto const& set = source(1);
            return {Attention(block, set, x, block.keys ? source(2).values : set.values, set.values), width, {}};
        }
        case BlockType::SetAttention: return {SetAttention(block, input), width, input.mask};
        default: throw PolicyExportError("ONNX: unsupported actor block '" + block.name + "'");
        }
    }

    std::string Head(BlockType type, std::size_t width) const
    {
        for (auto const& block : model_.actor->blocks)
        {
            if (block.type == type && block.output.width == width) return signals_.at(block.name).values;
        }
        throw PolicyExportError(std::string("ONNX: missing or inconsistent ") + schema::BlockTypeName(type));
    }

    // Activity tests read the raw observation in double. Every finite float is
    // above the default threshold. Later rules for the same axis win.
    std::string Activity()
    {
        if (model_.heads.activities.empty()) return {};
        auto const size = model_.task->actionSize;
        Indices features(size, 0);
        std::vector<double> thresholds(size, std::numeric_limits<double>::lowest());
        std::vector<float> invert(size, 0.F);
        for (auto const& test : model_.heads.activities)
        {
            features.at(test.axis) = Dimension(test.feature);
            thresholds.at(test.axis) = test.threshold;
            invert.at(test.axis) = test.above ? 0.F : 1.F;
        }
        auto const raw = Cast(Gather("observation", std::move(features)), Double);
        auto const above = Op("Greater", {raw, Vector(std::move(thresholds))});
        return Op("Xor", {above, Cast(Vector(std::move(invert)), Bool)});
    }

    std::string Bernoulli(std::string const& logits)
    {
        auto const positive = Cast(Op("Greater", {logits, Number(0.F)}), Float);
        if (model_.heads.oneOnTie.empty()) return positive;
        std::vector<float> ties(model_.task->actionSize, 0.F);
        for (auto const axis : model_.heads.oneOnTie) ties.at(axis) = 1.F;
        std::vector<float> whenZero;
        for (auto const axis : model_.heads.bernoulliAxes) whenZero.push_back(ties.at(axis));
        return Op("Where", {Op("Equal", {logits, Number(0.F)}), Vector(std::move(whenZero)), positive});
    }

    // Components in one group have the same K. A single ArgMax along K keeps
    // graph size independent of the number of components in the group.
    std::string Categories(schema::ActionGroup const& group, std::string const& scores,
        std::string const& active, Names& maskChecks)
    {
        auto const count = Dimension(group.Size());
        auto const categories = Dimension(group.categories);
        auto const shape = Vector<Index>({1, count, categories});
        auto logits = Op("Reshape", {scores, shape});
        if (group.maskOffset)
        {
            auto const flags = Columns("observation", Dimension(*group.maskOffset), count * categories);
            auto const allowed = Present(Op("Reshape", {flags, shape}));
            auto const any = Op("ReduceMax", {Cast(allowed, Float)}, {{"axes", Indices{2}}, {"keepdims", Index{0}}});
            auto valid = Cast(any, Bool);
            if (!active.empty())
            {
                auto const enabled = Columns(active, Dimension(group.offset), count);
                valid = Op("Or", {Op("Not", {enabled}), valid});
            }
            maskChecks.push_back(valid);
            // A forbidden choice must lose even to the lowest finite float.
            logits = Op("Where", {allowed, Cast(logits, Double),
                Vector<double>({std::numeric_limits<double>::lowest()})});
        }
        // ArgMax keeps the first maximum, including on a tie.
        return Cast(Op("ArgMax", {logits}, {{"axis", Index{2}}, {"keepdims", Index{0}}}), Float);
    }

    // Concatenate by family, then gather in task order. One vector operation
    // handles every Gaussian axis, and likewise every Bernoulli axis.
    std::string Modes(std::string const& active, Names& maskChecks)
    {
        auto const& heads = model_.heads;
        Indices order(model_.task->actionSize, 0);
        Index column = 0;
        Names modes;
        if (!heads.gaussianAxes.empty())
        {
            modes.push_back(Head(BlockType::GaussianHead, heads.gaussianAxes.size()));
            for (auto const axis : heads.gaussianAxes) order.at(axis) = column++;
        }
        if (!heads.bernoulliAxes.empty())
        {
            modes.push_back(Bernoulli(Head(BlockType::BernoulliHead, heads.bernoulliAxes.size())));
            for (auto const axis : heads.bernoulliAxes) order.at(axis) = column++;
        }
        if (!heads.categorical.empty())
        {
            std::size_t total = 0;
            for (auto const& component : heads.categorical) total += component.categories;
            auto const logits = Head(BlockType::CategoricalHead, total);
            std::size_t offset = 0;
            for (auto const& group : model_.task->actions)
            {
                if (group.head != schema::ActionHead::Categorical) continue;
                if (group.categories < 2 || group.Size() > (total - offset) / group.categories)
                {
                    throw PolicyExportError("ONNX: wrong categorical action size for '" + group.name + "'");
                }
                auto const size = group.Size() * group.categories;
                auto const scores = size == total ? logits : Columns(logits, Dimension(offset), Dimension(size));
                modes.push_back(Categories(group, scores, active, maskChecks));
                offset += size;
            }
            if (offset != total) throw PolicyExportError("ONNX: inconsistent categorical action layout");
            for (auto const& component : heads.categorical) order.at(component.axis) = column++;
        }
        auto result = Concat(std::move(modes));
        if (!std::is_sorted(order.begin(), order.end())) result = Gather(result, std::move(order));
        if (!active.empty()) result = Op("Where", {active, result, Number(0.F)});
        return result;
    }

    // An inactive latent value is zero before the tanh, a refused command is
    // neutral (zero or the closest bound) regardless of its mapping.
    std::string Commands(std::string modes, std::vector<float>& neutral)
    {
        auto const size = model_.task->actionSize;
        std::vector<float> lower(size, std::numeric_limits<float>::lowest());
        std::vector<float> upper(size, std::numeric_limits<float>::max());
        std::vector<float> span(size, 0.F);
        bool hasBounds = false;
        bool hasTanh = false;
        for (auto const& group : model_.task->actions)
        {
            if (group.head != schema::ActionHead::Gaussian || group.mapping == schema::ActionMapping::None) continue;
            hasBounds = true;
            for (std::size_t i = 0; i < group.Size(); ++i)
            {
                auto const axis = group.offset + i;
                lower.at(axis) = detail::ClipBound(group.lowerBound);
                upper.at(axis) = detail::ClipBound(group.upperBound);
                neutral[axis] = std::clamp(0.F, lower[axis], upper[axis]);
                if (group.mapping == schema::ActionMapping::Tanh)
                {
                    span[axis] = upper[axis] - lower[axis];
                    hasTanh = true;
                }
            }
        }
        if (!hasBounds) return modes;
        auto const low = Vector(std::move(lower));
        if (hasTanh)
        {
            auto const distance = Vector(std::move(span));
            auto const fraction = Op("Mul", {Number(0.5F), Op("Add", {Op("Tanh", {modes}), Number(1.F)})});
            auto const command = Op("Add", {low, Op("Mul", {distance, fraction})});
            modes = Op("Where", {Op("Greater", {distance, Number(0.F)}), command, modes});
        }
        return Op("Max", {low, Op("Min", {modes, Vector(std::move(upper))})});
    }

    // Float32 status [1,1]: 0 = success, 1 = invalid input (including memory,
    // embedding, dynamic range or mask), 2 = nonfinite actor output. Refusals preserve memory.
    void Decisions()
    {
        Names heads;
        for (auto const& name : model_.actor->outputs) heads.push_back(signals_.at(name).values);
        auto const finite = Finite(Concat(std::move(heads)));
        Names maskChecks;
        auto const modes = Modes(Activity(), maskChecks);
        std::vector<float> neutral(model_.task->actionSize, 0.F);
        auto const commands = Commands(modes, neutral);

        auto status = Number(0.F);
        if (!maskChecks.empty()) status = Op("Where", {All(Concat(std::move(maskChecks))), status, Number(1.F)});
        status = Op("Where", {finite, status, Number(2.F)});
        status = Op("Where", {inputValid_, status, Number(1.F)});
        auto const ok = Op("Equal", {status, Number(0.F)});
        auto const action = Op("Where", {ok, commands, Vector(std::move(neutral))});
        Output("action", action, Dimension(model_.task->actionSize));
        if (!nextState_.empty())
        {
            auto const next = Op("Where", {ok, Concat(std::move(nextState_)), "memory"});
            Output("next_memory", next, stateOffset_);
        }
        Output("status", status, 1);
    }

    PolicyExportModel const& model_;
    Graph graph_;
    std::map<std::string, Signal> signals_;
    std::vector<graph::Parameter*> parameters_;
    std::string inputValid_;
    Names nextState_;
    Index stateOffset_ = 0;
};

} // namespace

Graph BuildActor(PolicyExportModel const& model)
{
    if (!model.task || !model.actor || !model.graph)
    {
        throw PolicyExportError("ONNX: a task and loaded actor are required");
    }
    return ActorWriter(model).Write();
}

} // namespace ppokit::tools::onnx
