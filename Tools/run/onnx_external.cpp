// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/** @brief Match an external dense ONNX model against a project's deterministic actor. */
#include "onnx_model.hpp"

#include "ppokit/graph/graph_learner.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <string_view>
#include <utility>

namespace ppokit::tools::onnx {

namespace {

using schema::BlockType;
using graph::Activation;
using Shape = std::vector<std::int64_t>;

[[noreturn]] void Refuse(std::string const& reason)
{
    throw PolicyExportError("ONNX import: " + reason);
}

std::string DescribeShape(Shape const& shape)
{
    std::string result = "[";
    for (auto dimension : shape)
    {
        if (result.size() > 1) result += ", ";
        result += dimension == -1 ? "batch" : std::to_string(dimension);
    }
    return result + "]";
}

// The flat input must feed exactly the project's vector features, once and in task order.
// A topologically sorted list alone does not establish that the wiring is a chain.
void RequireActor(schema::TaskSchema const& task, schema::BlockNetworkSpec const& actor)
{
    if (task.maximumAgents != 1 || task.actions.empty() || actor.blocks.empty() || actor.outputs.size() != 1)
        Refuse("external models require a single agent and exactly one actor head");
    if (!task.activities.empty()) Refuse("conditional actions are not supported for external models");
    for (auto const& group : task.actions)
    {
        if (group.maskOffset) Refuse("masked actions are not supported for external models");
        if (group.mapping == schema::ActionMapping::Tanh) Refuse("external means cannot use a tanh action mapping");
    }

    auto const& groups = task.observation.groups;
    std::vector<std::string> inputs(groups.size());
    for (auto const& block : actor.blocks)
    {
        if (block.type != BlockType::Input) continue;
        auto const index = block.source.group;
        if (block.source.critic || block.source.action || index >= groups.size() || groups[index].isSet
            || !inputs[index].empty())
            Refuse("each observation must be a vector read exactly once");
        inputs[index] = block.name;
    }
    if (inputs.empty() || std::any_of(inputs.begin(), inputs.end(), [](auto const& name) { return name.empty(); }))
        Refuse("the actor must read all observation groups");

    std::string source = inputs.size() == 1 ? inputs.front() : "";
    for (auto const& block : actor.blocks)
    {
        if (block.type == BlockType::Input) continue;
        if (block.type == BlockType::Concat && source.empty())
        {
            if (block.sources != inputs) Refuse("concat must follow the observation order of task.json");
        }
        else
        {
            if (block.type != BlockType::Dense && block.type != BlockType::Mlp
                && block.type != BlockType::GaussianHead && block.type != BlockType::CategoricalHead
                && block.type != BlockType::BernoulliHead)
                Refuse("unsupported actor block '" + block.name + "' (" + schema::BlockTypeName(block.type) + ")");
            if (block.sources.size() != 1 || block.sources.front() != source)
                Refuse("the actor must be a single chain of dense or mlp blocks followed by one head");
            if (block.logStd.stateDependent) Refuse("an external mean has no state-dependent log_std");
        }
        source = block.name;
    }
    if (source != actor.outputs.front()) Refuse("the chain must end at the actor head");
}

bool GemmTransposed(Node const& node)
{
    bool transpose = false;
    std::set<std::string_view> names;
    for (auto const& attr : node.attributes)
    {
        if (!names.insert(attr.name).second) Refuse("duplicate Gemm attribute '" + attr.name + "'");
        auto const* integer = std::get_if<std::int64_t>(&attr.value);
        auto const* factor = std::get_if<float>(&attr.value);
        if (attr.name == "transB" && integer && (*integer == 0 || *integer == 1))
            transpose = *integer == 1;
        else if (attr.name == "transA" && integer && *integer == 0)
            continue;
        else if ((attr.name == "alpha" || attr.name == "beta") && factor && *factor == 1.F)
            continue;
        else
            Refuse("unsupported Gemm attribute or value '" + attr.name
                + "' (expected alpha=beta=1, transA=0, transB=0 or 1)");
    }
    return transpose;
}

std::string ActivationOp(Activation activation)
{
    switch (activation)
    {
    case Activation::Identity: return "Identity";
    case Activation::Tanh: return "Tanh";
    case Activation::Relu: return "Relu";
    case Activation::Sigmoid: return "Sigmoid";
    case Activation::Elu: return "Elu";
    case Activation::LeakyRelu: return "LeakyRelu";
    case Activation::Gelu: Refuse("Gelu is not supported for external models");
    }
    Refuse("unknown project activation");
}

/** @brief Consume every operator and tensor, without inferring connections from initializer names. */
class DenseModel final
{
public:
    DenseModel(Graph const& model, std::size_t inputs, std::size_t outputs) : model_(model)
    {
        if (model.inputs.size() != 1 || model.outputs.size() != 1)
            Refuse("expected one float32 input and one float32 output");
        auto const& input = model.inputs.front();
        auto const& output = model.outputs.front();
        if (input.shape.size() != 2 || (input.shape[0] != 1 && input.shape[0] != -1)
            || input.shape[1] != static_cast<std::int64_t>(inputs)
            || output.shape != Shape{input.shape[0], static_cast<std::int64_t>(outputs)})
            Refuse("model input and output shapes are " + DescribeShape(input.shape) + " and " + DescribeShape(output.shape)
                + ". The project expects [batch, " + std::to_string(inputs) + "] and [batch, " + std::to_string(outputs)
                + "] with batch 1 or a symbolic batch.");
        Define(input.name);
        current_ = input.name;
        for (auto const& tensor : model.initializers)
        {
            Define(tensor.name);
            constants_.emplace(tensor.name, &tensor);
        }
    }

    void Read(graph::Dense& layer)
    {
        auto const& node = Next();
        bool const gemm = node.op == "Gemm";
        if (!gemm && node.op != "MatMul") Refuse("expected Gemm or MatMul, found " + node.op);
        bool const transpose = gemm && GemmTransposed(node);
        bool const hasBiasSlot = gemm && node.inputs.size() == 3;
        Connect(node, hasBiasSlot ? 3 : 2);
        auto const width = static_cast<std::int64_t>(layer.Outputs());
        auto const features = static_cast<std::int64_t>(layer.Inputs());
        auto const& weights = Constant(node.inputs[1]);
        Shape const expected = transpose ? Shape{width, features} : Shape{features, width};
        if (weights.shape != expected)
            Refuse("weight '" + weights.name + "' has shape " + DescribeShape(weights.shape)
                + ". The project expects " + DescribeShape(expected) + ".");
        auto& target = layer.Weights().value;
        auto const& values = Floats(weights, target.size());
        // Gemm with transB=1 stores one output per row, as does PPOKit. MatMul uses columns.
        if (transpose)
        {
            std::copy(values.begin(), values.end(), target.begin());
        }
        else
        {
            for (std::size_t out = 0; out < layer.Outputs(); ++out)
            {
                for (std::size_t in = 0; in < layer.Inputs(); ++in)
                    target[out * layer.Inputs() + in] = values[in * layer.Outputs() + out];
            }
        }

        Tensor const* bias = nullptr;
        if (hasBiasSlot && !node.inputs[2].empty())
        {
            bias = &Constant(node.inputs[2]);
        }
        else if (Has("Add"))
        {
            auto const& add = Next();
            std::size_t const signal = !add.inputs.empty() && add.inputs.front() == current_ ? 0 : 1;
            Connect(add, 2, signal);
            bias = &Constant(add.inputs[1 - signal]);
        }
        auto& offsets = layer.Biases().value;
        if (bias)
        {
            if (bias->shape != Shape{width} && bias->shape != Shape{1, width})
                Refuse("bias '" + bias->name + "' has shape " + DescribeShape(bias->shape)
                    + ". The project expects " + DescribeShape({width}) + " or " + DescribeShape({1, width}) + ".");
            auto const& data = Floats(*bias, offsets.size());
            std::copy(data.begin(), data.end(), offsets.begin());
        }
        else
        {
            std::fill(offsets.begin(), offsets.end(), 0.F);
        }
        ReadActivation(layer.ActivationKind());
    }

    void Finish() const
    {
        if (cursor_ != model_.nodes.size())
            Refuse("unexpected " + model_.nodes[cursor_].op + ": expected raw means or logits");
        if (current_ != model_.outputs.front().name) Refuse("output is not the final head tensor");
        if (used_.size() != constants_.size()) Refuse("unused ONNX initializer");
    }

private:
    void Define(std::string const& name)
    {
        if (name.empty() || !names_.insert(name).second) Refuse("empty or duplicate tensor name '" + name + "'");
    }

    bool Has(std::string_view op) const
    {
        return cursor_ < model_.nodes.size() && model_.nodes[cursor_].op == op;
    }

    Node const& Next()
    {
        if (cursor_ == model_.nodes.size()) Refuse("missing layer for the project actor");
        return model_.nodes[cursor_++];
    }

    void Connect(Node const& node, std::size_t inputs, std::size_t signal = 0)
    {
        if (node.inputs.size() != inputs || node.outputs.size() != 1 || node.inputs[signal] != current_)
            Refuse("invalid connection or arity at " + node.op);
        if (node.op != "Gemm" && node.op != "LeakyRelu" && node.op != "Elu" && !node.attributes.empty())
            Refuse("unexpected attributes on " + node.op);
        Define(node.outputs[0]);
        current_ = node.outputs[0];
    }

    void ReadActivation(Activation activation)
    {
        std::string const op = ActivationOp(activation);
        if (activation == Activation::Identity && !Has(op)) return;
        if (!Has(op)) Refuse("expected " + op + " after the affine layer");
        auto const& node = Next();
        Connect(node, 1);
        if (!node.attributes.empty())
        {
            auto const& attr = node.attributes.front();
            auto const* alpha = std::get_if<float>(&attr.value);
            float const expected = activation == Activation::LeakyRelu ? graph::LeakyReluSlope : 1.F;
            if (node.attributes.size() != 1 || attr.name != "alpha" || !alpha || *alpha != expected)
                Refuse("unsupported " + op + " alpha");
        }
    }

    Tensor const& Constant(std::string const& name)
    {
        auto const found = constants_.find(name);
        if (found == constants_.end()) Refuse("expected a constant initializer '" + name + "'");
        used_.insert(name);
        return *found->second;
    }

    static std::vector<float> const& Floats(Tensor const& tensor, std::size_t count)
    {
        auto const* data = std::get_if<std::vector<float>>(&tensor.data);
        if (!data || data->size() != count) Refuse("expected float32 data matching the shape of '" + tensor.name + "'");
        if (!std::all_of(data->begin(), data->end(), [](float x) { return std::isfinite(x); }))
            Refuse("non-finite value in '" + tensor.name + "'");
        return *data;
    }

    Graph const& model_;
    std::size_t cursor_ = 0;
    std::string_view current_;
    std::set<std::string_view> names_, used_;
    std::map<std::string_view, Tensor const*> constants_;
};

} // namespace

std::string ImportExternal(Graph const& model, PolicyExportSetup const& setup, std::filesystem::path const& destination)
{
    if (!setup.task || !setup.graphs) Refuse("a project task and networks are required");
    auto const& task = *setup.task;
    auto const& actor = setup.graphs->actor;
    RequireActor(task, actor);
    auto layout = schema::MakePolicyLayout(*setup.graphs, task);
    if (layout.observationNormalization.Enabled()) Refuse("external actors require raw observations without normalization");
    DenseModel reader(model, task.observation.size, actor.blocks.back().output.width);

    // All changes are local to this fresh learner until the complete model matches.
    graph::GraphLearnerCore learner(schema::BuildGraph(actor), schema::BuildGraph(setup.graphs->critic),
        std::move(layout), core::InferenceSettings(setup.settings), task.observation.size, task.actionSize);
    auto& network = learner.Actor();
    for (auto const& block : actor.blocks)
    {
        if (block.type == BlockType::Input || block.type == BlockType::Concat) continue;
        auto& node = network.At(network.Find(block.name));
        if (block.type == BlockType::Mlp)
        {
            for (auto& layer : dynamic_cast<graph::MlpNode&>(node).Layers()) reader.Read(layer);
        }
        else if (block.type == BlockType::Dense)
            reader.Read(dynamic_cast<graph::DenseNode&>(node).Layer());
        else
            reader.Read(dynamic_cast<graph::HeadNode&>(node).Layer());
    }
    reader.Finish();
    std::string const report = actor.blocks.back().type == BlockType::GaussianHead
        ? "Imported gaussian means before any task clipping, with the project's initial_log_std."
        : "Imported " + std::string(schema::ActionHeadName(task.actions.front().head)) + " logits in task order.";
    learner.SavePolicy(destination, schema::ArtifactIdentityOf(task, *setup.graphs));
    return report;
}

} // namespace ppokit::tools::onnx
