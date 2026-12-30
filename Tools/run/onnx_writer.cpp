// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "onnx_codec.hpp"
#include "policy_export_companions.hpp"

#include "ppokit/artifacts/sha256.hpp"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace ppokit::tools::onnx {
namespace {

// Field numbers and wire types from onnx/onnx.proto (ModelProto IR 8).
// Only these messages are emitted. No protobuf runtime in the editor or CLI.
class Message final
{
public:
    void Integer(unsigned field, std::uint64_t value)
    {
        Varint(field << 3);
        Varint(value);
    }

    void Bytes(unsigned field, std::string_view value)
    {
        Varint((field << 3) | 2U);
        Varint(value.size());
        CheckSpace(value.size());
        bytes_.append(value);
    }

    void Float(unsigned field, float value)
    {
        Varint((field << 3) | 5U);
        AppendNumber(value);
    }

    template<class Number>
    void Array(unsigned field, std::vector<Number> const& values)
    {
        if (values.size() > MaximumFileBytes / sizeof(Number)) TooLarge();
        Varint((field << 3) | 2U);
        Varint(values.size() * sizeof(Number));
        CheckSpace(values.size() * sizeof(Number));
        for (auto number : values) AppendNumber(number);
    }

    std::string Take() { return std::move(bytes_); }

private:
    [[noreturn]] static void TooLarge()
    {
        throw std::runtime_error("ONNX export exceeds 128 MiB. Choose a smaller policy.");
    }

    void CheckSpace(std::size_t size) const
    {
        if (bytes_.size() > MaximumFileBytes || size > MaximumFileBytes - bytes_.size()) TooLarge();
    }

    void Varint(std::uint64_t n)
    {
        while (n >= 128)
        {
            bytes_.push_back(static_cast<char>((n & 127U) | 128U));
            n >>= 7;
        }
        bytes_.push_back(static_cast<char>(n));
    }

    template<class Number>
    void AppendNumber(Number value)
    {
        if constexpr (std::is_floating_point_v<Number>)
            if (!std::isfinite(value)) throw std::runtime_error("ONNX export: non-finite tensor or attribute.");
        using Bits = std::conditional_t<sizeof(Number) == 4, std::uint32_t, std::uint64_t>;
        Bits bits{};
        static_assert(sizeof(bits) == sizeof(value));
        std::memcpy(&bits, &value, sizeof(value));
        for (std::size_t i = 0; i < sizeof(value); ++i)
        {
            bytes_.push_back(static_cast<char>(bits & 255U));
            bits >>= 8;
        }
    }

    std::string bytes_;
};

std::string Encode(Value const& value)
{
    Message shape, tensor, type, info;
    for (auto size : value.shape)
    {
        Message dim;
        dim.Integer(1, static_cast<std::uint64_t>(size));
        shape.Bytes(1, dim.Take());
    }
    tensor.Integer(1, 1); // FLOAT
    tensor.Bytes(2, shape.Take());
    type.Bytes(1, tensor.Take());
    info.Bytes(1, value.name);
    info.Bytes(2, type.Take());
    return info.Take();
}

std::string Encode(Attribute const& attribute)
{
    Message message;
    message.Bytes(1, attribute.name);
    auto const& value = attribute.value;
    if (auto number = std::get_if<float>(&value))
    {
        message.Float(2, *number);
        message.Integer(20, 1); // FLOAT
    }
    else if (auto integer = std::get_if<std::int64_t>(&value))
    {
        message.Integer(3, static_cast<std::uint64_t>(*integer));
        message.Integer(20, 2); // INT
    }
    else if (auto text = std::get_if<std::string>(&value))
    {
        message.Bytes(4, *text);
        message.Integer(20, 3); // STRING
    }
    else
    {
        for (auto n : std::get<std::vector<std::int64_t>>(value)) message.Integer(8, static_cast<std::uint64_t>(n));
        message.Integer(20, 7); // INTS
    }
    return message.Take();
}

std::string Encode(Node const& node)
{
    Message message;
    for (auto const& input : node.inputs) message.Bytes(1, input);
    for (auto const& output : node.outputs) message.Bytes(2, output);
    message.Bytes(4, node.op);
    for (auto const& attribute : node.attributes) message.Bytes(5, Encode(attribute));
    return message.Take();
}

std::string Encode(Tensor const& tensor)
{
    Message message;
    std::size_t count = 1;
    for (auto size : tensor.shape)
    {
        if (size <= 0 || static_cast<std::uint64_t>(size) > MaximumFileBytes / count)
            throw std::runtime_error("ONNX export: invalid shape for " + tensor.name);
        count *= static_cast<std::size_t>(size);
        message.Integer(1, static_cast<std::uint64_t>(size));
    }
    std::visit([&](auto const& values) {
        using Number = typename std::decay_t<decltype(values)>::value_type;
        if (count != values.size()) throw std::runtime_error("ONNX export: wrong tensor size for " + tensor.name);
        if constexpr (std::is_same_v<Number, float>) message.Integer(2, 1);
        else if constexpr (std::is_same_v<Number, double>) message.Integer(2, 11);
        else message.Integer(2, 7); // INT64
        message.Bytes(8, tensor.name);
        message.Array(9, values); // raw_data, little endian
    }, tensor.data);
    return message.Take();
}

std::string Property(std::string_view key, std::string_view value)
{
    Message property;
    property.Bytes(1, key);
    property.Bytes(2, value);
    return property.Take();
}

// Encode one column at a time. A large anonymous observation group must
// hit the file limit without first allocating a JSON tree for every column.
void AppendColumn(std::string& array, nlohmann::json const& column)
{
    auto const text = column.dump();
    if (array.size() > 1) array += ',';
    if (array.size() >= MaximumFileBytes || text.size() >= MaximumFileBytes - array.size())
        throw PolicyExportError("ONNX export exceeds 128 MiB. Choose a smaller policy.");
    array += text;
}

} // namespace

// The v1 column descriptions are canonical JSON, independent of graph
// generation. Keep their order, spelling and numeric representation stable.
std::string ObservationMetadata(schema::TaskSchema const& task)
{
    std::string names = "[";
    for (auto const& group : task.observation.groups)
    {
        for (std::size_t entity = 0; entity < group.capacity; ++entity)
        {
            std::string prefix = group.name;
            if (group.isSet) prefix += "[" + std::to_string(entity) + "]";
            for (std::size_t i = 0; i < group.features; ++i)
            {
                auto const name = i < group.featureNames.size() ? group.featureNames[i] : "feature " + std::to_string(i);
                AppendColumn(names, prefix + "." + name);
            }
        }
    }
    names += ']';
    return names;
}

std::string ActionMetadata(schema::TaskSchema const& task)
{
    std::string actions = "[";
    for (auto const& group : task.actions)
    {
        nlohmann::json column{{"head", schema::ActionHeadName(group.head)}};
        if (group.head == schema::ActionHead::Categorical) column["range"] = {0, group.categories - 1};
        else if (group.head == schema::ActionHead::Bernoulli) column["range"] = {0, 1};
        else if (group.mapping != schema::ActionMapping::None)
            column["range"] = {detail::ClipBound(group.lowerBound), detail::ClipBound(group.upperBound)};
        for (auto const& name : group.componentNames)
        {
            column["name"] = group.name + "." + name;
            AppendColumn(actions, column);
        }
    }
    actions += ']';
    return actions;
}

std::string EncodeGraph(Graph const& graph)
{
    Message message;
    for (auto const& node : graph.nodes) message.Bytes(1, Encode(node));
    message.Bytes(2, "PPOStudio actor");
    for (auto const& tensor : graph.initializers) message.Bytes(5, Encode(tensor));
    for (auto const& input : graph.inputs) message.Bytes(11, Encode(input));
    for (auto const& output : graph.outputs) message.Bytes(12, Encode(output));
    return message.Take();
}

std::string EncodeModel(std::string_view graph, std::string_view policy, schema::TaskSchema const& task)
{
    Message model, opset;
    model.Integer(1, 8);
    model.Bytes(2, "PPOStudio");
    model.Bytes(7, graph);
    opset.Integer(2, 17);
    model.Bytes(8, opset.Take());
    // Existing .ppokit policies are UTF-8 text. Preserve even the original line
    // endings, authoring time, running statistics and unused distribution weights.
    model.Bytes(14, Property("ppokit.policy.v1", policy));
    model.Bytes(14, Property("ppokit.policy.sha256", artifacts::Sha256Hex(policy)));
    model.Bytes(14, Property(GeneratorKey, std::to_string(GraphGenerator)));
    model.Bytes(14, Property(GraphDigestKey, artifacts::Sha256Hex(graph)));
    model.Bytes(14, Property(ObservationKey, ObservationMetadata(task)));
    model.Bytes(14, Property(ActionKey, ActionMetadata(task)));
    return model.Take();
}

} // namespace ppokit::tools::onnx
