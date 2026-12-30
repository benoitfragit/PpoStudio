// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "onnx_codec.hpp"

#include "ppokit/artifacts/sha256.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstring>
#include <set>
#include <stdexcept>

namespace ppokit::tools::onnx {
namespace {

using Bytes = std::string_view;

void Require(bool condition, char const* message)
{
    if (!condition) throw std::runtime_error(std::string("ONNX import: ") + message);
}

// Decode the protobuf subset used below. Bound lengths before converting to
// size_t (Win32), keep slices into the input and never follow external_data.
Bytes Take(Bytes& source, std::uint64_t size)
{
    Require(size <= source.size(), "truncated message.");
    auto const result = source.substr(0, static_cast<std::size_t>(size));
    source.remove_prefix(result.size());
    return result;
}

std::uint64_t Varint(Bytes& source)
{
    std::uint64_t value = 0;
    for (unsigned shift = 0; shift < 64; shift += 7)
    {
        auto const byte = static_cast<unsigned char>(Take(source, 1).front());
        Require(shift != 63 || byte <= 1, "integer overflow.");
        value |= std::uint64_t(byte & 127U) << shift;
        if (byte < 128) return value;
    }
    throw std::runtime_error("ONNX import: invalid integer.");
}

float Float(Bytes data)
{
    std::uint32_t bits = 0;
    for (unsigned i = 0; i < 4; ++i)
        bits |= std::uint32_t(static_cast<unsigned char>(data[i])) << (8 * i);
    float number;
    static_assert(sizeof(number) == sizeof(bits));
    std::memcpy(&number, &bits, sizeof(number));
    Require(std::isfinite(number), "non-finite weight or attribute.");
    return number;
}

struct Field final
{
    unsigned number, wire;
    std::uint64_t integer = 0;
    Bytes data;

    Bytes String() const
    {
        Require(wire == 2, "expected a length-delimited field.");
        return data;
    }

    std::string Name() const
    {
        auto const name = String();
        Require(!name.empty() && name.size() <= 4096 && name.find('\0') == Bytes::npos, "invalid or missing name.");
        return std::string(name);
    }

    std::uint64_t Integer() const
    {
        Require(wire == 0, "expected an integer.");
        return integer;
    }
};

class Message final
{
public:
    // Repeated fields are explicit. Reject duplicate singular fields instead
    // of interpreting a different value from the one a runtime would use.
    Message(Bytes bytes, std::initializer_list<unsigned> allowed, std::initializer_list<unsigned> repeated = {})
    {
        std::uint64_t seen = 0;
        while (!bytes.empty())
        {
            auto const key = Varint(bytes);
            Require((key >> 3) < 64 && fields_.size() < 65536, "unsupported field or too many fields.");
            Field field{static_cast<unsigned>(key >> 3), static_cast<unsigned>(key & 7U), 0, {}};
            Require(std::find(allowed.begin(), allowed.end(), field.number) != allowed.end(),
                "unexpected field. Use a standard, self-contained dense graph without custom operators.");
            auto const bit = std::uint64_t{1} << field.number;
            Require(!(seen & bit) || std::find(repeated.begin(), repeated.end(), field.number) != repeated.end(),
                "duplicate field.");
            seen |= bit;
            switch (field.wire)
            {
            case 0: field.integer = Varint(bytes); break;
            case 2: field.data = Take(bytes, Varint(bytes)); break;
            case 5: field.data = Take(bytes, 4); break;
            default: throw std::runtime_error("ONNX import: unsupported wire type.");
            }
            fields_.push_back(field);
        }
    }

    Field const* Find(unsigned number) const
    {
        for (auto const& field : fields_) if (field.number == number) return &field;
        return nullptr;
    }

    Field const& Get(unsigned number) const
    {
        auto const* field = Find(number);
        Require(field != nullptr, "missing required field.");
        return *field;
    }

    auto begin() const { return fields_.begin(); }
    auto end() const { return fields_.end(); }

private:
    std::vector<Field> fields_;
};

Value ReadValue(Bytes bytes)
{
    Message const info(bytes, {1, 2, 3, 4}, {4});
    Message const type(info.Get(2).String(), {1, 6});
    Message const tensor(type.Get(1).String(), {1, 2});
    Require(tensor.Get(1).Integer() == 1, "model inputs and outputs must be float32.");
    Message const shape(tensor.Get(2).String(), {1}, {1});
    Value result{info.Get(1).Name(), {}};
    for (auto const& field : shape)
    {
        Message const dimension(field.String(), {1, 2, 3});
        Require(result.shape.size() < 2 && !(dimension.Find(1) && dimension.Find(2)),
            "expected [batch, features].");
        if (auto const* size = dimension.Find(1))
        {
            auto const n = size->Integer();
            Require(n > 0 && n <= MaximumFileBytes, "invalid dimension.");
            result.shape.push_back(static_cast<std::int64_t>(n));
        }
        else
        {
            Require(result.shape.empty(), "only the batch dimension may be symbolic.");
            if (auto const* symbol = dimension.Find(2)) (void)symbol->Name();
            result.shape.push_back(-1);
        }
    }
    return result;
}

Attribute ReadAttribute(Bytes bytes)
{
    Message const message(bytes, {1, 2, 3, 13, 20});
    auto const type = message.Get(20).Integer();
    auto const name = message.Get(1).Name();
    if (type == 1 && !message.Find(3) && message.Get(2).wire == 5)
        return {name, Float(message.Get(2).data)};
    Require(type == 2 && !message.Find(2), "expected an integer or float attribute.");
    auto const value = message.Get(3).Integer();
    Require(value <= INT64_MAX, "unsupported integer attribute.");
    return {name, static_cast<std::int64_t>(value)};
}

Node ReadNode(Bytes bytes, Bytes output)
{
    Message const message(bytes, {1, 2, 3, 4, 5, 6, 7, 8, 9}, {1, 2, 5, 9});
    Node node;
    node.op = message.Get(4).Name();
    // Attribute types and values (e.g. Softmax axis=-1) depend on the operator.
    // Diagnose the operator first, regardless of protobuf field order.
    if ((message.Find(7) && !message.Get(7).String().empty())
        || (message.Find(8) && !message.Get(8).String().empty()))
        throw std::runtime_error("ONNX import: unsupported custom operator " + node.op + ".");
    if (node.op == "Softmax" && message.Find(2) && message.Get(2).String() == output)
        throw std::runtime_error("ONNX import: the model ends with Softmax. Export raw logits before Softmax.");
    static constexpr std::array<Bytes, 9> supported{
        "Gemm", "MatMul", "Add", "Identity", "Tanh", "Relu", "Elu", "LeakyRelu", "Sigmoid"};
    if (std::find(supported.begin(), supported.end(), node.op) == supported.end())
        throw std::runtime_error("ONNX import: unsupported operator " + node.op + ". Export a dense actor.");
    std::set<std::string> attributes;
    for (auto const& field : message)
    {
        switch (field.number)
        {
        case 1:
            Require(node.inputs.size() < 3, "too many inputs for a dense operator.");
            // Since Gemm-11, C can be omitted or written as an empty third input.
            if (node.op == "Gemm" && node.inputs.size() == 2 && field.String().empty())
                node.inputs.emplace_back();
            else node.inputs.push_back(field.Name());
            break;
        case 2:
            Require(node.outputs.empty(), "expected one output per dense operator.");
            node.outputs.push_back(field.Name());
            break;
        case 5:
            Require(node.attributes.size() < 4, "too many attributes for a dense operator.");
            node.attributes.push_back(ReadAttribute(field.String()));
            Require(attributes.insert(node.attributes.back().name).second, "duplicate attribute.");
            break;
        }
    }
    return node;
}

Tensor ReadTensor(Bytes bytes)
{
    Message const tensor(bytes, {1, 2, 4, 8, 9, 12, 13, 14, 16}, {1, 4, 13, 16});
    Require(!tensor.Find(13) && (!tensor.Find(14) || tensor.Get(14).Integer() == 0),
        "weights are stored in a separate file. In PyTorch, export with external_data=False.");
    Require(tensor.Get(2).Integer() == 1, "dense weights must be float32.");
    Require((tensor.Find(9) != nullptr) != (tensor.Find(4) != nullptr), "missing or conflicting weight data.");
    Tensor result;
    result.name = tensor.Get(8).Name();
    std::size_t count = 1;
    auto dimension = [&](std::uint64_t n) {
        Require(result.shape.size() < 2 && n != 0 && n <= MaximumFileBytes / sizeof(float) / count,
            "invalid dense tensor shape.");
        result.shape.push_back(static_cast<std::int64_t>(n));
        count *= static_cast<std::size_t>(n);
    };
    for (auto const& field : tensor)
    {
        if (field.number != 1) continue;
        if (field.wire == 0) dimension(field.integer);
        else
        {
            auto packed = field.String();
            while (!packed.empty()) dimension(Varint(packed));
        }
    }
    auto& values = std::get<std::vector<float>>(result.data);
    for (auto const& field : tensor)
    {
        if (field.number != 4 && field.number != 9) continue;
        auto data = field.number == 4 && field.wire == 5 ? field.data : field.String();
        Require(data.size() % 4 == 0 && data.size() / 4 <= count - values.size(), "invalid tensor length.");
        // Allocate only for the bytes actually present, never for a declared shape.
        if (values.empty()) values.reserve(data.size() / 4);
        while (!data.empty()) values.push_back(Float(Take(data, 4)));
    }
    Require(values.size() == count, "tensor length does not match its shape.");
    return result;
}

} // namespace

Model ReadModel(std::string_view bytes)
{
    Require(bytes.size() <= MaximumFileBytes, "file exceeds 128 MiB.");
    Message const model(bytes, {1, 2, 3, 4, 5, 6, 7, 8, 14}, {14});
    auto const ir = model.Get(1).Integer();
    Message const opset(model.Get(8).String(), {1, 2});
    auto const version = opset.Get(2).Integer();
    Require(!opset.Find(1) || opset.Get(1).String().empty(), "use the standard ONNX operator domain.");
    Model result{};
    result.graph = model.Get(7).String();
    std::set<Bytes> keys;
    Bytes digest, graphDigest;
    bool studio = model.Find(2) && model.Get(2).String() == "PPOStudio";
    for (auto const& field : model)
    {
        if (field.number != 14) continue;
        Message const property(field.String(), {1, 2});
        auto const key = property.Get(1).String();
        Require(keys.insert(key).second, "duplicate metadata key.");
        if (key.substr(0, 7) != "ppokit.") continue;
        studio = true;
        if (key == "ppokit.policy.v1") result.policy = property.Get(2).String();
        else if (key == "ppokit.policy.sha256") digest = property.Get(2).String();
        else if (key == GraphDigestKey) graphDigest = property.Get(2).String();
        else if (key == ObservationKey) result.observations = property.Get(2).String();
        else if (key == ActionKey) result.actions = property.Get(2).String();
        else if (key == GeneratorKey)
        {
            auto const value = property.Get(2).String();
            auto const end = value.data() + value.size();
            auto const parsed = std::from_chars(value.data(), end, result.generator);
            Require(!value.empty() && value.front() != '0' && parsed.ec == std::errc{} && parsed.ptr == end,
                "invalid PPOStudio graph generator version.");
        }
        else throw std::runtime_error("ONNX import: unsupported PPOStudio metadata version.");
    }
    if (studio)
    {
        Require(ir == 8 && version == 17, "unexpected PPOStudio ONNX version.");
        Require(!result.policy.empty() && artifacts::Sha256Hex(result.policy) == digest,
            "missing or damaged PPOStudio policy. Export the original file again.");
        if (result.generator || keys.count(GraphDigestKey) || keys.count(ObservationKey) || keys.count(ActionKey))
        {
            Require(result.generator && !result.observations.empty() && !result.actions.empty(),
                "incomplete PPOStudio metadata. Import the original export.");
            Require(!result.graph.empty() && artifacts::Sha256Hex(result.graph) == graphDigest,
                "missing or damaged PPOStudio graph. Import the original export.");
        }
    }
    else
    {
        Require(ir >= 4 && ir <= 14 && version >= 11 && version <= 29,
            "use an external dense ONNX model with IR 4-14 and opset 11-29.");
    }
    return result;
}

Graph ReadExternalGraph(std::string_view bytes)
{
    Message const graph(bytes, {1, 2, 5, 10, 11, 12, 13, 16}, {1, 5, 11, 12, 13, 16});
    auto const count = [&](unsigned number) {
        return std::count_if(graph.begin(), graph.end(), [number](Field const& field) { return field.number == number; });
    };
    Require(count(12) == 1, "expected one output tensor. Export only the actor with raw means or logits.");
    Require(count(11) == 1, "expected one input tensor with all observations in task order.");
    (void)graph.Get(2).Name();
    Graph result;
    result.inputs.push_back(ReadValue(graph.Get(11).String()));
    result.outputs.push_back(ReadValue(graph.Get(12).String()));
    for (auto const& field : graph)
    {
        if (field.number == 1) result.nodes.push_back(ReadNode(field.String(), result.outputs.front().name));
        if (field.number == 5) result.initializers.push_back(ReadTensor(field.String()));
    }
    return result;
}

} // namespace ppokit::tools::onnx
