// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once

#include "ppokit/tools/policy_export.hpp"

#include <cstdint>
#include <filesystem>
#include <string>
#include <variant>
#include <vector>

namespace ppokit::tools::onnx {

// Internal, intentionally smaller than ONNX. The reader accepts only the external
// dense profile. For Studio snapshots we regenerate and compare the entire graph.
struct Attribute final
{
    std::string name;
    std::variant<std::int64_t, float, std::vector<std::int64_t>, std::string> value;
};

struct Node final
{
    std::string op;
    std::vector<std::string> inputs, outputs;
    std::vector<Attribute> attributes;
};

struct Tensor final
{
    std::string name;
    std::vector<std::int64_t> shape;
    std::variant<std::vector<float>, std::vector<std::int64_t>, std::vector<double>> data;
};

struct Value final
{
    std::string name;
    std::vector<std::int64_t> shape; // float32, -1 for a symbolic batch on import
};

struct Graph final
{
    std::vector<Node> nodes;
    std::vector<Tensor> initializers;
    std::vector<Value> inputs, outputs;
};

Graph BuildActor(PolicyExportModel const& model);

std::string ImportExternal(Graph const& graph, PolicyExportSetup const& setup,
    std::filesystem::path const& destination);

} // namespace ppokit::tools::onnx
