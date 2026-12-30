// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once

#include "onnx_model.hpp"

#include <string_view>

namespace ppokit::tools::onnx {

// Limit the working set on 32-bit hosts, including the embedded text policy.
constexpr std::size_t MaximumFileBytes = 128U * 1024U * 1024U;

// Bump whenever BuildActor or EncodeGraph changes the serialized GraphProto
// for an existing policy. Independent of the application and ONNX opset versions.
constexpr std::uint32_t GraphGenerator = 1;
constexpr std::string_view GeneratorKey = "ppokit.graph.generator";
constexpr std::string_view GraphDigestKey = "ppokit.graph.sha256";
constexpr std::string_view ObservationKey = "ppokit.observation.v1";
constexpr std::string_view ActionKey = "ppokit.action.v1";

struct Model final
{
    // Views into the original ONNX file. A missing policy denotes a third-party graph.
    std::string_view graph;
    std::string_view policy;
    std::uint32_t generator = 0; // Pre-release exports had only the policy and its digest.
    std::string_view observations;
    std::string_view actions;
};

std::string EncodeGraph(Graph const& graph);
std::string ObservationMetadata(schema::TaskSchema const& task);
std::string ActionMetadata(schema::TaskSchema const& task);
std::string EncodeModel(std::string_view graph, std::string_view policy, schema::TaskSchema const& task);
Model ReadModel(std::string_view bytes);
Graph ReadExternalGraph(std::string_view bytes);

} // namespace ppokit::tools::onnx
