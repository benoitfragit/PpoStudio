// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once

#include "onnx_model.hpp"

#include <string_view>

namespace ppokit::tools::onnx {

// Limit the working set on 32-bit hosts, including the embedded text policy.
constexpr std::size_t MaximumFileBytes = 128U * 1024U * 1024U;

struct Model final
{
    // Views into the original ONNX file. A missing policy denotes a third-party graph.
    std::string_view graph;
    std::string_view policy;
};

std::string EncodeGraph(Graph const& graph);
std::string EncodeModel(std::string_view graph, std::string_view policy);
Model ReadModel(std::string_view bytes);
Graph ReadExternalGraph(std::string_view bytes);

} // namespace ppokit::tools::onnx
