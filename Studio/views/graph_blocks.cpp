// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief What the parts of the network editor read of a block (documented in the header).
 */
#include "graph_blocks.hpp"

#include "studio_theme.hpp"

#include <algorithm>
#include <optional>
#include <utility>

namespace ppokit::studio {

using editor::Network;

namespace {

bool IsHead(schema::BlockType type) noexcept
{
    return type == schema::BlockType::GaussianHead || type == schema::BlockType::BernoulliHead
        || type == schema::BlockType::CategoricalHead || type == schema::BlockType::Value;
}

} // namespace

int NetworkIndex(Network network) noexcept
{
    return static_cast<int>(network);
}

editor::EditorNode const* FindNode(editor::GraphDocument const& document, Network network, std::string const& name)
{
    std::vector<editor::EditorNode> const& nodes = document.At(network).nodes;
    auto const found = std::find_if(nodes.begin(), nodes.end(),
        [&name](editor::EditorNode const& node) { return node.name == name; });
    return found == nodes.end() ? nullptr : &*found;
}

bool FlagParameter(editor::EditorNode const& node, char const* key)
{
    auto const found = node.parameters.find(key);
    return found != node.parameters.end() && found->is_boolean() && found->get<bool>();
}

bool HasOutputPin(Network network, editor::BlockInfo const* info) noexcept
{
    if (network == Network::Observers)
    {
        return info != nullptr && info->type == schema::BlockType::Input;
    }
    return info == nullptr || !IsHead(info->type);
}

bool IsDynamicRange(editor::EditorNode const& node)
{
    return node.type == schema::BlockTypeName(schema::BlockType::DynamicRange);
}

std::string RangeModeOf(editor::EditorNode const& node)
{
    auto const found = node.parameters.find("mode");
    if (found == node.parameters.end()) return "relative";
    return found->is_string() ? found->get<std::string>() : found->dump();
}

std::string RangeModeLabel(editor::EditorNode const& node)
{
    std::string const mode = RangeModeOf(node);
    if (mode == "relative") return RelativeRangeLabel;
    if (mode == "centered") return CenteredRangeLabel;
    return mode == "margins" ? MarginsRangeLabel : mode;
}

std::string PortLabel(editor::EditorNode const& node, std::string const& port)
{
    if (!IsDynamicRange(node)) return port;
    if (port == "value") return "Value";
    if (port == "minimum") return "Minimum";
    return port == "maximum" ? "Maximum" : port;
}

std::string StoredPort(std::string const& port)
{
    return port == "in" ? std::string() : port;
}

std::size_t PortNumber(std::string const& port)
{
    bool const numbered = port.size() > 2 && port.size() <= 8 && port.rfind("in", 0) == 0
        && port.find_first_not_of("0123456789", 2) == std::string::npos;
    return numbered ? std::stoul(port.substr(2)) : 0;
}

std::vector<std::string> InputPortsOf(GraphEdits const& edits, editor::EditorNode const& node)
{
    std::optional<schema::BlockType> const type = schema::BlockTypeFromName(node.type);
    if (!type)
    {
        component::ComponentRef const* const component = edits.FindComponent(node.type);
        return component != nullptr ? schema::ComponentInputPorts(*component->manifest) : std::vector<std::string>{};
    }
    if (!schema::HasNumberedPorts(*type))
    {
        bool const separateKeys = FlagParameter(node, "keys");
        return schema::BlockInputPorts(*type, 0, separateKeys);
    }
    // Every wired port (even with gaps, which the validation reports), and one free port so that a
    // new input can be dropped on it: at its own row, or the wires under the hand would not be the ones seen.
    std::vector<std::pair<std::size_t, std::string>> wired;
    for (editor::EditorEdge const& edge : edits.Document().At(edits.ShownNetwork()).edges)
    {
        std::size_t const number = edge.target == node.name ? PortNumber(edge.port) : 0;
        if (number != 0)
        {
            wired.emplace_back(number, edge.port);
        }
    }
    std::string const free = edits.Document().NextNumberedPort(edits.ShownNetwork(), node.name);
    wired.emplace_back(PortNumber(free), free);
    std::sort(wired.begin(), wired.end());
    std::vector<std::string> ports;
    for (auto const& [number, port] : wired)
    {
        ports.push_back(port);
    }
    return ports;
}

std::string ShapeText(editor::Validation const& validation, Network network, std::string const& node)
{
    if (network == Network::Observers)
    {
        return {};
    }
    auto const& shapes = network == Network::Actor ? validation.actorShapes : validation.criticShapes;
    auto const shape = shapes.find(node);
    return shape == shapes.end() ? std::string() : graph::Describe(shape->second);
}

std::string OutputText(editor::Validation const& validation, Network network, editor::EditorNode const& node)
{
    std::string const shape = ShapeText(validation, network, node.name);
    if (!shape.empty() || !IsDynamicRange(node)) return shape;
    std::string const mode = RangeModeOf(node);
    if (mode == "margins") return graph::Describe(graph::Shape::Vector(2));
    return mode == "relative" || mode == "centered" ? graph::Describe(graph::Shape::Vector(1)) : std::string();
}

std::string LayoutText(editor::Validation const& validation, Network network, std::string const& node)
{
    if (network == Network::Observers)
    {
        return {};
    }
    auto const& layouts = network == Network::Actor ? validation.actorLayouts : validation.criticLayouts;
    auto const layout = layouts.find(node);
    return layout == layouts.end() ? std::string() : layout->second;
}

ImVec4 FaultText() noexcept
{
    return HealthColor(editor::Health::Watch);
}

} // namespace ppokit::studio
