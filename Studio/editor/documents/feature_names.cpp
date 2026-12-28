// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/editor/feature_names.cpp
 * @brief Implementation of the names of the values a block receives (ppokit/editor/feature_names.hpp).
 */
#include "ppokit/editor/feature_names.hpp"

#include <algorithm>
#include <set>

namespace ppokit::editor {
namespace {

/** @brief One value: the group it comes from, its place there and its name, if it has one. */
struct Feature final
{
    std::string group;
    std::size_t place = 0;
    std::string name;
    bool presence = false;
};

/** @brief What a block gives, as copies of values of task.json. */
struct Features final
{
    std::vector<Feature> values;
    bool set = false;
};

/** @brief The values of a group of an input layout: its columns for a set. */
std::optional<Features> OfGroup(schema::InputLayout const& layout, std::string const& name)
{
    for (schema::ObservationGroup const& group : layout.groups)
    {
        if (group.name != name) continue;
        Features features;
        features.set = group.isSet;
        for (std::size_t place = 0; place < group.features; ++place)
        {
            features.values.push_back({group.name, place,
                place < group.featureNames.size() ? group.featureNames[place] : std::string(),
                group.isSet && group.maskFeature == place});
        }
        return features;
    }
    return std::nullopt;
}

/** @brief The values an input block reads: "observation.<group>", "critic.<group>", "action" or "action.<group>". */
std::optional<Features> OfSource(schema::TaskSchema const& task, std::string const& from)
{
    std::size_t const dot = from.find('.');
    std::string const layout = from.substr(0, dot);
    std::string const name = dot == std::string::npos ? std::string() : from.substr(dot + 1);
    if (layout == "observation") return OfGroup(task.observation, name);
    if (layout == "critic" && task.critic) return OfGroup(*task.critic, name);
    if (layout != "action") return std::nullopt;
    Features features;
    for (schema::ActionGroup const& group : task.actions)
    {
        if (!name.empty() && group.name != name) continue;
        for (std::size_t place = 0; place < group.Size(); ++place)
        {
            features.values.push_back({group.name, place, group.componentNames[place], false});
        }
    }
    return features.values.empty() ? std::nullopt : std::optional(features);
}

/** @brief The wires of a block, in1 first; a single port has one. */
std::vector<EditorEdge> WiresTo(NetworkDocument const& network, std::string const& node)
{
    std::vector<EditorEdge> wires;
    std::copy_if(network.edges.begin(), network.edges.end(), std::back_inserter(wires),
        [&node](EditorEdge const& edge) { return edge.target == node; });
    // in2 before in10: a shorter port name is a smaller number.
    std::sort(wires.begin(), wires.end(), [](EditorEdge const& first, EditorEdge const& second) {
        return first.port.size() != second.port.size() ? first.port.size() < second.port.size()
                                                       : first.port < second.port;
    });
    return wires;
}

/** @brief Follows the copies of values back to task.json. */
class Tracer final
{
public:
    Tracer(NetworkDocument const& network, schema::TaskSchema const& task) : network_(network), task_(task) {}

    /** @brief What a select or a concatenation receives, its inputs one after the other. */
    std::optional<Features> Received(std::string const& node)
    {
        std::vector<EditorEdge> const wires = WiresTo(network_, node);
        if (wires.empty()) return std::nullopt;
        std::optional<Features> joined = Given(wires.front().source);
        for (std::size_t index = 1; joined && index < wires.size(); ++index)
        {
            std::optional<Features> const next = Given(wires[index].source);
            // The sets of a concat_sets are stacked: they have the same columns, named by the first.
            if (!next || next->set != joined->set || (next->set && next->values.size() != joined->values.size()))
            {
                return std::nullopt;
            }
            if (!next->set) joined->values.insert(joined->values.end(), next->values.begin(), next->values.end());
        }
        return joined;
    }

private:
    std::optional<Features> Given(std::string const& name)
    {
        auto const node = std::find_if(network_.nodes.begin(), network_.nodes.end(),
            [&name](EditorNode const& candidate) { return candidate.name == name; });
        // A drawing in progress may hold a cycle.
        if (node == network_.nodes.end() || !visiting_.insert(name).second) return std::nullopt;
        std::optional<Features> given;
        std::optional<schema::BlockType> const type = schema::BlockTypeFromName(node->type);
        if (type == schema::BlockType::Input)
        {
            auto const from = node->parameters.find("from");
            if (from != node->parameters.end() && from->is_string()) given = OfSource(task_, from->get<std::string>());
        }
        else if (type == schema::BlockType::Concat || type == schema::BlockType::ConcatSets)
        {
            given = Received(name);
            if (given && given->set != (type == schema::BlockType::ConcatSets)) given.reset();
        }
        else if (type == schema::BlockType::Select)
        {
            given = Selected(*node);
        }
        visiting_.erase(name);
        return given;
    }

    std::optional<Features> Selected(EditorNode const& node)
    {
        std::optional<Features> const received = Received(node.name);
        std::optional<std::vector<std::size_t>> const indices = SelectedIndices(node);
        if (!received || !indices) return std::nullopt;
        Features kept;
        kept.set = received->set;
        for (std::size_t const index : *indices)
        {
            if (index >= received->values.size()) return std::nullopt;
            kept.values.push_back(received->values[index]);
        }
        return kept;
    }

    NetworkDocument const& network_;
    schema::TaskSchema const& task_;
    std::set<std::string> visiting_;
};

} // namespace

std::vector<FeatureName> InputFeatureNames(GraphDocument const& document, schema::TaskSchema const& task,
    Network network, std::string const& node)
{
    std::optional<Features> const received = Tracer(document.At(network), task).Received(node);
    if (!received) return {};
    std::vector<Feature> const& values = received->values;
    if (std::all_of(values.begin(), values.end(), [](Feature const& value) { return value.name.empty(); })) return {};
    bool const oneGroup = std::all_of(values.begin(), values.end(),
        [&values](Feature const& value) { return value.group == values.front().group; });
    std::vector<FeatureName> names;
    for (Feature const& value : values)
    {
        std::string const name = value.name.empty() ? value.group + "[" + std::to_string(value.place) + "]"
            : oneGroup                              ? value.name
                                                    : value.group + "." + value.name;
        names.push_back({name, value.presence});
    }
    return names;
}

std::optional<std::vector<std::size_t>> SelectedIndices(EditorNode const& node)
{
    auto const written = node.parameters.find("indices");
    if (written == node.parameters.end() || !written->is_array()) return std::nullopt;
    std::vector<std::size_t> indices;
    for (nlohmann::ordered_json const& index : *written)
    {
        if (!index.is_number_integer() || index.get<long long>() < 0) return std::nullopt;
        indices.push_back(index.get<std::size_t>());
    }
    return indices;
}

std::vector<std::size_t> ToggledFeature(std::vector<std::size_t> indices, std::size_t feature)
{
    auto const kept = std::remove(indices.begin(), indices.end(), feature);
    if (kept == indices.end())
    {
        indices.push_back(feature);
        return indices;
    }
    indices.erase(kept, indices.end());
    return indices;
}

std::vector<std::size_t> MovedFeature(std::vector<std::size_t> indices, std::size_t from, std::size_t to)
{
    if (from >= indices.size() || to >= indices.size()) return indices;
    auto const start = indices.begin();
    auto const at = [start](std::size_t place) { return start + static_cast<std::ptrdiff_t>(place); };
    if (from < to) std::rotate(at(from), at(from) + 1, at(to) + 1);
    else std::rotate(at(to), at(from), at(from) + 1);
    return indices;
}

} // namespace ppokit::editor
