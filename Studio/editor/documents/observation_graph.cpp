// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/editor/observation_graph.cpp
 * @brief Implementation of the drawing of compute.json (ppokit/editor/observation_graph.hpp).
 */
#include "ppokit/editor/observation_graph.hpp"

#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/editor/feature_names.hpp"
#include "ppokit/editor/file_texts.hpp"

#include <algorithm>
#include <cmath>
#include <locale>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace ppokit::editor {
namespace {

using Json = nlohmann::ordered_json;
using schema::ComputeType;

constexpr char GroupPrefix[] = "observation.";
constexpr char RewardPrefix[] = "reward.";
constexpr char CommandPrefix[] = "command.";
constexpr std::string_view SignalPrefix = "signal.";

std::vector<ComputeInfo> MakeCatalog()
{
    return {
        {ComputeType::Policy, "Models", "Frozen policy",
            "Wire each input group in its original order. The model stays fixed. Wire its outputs to a group or pick values with Select.",
            Json::object()},
        {ComputeType::Concat, "Combine", "Concat", "Joins values end to end, in port order in1, in2...", Json::object()},
        {ComputeType::Select, "Combine", "Select", "Keeps some values of its input, in the order you choose.",
            Json{{"indices", Json::array({0})}}},
        {ComputeType::Range, "Scale", "Range",
            "Brings a value between its bounds to -1..1: -1 at the minimum, 1 at the maximum. Beyond the bounds it goes on "
            "in a straight line: follow it with a Soft limit or a Clamp.",
            Json{{"minimum", 0}, {"maximum", 1}}},
        {ComputeType::SoftSaturate, "Scale", "Soft limit",
            "Leaves a value between -1 and 1 as it is, then bends it towards -2 and 2: a network never sees a huge number, and "
            "still tells large from very large.",
            Json::object()},
        {ComputeType::HyperbolicTangent, "Scale", "Tanh", "Bends any value into -1..1.", Json::object()},
        {ComputeType::Clamp, "Scale", "Clamp", "Cuts a value at its bounds.", Json{{"minimum", -1}, {"maximum", 1}}},
        {ComputeType::Add, "Math", "Add", "a + b.", Json::object()},
        {ComputeType::Subtract, "Math", "Subtract", "a - b. Of a goal and a state: what is left to do.", Json::object()},
        {ComputeType::Multiply, "Math", "Multiply", "a x b.", Json::object()},
        {ComputeType::Divide, "Math", "Divide", "a / b. By a constant: one unit is then that much.", Json::object()},
        {ComputeType::Minimum, "Math", "Smaller", "The smaller of a and b.", Json::object()},
        {ComputeType::Maximum, "Math", "Larger", "The larger of a and b.", Json::object()},
        {ComputeType::Absolute, "Math", "Absolute value", "How far from zero, without the sign.", Json::object()},
        {ComputeType::SquareRoot, "Math", "Square root", "Of a value that is never negative: put a Larger with 0 before it.", Json::object()},
        {ComputeType::Exponential, "Math", "Exponential", "e to the power of the value. Of minus a distance: 1 on the goal, then less and less.", Json::object()},
        {ComputeType::Logarithm, "Math", "Logarithm", "Of a value above zero: put a Larger with a small number before it.", Json::object()},
        {ComputeType::Dot, "Math", "Dot product", "The sum of the products of two vectors: above 0 when they point the same way.", Json::object()},
        {ComputeType::Length, "Math", "Length", "The length of a vector: a speed from its three axes, a distance.", Json::object()},
        {ComputeType::WrapAngle, "Angles", "Wrap angle",
            "The same angle, in radians, between -pi and pi. Put it after the difference of two angles.", Json::object()},
        {ComputeType::Sine, "Angles", "Sine", "Of an angle in radians. A sine and a cosine say an angle without a jump.", Json::object()},
        {ComputeType::Cosine, "Angles", "Cosine", "Of an angle in radians. A sine and a cosine say an angle without a jump.", Json::object()},
        {ComputeType::ArcSine, "Angles", "Arc sine", "The angle, in radians, of a sine between -1 and 1.", Json::object()},
        {ComputeType::ArcTangent, "Angles", "Direction", "The angle, in radians, of the direction (x, y): 0 along x, pi/2 along y.", Json::object()},
        {ComputeType::ToBodyFrame, "Angles", "To body frame",
            "Turns a vector (north, east, up) into (forward, right, up) as seen from the aircraft.", Json::object()},
        {ComputeType::Delay, "Over time", "Delay", "The value some steps before. At the start of an episode, its first value.", Json{{"steps", 1}}},
        {ComputeType::Change, "Over time", "Change", "How much the value moved since the step before: of a position, a speed. 0 at the first step.",
            Json::object()},
        {ComputeType::Smooth, "Over time", "Smooth",
            "Follows the value without its jumps. \"Keep\" is the part of the last result it keeps at each step: 0.9 reacts in about ten steps.",
            Json{{"keep", 0.9}}},
        {ComputeType::Total, "Over time", "Total", "The sum of the value since the start of the episode.", Json::object()},
        {ComputeType::Less, "Choices", "Less than", "1 when a < b, 0 otherwise.", Json::object()},
        {ComputeType::Greater, "Choices", "Greater than", "1 when a > b, 0 otherwise.", Json::object()},
        {ComputeType::If, "Choices", "If",
            "Gives \"then\" where the condition is true and \"else\" where it is not. The condition is a flag: of the game, or "
            "from Less than or Greater than.",
            Json::object()},
        {ComputeType::SetNearest, "Sets", "Nearest",
            "The values of the entity whose distance is the smallest: give it the distances, from a Length for example. "
            "\"Otherwise\" is what it gives when there is nobody.", Json{{"otherwise", 0}}},
        {ComputeType::SetCount, "Sets", "How many", "How many entities are there.", Json::object()},
        {ComputeType::SetSum, "Sets", "Sum", "The sum over the entities; 0 when there is nobody.", Json::object()},
        {ComputeType::SetMean, "Sets", "Mean", "The mean over the entities, or \"otherwise\" when there is nobody.", Json{{"otherwise", 0}}},
        {ComputeType::SetMinimum, "Sets", "Smallest",
            "The smallest value over the entities, or \"otherwise\" when there is nobody: for a distance, one that says far, since 0 is a contact.",
            Json{{"otherwise", 0}}},
        {ComputeType::SetMaximum, "Sets", "Largest", "The largest value over the entities, or \"otherwise\" when there is nobody.",
            Json{{"otherwise", 0}}},
        {ComputeType::SetPresent, "Sets", "Who is there", "One flag for each place of the set: 1 where there is an entity.", Json::object()},
    };
}

/** @brief It makes values of the agent out of the entities of a set. */
bool Gathers(ComputeType type) noexcept
{
    return type == ComputeType::SetCount || type == ComputeType::SetSum || type == ComputeType::SetMean
        || type == ComputeType::SetMinimum || type == ComputeType::SetMaximum || type == ComputeType::SetNearest;
}

std::vector<std::string> PolicyPorts(EditorNode const& node)
{
    std::vector<std::string> ports;
    auto const inputs = node.parameters.find("inputs");
    if (inputs != node.parameters.end() && inputs->is_object())
        for (auto const& input : inputs->items()) ports.push_back(input.key());
    return ports;
}

/** @brief The port an edge without a name goes to: the only one left without a constant; empty when there is a choice. */
std::string OnlyOpenPort(EditorNode const& node)
{
    std::optional<ComputeType> const type = schema::ComputeTypeFromName(node.type);
    std::string open;
    if (!type) return open;
    if (*type == ComputeType::Policy)
    {
        auto const ports = PolicyPorts(node);
        return ports.size() == 1 ? ports.front() : std::string();
    }
    for (std::string const& port : schema::ComputeInputPorts(*type))
    {
        if (node.parameters.contains(port)) continue;
        if (!open.empty()) return {};
        open = port;
    }
    return open;
}

EditorNode const* Find(NetworkDocument const& drawing, std::string const& name)
{
    auto const node = std::find_if(drawing.nodes.begin(), drawing.nodes.end(),
        [&name](EditorNode const& candidate) { return candidate.name == name; });
    return node == drawing.nodes.end() ? nullptr : &*node;
}

EditorNode GameGroup(std::string const& name)
{
    EditorNode node;
    node.name = GroupNode(name);
    node.type = GameGroupType;
    return node;
}

/** @brief The wire that "node", "node.2" for one value of a vector or "node.x" for one of a set, says; nothing when it says no such thing. */
std::optional<EditorEdge> ReadSource(Json const& written, std::string const& target, std::string const& port)
{
    std::string const from = written.is_string() ? written.get<std::string>() : std::string();
    if (from.empty()) return std::nullopt;
    std::size_t const dot = from.find('.');
    EditorEdge edge{from.substr(0, dot), target, port, std::nullopt};
    if (dot == std::string::npos) return edge;
    std::string const part = from.substr(dot + 1);
    if (part.empty()) return std::nullopt; // Not a value: the port is left open, and says so.
    if (part.size() < 8 && part.find_first_not_of("0123456789") == std::string::npos) edge.value = std::stoul(part);
    else edge.column = part;
    return edge;
}

/** @brief What `port` of a group or of a reward reads, as ReadSource reads it; empty without a wire. */
std::string WriteSource(NetworkDocument const& drawing, std::string const& target, std::string const& port)
{
    std::string source;
    for (EditorEdge const& edge : drawing.edges)
        if (edge.target == target && edge.port == port)
            source = edge.value ? edge.source + "." + std::to_string(*edge.value) : edge.column.empty() ? edge.source : edge.source + "." + edge.column;
    return source;
}

/** @brief compute.json as JSON. @throws schema::SchemaError for unreadable JSON or another schema. */
Json ReadRoot(std::string_view text)
{
    Json root;
    try
    {
        root = Json::parse(text.begin(), text.end());
    }
    catch (nlohmann::json::exception const& error)
    {
        throw schema::SchemaError("compute.json", "", std::string("invalid JSON: ") + error.what());
    }
    if (!root.is_object() || !root.contains("schema") || root.at("schema") != "ppokit.compute/1")
        throw schema::SchemaError("compute.json", "schema", "the editor opens \"ppokit.compute/1\" files");
    return root;
}

void ReadBlocks(Json const& zone, NetworkDocument& drawing)
{
    if (zone.contains("nodes") && zone.at("nodes").is_object())
    {
        for (auto const& [name, written] : zone.at("nodes").items())
        {
            EditorNode node;
            node.name = name;
            if (written.is_object())
            {
                node.parameters = written;
                node.type = written.value("type", Json()).is_string() ? written.at("type").get<std::string>() : std::string();
                node.parameters.erase("type");
            }
            drawing.nodes.push_back(std::move(node));
        }
    }
    if (!zone.contains("edges") || !zone.at("edges").is_array()) return;
    for (Json const& edge : zone.at("edges"))
    {
        if (!edge.is_array() || edge.size() != 2 || !edge[0].is_string() || !edge[1].is_string()) continue;
        std::string const written = edge[1].get<std::string>();
        std::size_t const dot = written.find('.');
        std::string const target = written.substr(0, dot);
        EditorNode const* const node = Find(drawing, target);
        std::string const port = dot != std::string::npos ? written.substr(dot + 1) : node != nullptr ? OnlyOpenPort(*node) : std::string();
        drawing.edges.push_back({edge[0].get<std::string>(), target, port, std::nullopt});
    }
}

void ReadGroups(Json const& zone, NetworkDocument& drawing)
{
    if (!zone.contains("groups") || !zone.at("groups").is_object()) return;
    for (auto const& [name, written] : zone.at("groups").items())
    {
        if (!written.is_object())
        {
            drawing.nodes.push_back(GameGroup(name));
            continue;
        }
        EditorNode node;
        node.name = GroupNode(name);
        node.type = ComputedGroupType;
        node.parameters["replaces"] = written.value("replaces", Json(false)) == Json(true);
        Json fields = Json::array();
        if (written.contains("fields") && written.at("fields").is_object())
        {
            for (auto const& [field, source] : written.at("fields").items())
            {
                fields.push_back(field);
                if (std::optional<EditorEdge> edge = ReadSource(source, node.name, field)) drawing.edges.push_back(std::move(*edge));
            }
        }
        node.parameters["fields"] = std::move(fields);
        drawing.nodes.push_back(std::move(node));
    }
}

/** @brief Finds the values of the nodes, each from those it reads. */
class Values final
{
public:
    Values(NetworkDocument const& drawing, schema::SignalCatalog const& inputs) : drawing_(drawing), inputs_(inputs)
    {
    }

    std::optional<std::vector<std::string>> Of(std::string const& name)
    {
        if (auto const known = known_.find(name); known != known_.end()) return known->second;
        EditorNode const* const node = Find(drawing_, name);
        std::optional<ComputeType> const type = node != nullptr ? schema::ComputeTypeFromName(node->type) : std::nullopt;
        // A drawing in progress may hold a cycle.
        if (!type || !visiting_.insert(name).second) return std::nullopt;
        std::optional<std::vector<std::string>> values = Given(*node, *type);
        visiting_.erase(name);
        known_[name] = values;
        return values;
    }

    /** @brief The places of the set a node gives; nothing when it gives values of the agent, or is not known yet. */
    std::optional<std::size_t> PlacesOf(std::string const& name)
    {
        if (!Of(name)) return std::nullopt;
        // A node whose values are known has no cycle behind it.
        if (auto const known = places_.find(name); known != places_.end()) return known->second;
        EditorNode const& node = *Find(drawing_, name);
        std::optional<ComputeType> const type = schema::ComputeTypeFromName(node.type);
        std::optional<std::size_t> places;
        if (type == ComputeType::Input)
        {
            schema::SignalSpec const& signal = *InputRead(inputs_, node.parameters.at("from").get<std::string>());
            if (signal.kind == schema::SignalKind::Set) places = signal.capacity;
        }
        else if (type && !Gathers(*type))
            for (EditorEdge const& edge : drawing_.edges)
                if (edge.target == name && !places) places = PlacesOf(edge.source);
        places_[name] = places;
        return places;
    }

private:
    std::optional<std::vector<std::string>> At(EditorNode const& node, std::string const& port)
    {
        for (EditorEdge const& edge : drawing_.edges)
            if (edge.target == node.name && edge.port == port) return Of(edge.source);
        auto const constant = node.parameters.find(port);
        if (constant == node.parameters.end()) return std::nullopt;
        return std::vector<std::string>(constant->is_array() ? constant->size() : 1);
    }

    std::optional<std::vector<std::string>> Given(EditorNode const& node, ComputeType type)
    {
        using Names = std::vector<std::string>;
        if (type == ComputeType::Policy)
        {
            auto const outputs = node.parameters.find("outputs");
            if (outputs == node.parameters.end() || !outputs->is_array() || outputs->empty()) return std::nullopt;
            Names names;
            for (auto const& output : *outputs)
            {
                if (!output.is_string()) return std::nullopt;
                names.push_back(output.get<std::string>());
            }
            return names;
        }
        if (type == ComputeType::Input)
        {
            auto const from = node.parameters.find("from");
            std::string const written = from != node.parameters.end() && from->is_string() ? from->get<std::string>() : std::string();
            schema::SignalSpec const* const signal = InputRead(inputs_, written);
            if (signal == nullptr || signal->kind == schema::SignalKind::Category) return std::nullopt;
            if (signal->kind == schema::SignalKind::Set) return signal->names;
            if (signal->size == 1) return Names{signal->name.substr(signal->name.rfind('.') + 1)};
            return signal->names.empty() ? Names(signal->size) : signal->names;
        }
        if (type == ComputeType::Concat)
        {
            Names joined;
            std::size_t ports = 0;
            for (std::size_t number = 1;; ++number)
            {
                std::string const port = "in" + std::to_string(number);
                bool const wired = std::any_of(drawing_.edges.begin(), drawing_.edges.end(),
                    [&](EditorEdge const& edge) { return edge.target == node.name && edge.port == port; });
                if (!wired) break;
                std::optional<Names> const part = At(node, port);
                if (!part) return std::nullopt;
                joined.insert(joined.end(), part->begin(), part->end());
                ++ports;
            }
            return ports == 0 ? std::nullopt : std::optional(joined);
        }
        if (type == ComputeType::Select)
        {
            std::optional<Names> const input = At(node, "value");
            if (!input) return std::nullopt;
            std::optional<std::vector<std::size_t>> const kept = KeptValues(node, *input);
            if (!kept) return std::nullopt;
            Names names;
            for (std::size_t const index : *kept)
            {
                if (index >= input->size()) return std::nullopt;
                names.push_back((*input)[index]);
            }
            return names;
        }
        if (type == ComputeType::SetCount || type == ComputeType::SetPresent) return At(node, "value") ? std::optional(Names{node.name}) : std::nullopt;
        // The widest port gives the names: a constant serves every value of a vector.
        std::optional<Names> widest;
        for (std::string const& port : schema::ComputeInputPorts(type))
        {
            std::optional<Names> part = At(node, port);
            if (!part) return std::nullopt;
            if (!widest || part->size() > widest->size()) widest = std::move(part);
        }
        if (type == ComputeType::ToBodyFrame) return Names{"forward", "right", "up"};
        // One number out of several, or a number that is no longer that value: it has the name of its block.
        if (type == ComputeType::Length || type == ComputeType::Dot || (widest && widest->size() == 1)) return Names{node.name};
        return widest;
    }

    NetworkDocument const& drawing_;
    schema::SignalCatalog const& inputs_;
    std::map<std::string, std::optional<std::vector<std::string>>> known_;
    std::map<std::string, std::optional<std::size_t>> places_;
    std::set<std::string> visiting_;
};

/** @brief "nodes" and "edges" of a zone of compute.json. */
Json WriteBlocks(NetworkDocument const& drawing)
{
    Json nodes = Json::object();
    Json edges = Json::array();
    for (EditorNode const& node : drawing.nodes)
    {
        if (IsGroup(node)) continue;
        Json written{{"type", node.type}};
        for (auto const& [key, value] : node.parameters.items()) written[key] = value;
        nodes[node.name] = std::move(written);
    }
    for (EditorEdge const& edge : drawing.edges)
    {
        EditorNode const* const target = Find(drawing, edge.target);
        if (target != nullptr && IsGroup(*target)) continue;
        std::optional<ComputeType> const type = target != nullptr ? schema::ComputeTypeFromName(target->type) : std::nullopt;
        bool const obvious = edge.port.empty() || (type && schema::ComputeInputPorts(*type) == std::vector<std::string>{edge.port});
        edges.push_back(Json::array({edge.source, obvious ? edge.target : edge.target + "." + edge.port}));
    }
    return Json{{"nodes", std::move(nodes)}, {"edges", std::move(edges)}};
}

} // namespace

std::vector<ComputeInfo> const& ComputeCatalog()
{
    static std::vector<ComputeInfo> const catalog = MakeCatalog();
    return catalog;
}

ComputeInfo const* FindComputation(std::string_view typeName)
{
    auto const& catalog = ComputeCatalog();
    auto const found = std::find_if(catalog.begin(), catalog.end(),
        [&typeName](ComputeInfo const& info) { return typeName == schema::ComputeTypeName(info.type); });
    return found == catalog.end() ? nullptr : &*found;
}

bool IsGroup(EditorNode const& node) noexcept
{
    return node.type == ComputedGroupType || node.type == GameGroupType || IsReward(node) || IsCommand(node);
}

bool IsReward(EditorNode const& node) noexcept
{
    return node.type == ComputedRewardType || node.type == GameRewardType;
}

bool IsCommand(EditorNode const& node) noexcept
{
    return node.type == ComputedCommandType || node.type == GameCommandType;
}

std::string GroupName(std::string const& node)
{
    if (node.rfind(CommandPrefix, 0) == 0) return node.substr(sizeof CommandPrefix - 1);
    if (node.rfind(RewardPrefix, 0) == 0) return node.substr(sizeof RewardPrefix - 1);
    return node.rfind(GroupPrefix, 0) == 0 ? node.substr(sizeof GroupPrefix - 1) : node;
}

std::string GroupNode(std::string const& group)
{
    return GroupPrefix + group;
}

std::string RewardNode(std::string const& reward)
{
    return RewardPrefix + reward;
}

std::string CommandNode(std::string const& action)
{
    return CommandPrefix + action;
}

std::string NodeCalled(EditorNode const& node, std::string const& name)
{
    return IsReward(node) ? RewardNode(name) : IsCommand(node) ? CommandNode(name) : IsGroup(node) ? GroupNode(name) : name;
}

std::vector<std::string> FieldsOf(EditorNode const& group)
{
    std::vector<std::string> fields;
    auto const written = group.parameters.find("fields");
    if (written != group.parameters.end() && written->is_array())
        for (Json const& field : *written)
            if (field.is_string()) fields.push_back(field.get<std::string>());
    return fields;
}

bool Replaces(EditorNode const& group)
{
    auto const written = group.parameters.find("replaces");
    return written != group.parameters.end() && *written == Json(true);
}

std::vector<std::string> NodesBehind(NetworkDocument const& drawing, std::string const& group)
{
    std::multimap<std::string, EditorEdge const*> wires;
    for (EditorEdge const& edge : drawing.edges) wires.emplace(edge.target, &edge);
    std::vector<std::string> nodes;
    std::set<std::string> seen;
    // A long chain must not fill the stack: what remains to be read is kept here.
    std::vector<std::pair<std::string, bool>> waiting{{group, false}};
    while (!waiting.empty())
    {
        auto const [name, read] = waiting.back();
        waiting.pop_back();
        if (read)
        {
            nodes.push_back(name);
            continue;
        }
        EditorNode const* const node = Find(drawing, name);
        if (node == nullptr || !seen.insert(name).second) continue;
        waiting.emplace_back(name, true);
        std::vector<std::string> const ports = ObservationPorts(drawing, *node);
        auto const [first, last] = wires.equal_range(name);
        for (auto port = ports.rbegin(); port != ports.rend(); ++port)
            for (auto wire = first; wire != last; ++wire)
                if (wire->second->port == *port) waiting.emplace_back(wire->second->source, false);
    }
    return nodes;
}

std::vector<std::string> ObservationPorts(NetworkDocument const& drawing, EditorNode const& node)
{
    if (node.type == ComputedRewardType) return {PointsPort};
    if (node.type == ComputedCommandType) return {CommandPort};
    if (node.type == ComputedGroupType)
    {
        std::vector<std::string> ports = FieldsOf(node);
        if (!Replaces(node)) ports.emplace_back(MorePort);
        return ports;
    }
    std::optional<ComputeType> const type = schema::ComputeTypeFromName(node.type);
    if (type == ComputeType::Policy) return PolicyPorts(node);
    if (type != ComputeType::Concat) return type ? schema::ComputeInputPorts(*type) : std::vector<std::string>();
    // Every wired port, even with gaps, then a free one.
    std::set<std::size_t> wired;
    for (EditorEdge const& edge : drawing.edges)
    {
        bool const numbered = edge.target == node.name && edge.port.size() > 2 && edge.port.size() <= 8 && edge.port.rfind("in", 0) == 0
            && edge.port.find_first_not_of("0123456789", 2) == std::string::npos;
        if (numbered) wired.insert(std::stoul(edge.port.substr(2)));
    }
    std::size_t free = 1;
    while (wired.count(free) != 0) ++free;
    wired.insert(free);
    std::vector<std::string> ports;
    for (std::size_t const number : wired) ports.push_back("in" + std::to_string(number));
    return ports;
}

NetworkDocument ReadObservation(std::string_view text, std::vector<std::string> const& game)
{
    NetworkDocument drawing;
    if (!text.empty())
    {
        Json const root = ReadRoot(text);
        if (root.contains("observation") && root.at("observation").is_object())
        {
            ReadBlocks(root.at("observation"), drawing);
            ReadGroups(root.at("observation"), drawing);
        }
    }
    FollowGame(drawing, game);
    return drawing;
}

Json WriteObservation(NetworkDocument const& drawing, Json const& signals)
{
    // The order of the groups is that of the observation, computed or not.
    Json groups = Json::object();
    for (EditorNode const& node : drawing.nodes)
    {
        if (node.type == GameGroupType) groups[GroupName(node.name)] = "native";
        if (node.type != ComputedGroupType) continue;
        Json fields = Json::object();
        for (std::string const& field : FieldsOf(node)) fields[field] = WriteSource(drawing, node.name, field);
        Json group = Json::object();
        if (Replaces(node)) group["replaces"] = true;
        group["fields"] = std::move(fields);
        groups[GroupName(node.name)] = std::move(group);
    }
    Json zone = WriteBlocks(drawing);
    zone["groups"] = std::move(groups);
    Json root{{"schema", "ppokit.compute/1"}};
    root["signals"] = signals.is_object() ? signals : Json{{"schema", "ppokit.signals/1"}, {"signals", Json::array()}};
    root["observation"] = std::move(zone);
    return root;
}

NetworkDocument ReadRewards(std::string_view text, std::vector<std::string> const& game)
{
    NetworkDocument drawing;
    Json const root = text.empty() ? Json::object() : ReadRoot(text);
    if (root.contains("rewards") && root.at("rewards").is_object())
    {
        Json const& zone = root.at("rewards");
        ReadBlocks(zone, drawing);
        if (zone.contains("channels") && zone.at("channels").is_object())
        {
            for (auto const& [name, written] : zone.at("channels").items())
            {
                EditorNode node;
                node.name = RewardNode(name);
                node.type = ComputedRewardType;
                if (written.is_object())
                {
                    node.parameters = written;
                    node.parameters.erase("from");
                    std::optional<EditorEdge> edge = ReadSource(written.value("from", Json()), node.name, PointsPort);
                    if (edge) drawing.edges.push_back(std::move(*edge));
                }
                drawing.nodes.push_back(std::move(node));
            }
        }
    }
    FollowRewards(drawing, game);
    return drawing;
}

Json WriteRewards(NetworkDocument const& drawing)
{
    Json channels = Json::object();
    for (EditorNode const& node : drawing.nodes)
    {
        if (node.type != ComputedRewardType) continue;
        Json channel{{"from", WriteSource(drawing, node.name, PointsPort)}};
        for (auto const& [key, value] : node.parameters.items()) channel[key] = value;
        channels[GroupName(node.name)] = std::move(channel);
    }
    Json zone = WriteBlocks(drawing);
    zone["channels"] = std::move(channels);
    return zone;
}

bool ChangesRewards(NetworkDocument const& drawing)
{
    return std::any_of(drawing.nodes.begin(), drawing.nodes.end(), [](EditorNode const& node) { return node.type != GameRewardType; });
}

void FollowRewards(NetworkDocument& drawing, std::vector<std::string> const& game)
{
    auto const gone = [&game](EditorNode const& node) {
        return node.type == GameRewardType && std::find(game.begin(), game.end(), GroupName(node.name)) == game.end();
    };
    drawing.nodes.erase(std::remove_if(drawing.nodes.begin(), drawing.nodes.end(), gone), drawing.nodes.end());
    for (std::string const& reward : game)
    {
        if (Find(drawing, RewardNode(reward)) != nullptr) continue;
        EditorNode node;
        node.name = RewardNode(reward);
        node.type = GameRewardType;
        drawing.nodes.push_back(std::move(node));
    }
}

NetworkDocument ReadActions(std::string_view text, std::vector<std::string> const& game)
{
    NetworkDocument drawing;
    Json const root = text.empty() ? Json::object() : ReadRoot(text);
    if (root.contains("actions") && root.at("actions").is_object())
    {
        Json const& zone = root.at("actions");
        ReadBlocks(zone, drawing);
        if (zone.contains("commands") && zone.at("commands").is_object())
        {
            for (auto const& [name, source] : zone.at("commands").items())
            {
                EditorNode node;
                node.name = CommandNode(name);
                node.type = ComputedCommandType;
                if (std::optional<EditorEdge> edge = ReadSource(source, node.name, CommandPort)) drawing.edges.push_back(std::move(*edge));
                drawing.nodes.push_back(std::move(node));
            }
        }
    }
    FollowActions(drawing, game);
    return drawing;
}

Json WriteActions(NetworkDocument const& drawing)
{
    Json commands = Json::object();
    for (EditorNode const& node : drawing.nodes)
        if (node.type == ComputedCommandType) commands[GroupName(node.name)] = WriteSource(drawing, node.name, CommandPort);
    Json zone = WriteBlocks(drawing);
    zone["commands"] = std::move(commands);
    return zone;
}

bool ChangesActions(NetworkDocument const& drawing)
{
    return std::any_of(drawing.nodes.begin(), drawing.nodes.end(), [](EditorNode const& node) { return node.type != GameCommandType; });
}

void FollowActions(NetworkDocument& drawing, std::vector<std::string> const& game)
{
    auto const gone = [&game](EditorNode const& node) {
        return node.type == GameCommandType && std::find(game.begin(), game.end(), GroupName(node.name)) == game.end();
    };
    drawing.nodes.erase(std::remove_if(drawing.nodes.begin(), drawing.nodes.end(), gone), drawing.nodes.end());
    for (std::string const& action : game)
    {
        if (Find(drawing, CommandNode(action)) != nullptr) continue;
        EditorNode node;
        node.name = CommandNode(action);
        node.type = GameCommandType;
        drawing.nodes.push_back(std::move(node));
    }
}

bool ChangesObservation(NetworkDocument const& drawing, std::vector<std::string> const& game)
{
    std::vector<std::string> order;
    for (EditorNode const& node : drawing.nodes)
    {
        if (node.type != GameGroupType) return true;
        order.push_back(GroupName(node.name));
    }
    return order != game;
}

void FollowGame(NetworkDocument& drawing, std::vector<std::string> const& game)
{
    auto const gone = [&game](EditorNode const& node) {
        return node.type == GameGroupType && std::find(game.begin(), game.end(), GroupName(node.name)) == game.end();
    };
    drawing.nodes.erase(std::remove_if(drawing.nodes.begin(), drawing.nodes.end(), gone), drawing.nodes.end());
    for (std::string const& group : game)
        if (Find(drawing, GroupNode(group)) == nullptr) drawing.nodes.push_back(GameGroup(group));
}

std::map<std::string, std::vector<std::string>> ObservationValues(
    NetworkDocument const& drawing, schema::SignalCatalog const& inputs)
{
    Values values(drawing, inputs);
    std::map<std::string, std::vector<std::string>> given;
    for (EditorNode const& node : drawing.nodes)
        if (std::optional<std::vector<std::string>> names = values.Of(node.name)) given[node.name] = std::move(*names);
    return given;
}

std::map<std::string, std::size_t> ObservationSets(NetworkDocument const& drawing, schema::SignalCatalog const& inputs)
{
    Values values(drawing, inputs);
    std::map<std::string, std::size_t> sets;
    for (EditorNode const& node : drawing.nodes)
        if (std::optional<std::size_t> const places = values.PlacesOf(node.name)) sets[node.name] = *places;
    return sets;
}

std::optional<std::vector<std::size_t>> KeptValues(EditorNode const& node, std::vector<std::string> const& received)
{
    auto const names = node.parameters.find("names");
    if (names == node.parameters.end()) return SelectedIndices(node);
    if (!names->is_array()) return std::nullopt;
    std::vector<std::size_t> kept;
    for (Json const& name : *names)
    {
        auto const place = name.is_string() ? std::find(received.begin(), received.end(), name.get<std::string>()) : received.end();
        if (place == received.end()) return std::nullopt;
        kept.push_back(static_cast<std::size_t>(place - received.begin()));
    }
    return kept;
}

schema::SignalSpec const* InputRead(schema::SignalCatalog const& inputs, std::string_view from)
{
    if (from.substr(0, SignalPrefix.size()) == SignalPrefix) from.remove_prefix(SignalPrefix.size());
    else if (from.find('.') == std::string_view::npos) return nullptr;
    return inputs.Find(from);
}

std::string ConstantText(EditorNode const& node, std::string const& port)
{
    auto const written = node.parameters.find(port);
    if (written == node.parameters.end()) return {};
    if (!written->is_array()) return written->dump();
    std::string text;
    for (Json const& value : *written) text += (text.empty() ? "" : ", ") + value.dump();
    return text;
}

std::string ShortConstantText(EditorNode const& node, std::string const& port)
{
    if (node.type == schema::ComputeTypeName(ComputeType::Policy)) return {};
    auto const written = node.parameters.find(port);
    if (written == node.parameters.end()) return {};
    if (written->is_array() && written->size() > 3) return std::to_string(written->size()) + " numbers";
    if (!written->is_number()) return ConstantText(node, port);
    std::ostringstream text;
    text.imbue(std::locale::classic());
    text << written->get<double>();
    return text.str();
}

std::optional<Json> ParseConstants(std::string const& text)
{
    Json values = Json::array();
    std::stringstream stream(text);
    std::string token;
    while (std::getline(stream, token, ','))
    {
        // JSON reads a number the same way whatever the language of the computer.
        Json const value = Json::parse(token, nullptr, false);
        if (!value.is_number() || !std::isfinite(value.get<double>())) return std::nullopt;
        values.push_back(value);
    }
    if (values.empty()) return std::nullopt;
    return values.size() == 1 ? values.front() : values;
}

void DeclareCompute(std::filesystem::path const& manifest, std::string const& file)
{
    NameInProject(manifest, "compute", file);
}

} // namespace ppokit::editor
