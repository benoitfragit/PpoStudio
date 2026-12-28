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
constexpr char SignalPrefix[] = "signal.";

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
        {ComputeType::Length, "Math", "Length", "The length of a vector: a speed from its three axes, a distance.", Json::object()},
        {ComputeType::WrapAngle, "Angles", "Wrap angle",
            "The same angle, in radians, between -pi and pi. Put it after the difference of two angles.", Json::object()},
        {ComputeType::Sine, "Angles", "Sine", "Of an angle in radians. A sine and a cosine say an angle without a jump.", Json::object()},
        {ComputeType::Cosine, "Angles", "Cosine", "Of an angle in radians. A sine and a cosine say an angle without a jump.", Json::object()},
        {ComputeType::ArcSine, "Angles", "Arc sine", "The angle, in radians, of a sine between -1 and 1.", Json::object()},
        {ComputeType::ArcTangent, "Angles", "Direction", "The angle, in radians, of the direction (x, y): 0 along x, pi/2 along y.", Json::object()},
        {ComputeType::ToBodyFrame, "Angles", "To body frame",
            "Turns a vector (north, east, up) into (forward, right, up) as seen from the aircraft.", Json::object()},
        {ComputeType::Less, "Choices", "Less than", "1 when a < b, 0 otherwise.", Json::object()},
        {ComputeType::Greater, "Choices", "Greater than", "1 when a > b, 0 otherwise.", Json::object()},
        {ComputeType::If, "Choices", "If",
            "Gives \"then\" where the condition is true and \"else\" where it is not. The condition is a flag: of the game, or "
            "from Less than or Greater than.",
            Json::object()},
    };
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
                std::string const from = source.is_string() ? source.get<std::string>() : std::string();
                if (from.empty()) continue;
                std::size_t const dot = from.find('.');
                EditorEdge edge{from.substr(0, dot), node.name, field, std::nullopt};
                if (dot != std::string::npos)
                {
                    std::string const digits = from.substr(dot + 1);
                    bool const number = !digits.empty() && digits.size() < 8 && digits.find_first_not_of("0123456789") == std::string::npos;
                    if (!number) continue; // Not a value: the port is left open, and says so.
                    edge.value = std::stoul(digits);
                }
                drawing.edges.push_back(std::move(edge));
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
    Values(NetworkDocument const& drawing, schema::SignalCatalog const& signals) : drawing_(drawing), signals_(signals) {}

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
            if (written.rfind(SignalPrefix, 0) != 0) return std::nullopt;
            schema::SignalSpec const* const signal = signals_.Find(std::string_view(written).substr(sizeof SignalPrefix - 1));
            if (signal == nullptr || signal->kind == schema::SignalKind::Category) return std::nullopt;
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
            std::optional<std::vector<std::size_t>> const kept = SelectedIndices(node);
            if (!input || !kept) return std::nullopt;
            Names names;
            for (std::size_t const index : *kept)
            {
                if (index >= input->size()) return std::nullopt;
                names.push_back((*input)[index]);
            }
            return names;
        }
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
        if (type == ComputeType::Length || (widest && widest->size() == 1)) return Names{node.name};
        return widest;
    }

    NetworkDocument const& drawing_;
    schema::SignalCatalog const& signals_;
    std::map<std::string, std::optional<std::vector<std::string>>> known_;
    std::set<std::string> visiting_;
};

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
    return node.type == ComputedGroupType || node.type == GameGroupType;
}

std::string GroupName(std::string const& node)
{
    return node.rfind(GroupPrefix, 0) == 0 ? node.substr(sizeof GroupPrefix - 1) : node;
}

std::string GroupNode(std::string const& group)
{
    return GroupPrefix + group;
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
    Json nodes = Json::object();
    Json edges = Json::array();
    Json groups = Json::object();
    for (EditorNode const& node : drawing.nodes)
    {
        if (node.type == GameGroupType) groups[GroupName(node.name)] = "native";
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
    for (EditorNode const& node : drawing.nodes)
    {
        if (node.type != ComputedGroupType) continue;
        Json fields = Json::object();
        for (std::string const& field : FieldsOf(node))
        {
            fields[field] = "";
            for (EditorEdge const& edge : drawing.edges)
                if (edge.target == node.name && edge.port == field)
                    fields[field] = edge.value ? edge.source + "." + std::to_string(*edge.value) : edge.source;
        }
        Json group = Json::object();
        if (Replaces(node)) group["replaces"] = true;
        group["fields"] = std::move(fields);
        groups[GroupName(node.name)] = std::move(group);
    }
    // The order of the groups is that of the observation, computed or not.
    Json ordered = Json::object();
    for (EditorNode const& node : drawing.nodes)
        if (IsGroup(node)) ordered[GroupName(node.name)] = groups.at(GroupName(node.name));
    Json root{{"schema", "ppokit.compute/1"}};
    root["signals"] = signals.is_object() ? signals : Json{{"schema", "ppokit.signals/1"}, {"signals", Json::array()}};
    root["observation"] = Json{{"nodes", std::move(nodes)}, {"edges", std::move(edges)}, {"groups", std::move(ordered)}};
    return root;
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

std::map<std::string, std::vector<std::string>> ObservationValues(NetworkDocument const& drawing, schema::SignalCatalog const& signals)
{
    Values values(drawing, signals);
    std::map<std::string, std::vector<std::string>> given;
    for (EditorNode const& node : drawing.nodes)
        if (std::optional<std::vector<std::string>> names = values.Of(node.name)) given[node.name] = std::move(*names);
    return given;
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
    FileTexts const texts = TextsOnDisk({manifest});
    if (texts.empty()) throw std::runtime_error(manifest.filename().string() + " cannot be read");
    std::string const& text = texts.begin()->second;
    Json project = Json::parse(text, nullptr, false);
    if (!project.is_object()) throw std::runtime_error(manifest.filename().string() + " is not a JSON object");
    if (project.contains("compute")) return;
    project["compute"] = file;
    // One line more before the last brace; the whole file is written again only if that does not read as it should.
    std::size_t const brace = text.rfind('}');
    std::size_t const last = text.find_last_not_of(" \t\r\n", brace - 1);
    std::string const line = std::string(text.find("\r\n") != std::string::npos ? "\r\n" : "\n");
    std::string written = text.substr(0, last + 1) + "," + line + "  \"compute\": " + Json(file).dump() + line + text.substr(brace);
    if (Json::parse(written, nullptr, false) != project) written = project.dump(2) + "\n";
    artifacts::WriteFileAtomically(manifest, [&written](std::ostream& out) { out << written; }, artifacts::AtomicWriteOptions::Binary(),
        "PPOKit studio project");
}

} // namespace ppokit::editor
