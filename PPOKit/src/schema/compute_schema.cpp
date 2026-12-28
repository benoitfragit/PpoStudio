// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/schema/compute_schema.cpp
 * @brief Reads compute.json: blocks, edges, a topological order, sizes, then the groups of the observation and the rewards.
 */
#include "ppokit/schema/compute_schema.hpp"

#include "signal_catalog_json.hpp"

#include "ppokit/schema/json_count.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>

namespace ppokit::schema {
namespace {

using detail::ChildPath;
using detail::ErrorReporter;
using detail::Json;

/** @brief Far above any project: a slip, or a damaged file, must not fill the memory. */
constexpr std::size_t LargestBlockCount = 1024;
constexpr std::size_t LargestValueCount = std::size_t{1} << 16U;

struct Rule final
{
    ComputeType type;
    char const* name;
    /** @brief Empty for an input or a block that declares its own ports. */
    std::vector<char const*> ports;
    /** @brief It computes: its ports take constants, and it has a precision. */
    bool computes;
};

std::vector<Rule> const& Rules()
{
    static std::vector<Rule> const rules{{ComputeType::Input, "input", {}, false}, {ComputeType::Concat, "concat", {}, false},
        {ComputeType::Select, "select", {"value"}, false}, {ComputeType::Subtract, "subtract", {"a", "b"}, true},
        {ComputeType::Multiply, "multiply", {"a", "b"}, true}, {ComputeType::Divide, "divide", {"a", "b"}, true},
        {ComputeType::Sine, "sin", {"value"}, true}, {ComputeType::Cosine, "cos", {"value"}, true},
        {ComputeType::ArcSine, "asin", {"value"}, true}, {ComputeType::Clamp, "clamp", {"value", "minimum", "maximum"}, true},
        {ComputeType::Less, "less", {"a", "b"}, true}, {ComputeType::Greater, "greater", {"a", "b"}, true},
        {ComputeType::If, "if", {"condition", "then", "else"}, true}, {ComputeType::Length, "length", {"value"}, true},
        {ComputeType::Range, "range", {"value", "minimum", "maximum"}, true},
        {ComputeType::SoftSaturate, "soft_saturate", {"value"}, true}, {ComputeType::WrapAngle, "wrap_angle", {"value"}, true},
        {ComputeType::ToBodyFrame, "to_body_frame", {"vector", "roll", "pitch", "heading"}, true},
        {ComputeType::Add, "add", {"a", "b"}, true}, {ComputeType::Absolute, "abs", {"value"}, true},
        {ComputeType::SquareRoot, "sqrt", {"value"}, true}, {ComputeType::HyperbolicTangent, "tanh", {"value"}, true},
        {ComputeType::ArcTangent, "atan2", {"y", "x"}, true}, {ComputeType::Minimum, "min", {"a", "b"}, true},
        {ComputeType::Maximum, "max", {"a", "b"}, true}, {ComputeType::Exponential, "exp", {"value"}, true},
        {ComputeType::Logarithm, "log", {"value"}, true}, {ComputeType::Dot, "dot", {"a", "b"}, true},
        {ComputeType::Delay, "delay", {"value"}, true}, {ComputeType::Change, "change", {"value"}, true},
        {ComputeType::Smooth, "smooth", {"value"}, true}, {ComputeType::Total, "total", {"value"}, true},
        {ComputeType::Policy, "policy", {}, false}, {ComputeType::SetPresent, "set_present", {"value"}, false},
        {ComputeType::SetCount, "set_count", {"value"}, false}, {ComputeType::SetSum, "set_sum", {"value"}, true},
        {ComputeType::SetMean, "set_mean", {"value"}, true}, {ComputeType::SetMinimum, "set_min", {"value"}, true},
        {ComputeType::SetMaximum, "set_max", {"value"}, true}, {ComputeType::SetNearest, "set_nearest", {"value", "distance"}, true}};
    return rules;
}

/** @brief It reads a set and gives values of the agent. */
bool GathersEntities(ComputeType type) noexcept
{
    return type >= ComputeType::SetCount && type <= ComputeType::SetNearest;
}
bool HasOtherwise(ComputeType type) noexcept
{
    return type >= ComputeType::SetMean && type <= ComputeType::SetNearest;
}

/** @brief A number, or a list of numbers. */
std::vector<double> ReadConstants(Json const& value, std::string const& path, ErrorReporter const& errors)
{
    if (!value.is_array()) return {detail::RequireFiniteNumber(value, path, errors)};
    if (value.empty() || value.size() > LargestValueCount) errors.Fail(path, "expected a number, or a list of numbers");
    std::vector<double> constants;
    for (Json const& number : value)
        constants.push_back(detail::RequireFiniteNumber(number, path + "[" + std::to_string(constants.size()) + "]", errors));
    return constants;
}

/** @brief What the inputs of a zone read. */
struct Sources final
{
    SignalCatalog const& catalog;
    char const* expected;
};

void ReadInput(Json const& node, std::string const& path, Sources const& sources, ComputeBlock& block, ErrorReporter const& errors)
{
    SignalCatalog const& catalog = sources.catalog;
    std::string const fromPath = ChildPath(path, "from");
    detail::RequireKnownKeys(node, {"type", "from"}, path, errors);
    if (!node.contains("from")) errors.Fail(fromPath, std::string("missing: ") + sources.expected);
    std::string const from = detail::RequireString(node.at("from"), fromPath, errors);
    SignalSpec const* const signal = catalog.Find(from);
    if (signal == nullptr && from.rfind("signal.", 0) == 0 && std::string_view(sources.expected).find("signal.") != std::string_view::npos)
        errors.Fail(fromPath, "the game describes no signal '" + from.substr(7) + "'");
    if (signal == nullptr) errors.Fail(fromPath, "nothing is called '" + from + "' here: expected " + sources.expected);
    if (signal->kind == SignalKind::Category)
        errors.Fail(fromPath, "signal '" + signal->name + "' is a category: no block of this version reads one");
    block.signal = static_cast<std::size_t>(signal - catalog.signals.data());
    block.size = signal->kind == SignalKind::Set ? signal->names.size() : signal->size;
    block.flag = signal->kind == SignalKind::Flag;
    block.capacity = signal->capacity;
    block.names = signal->names;
}

std::vector<std::string> PolicyNames(Json const& array, std::string const& path, ErrorReporter const& errors)
{
    if (!array.is_array() || array.empty() || array.size() > LargestValueCount)
        errors.Fail(path, "expected a non-empty list of at most " + std::to_string(LargestValueCount) + " names");
    std::vector<std::string> names;
    std::set<std::string> seen;
    for (Json const& item : array)
    {
        std::string const place = path + "[" + std::to_string(names.size()) + "]";
        names.push_back(detail::RequireIdentifier(item, place, errors));
        if (!seen.insert(names.back()).second) errors.Fail(place, "duplicate name '" + names.back() + "'");
    }
    return names;
}

/** @brief The declared ports let the editor check a drawing without loading weights. Opening the project checks the files. */
PolicySpec ReadPolicy(Json const& node, std::string const& path, ErrorReporter const& errors)
{
    detail::RequireKnownKeys(node, {"type", "model", "sha256", "inputs", "outputs", "every"}, path, errors);
    for (char const* key : {"model", "sha256", "inputs", "outputs"})
        if (!node.contains(key)) errors.Fail(ChildPath(path, key), "missing required key for a frozen policy");
    PolicySpec policy;
    policy.model = detail::RequireString(node.at("model"), path + ".model", errors);
    if (!IsPolicyName(policy.model))
        errors.Fail(path + ".model", "expected a folder identifier under policies/, never a path, device name or 'latest'");
    if (node.contains("every"))
        policy.every = static_cast<std::uint32_t>(detail::RequireSize(node.at("every"), path + ".every",
            std::numeric_limits<std::uint32_t>::max(), errors));

    Json const& files = node.at("sha256");
    detail::RequireObject(files, path + ".sha256", errors);
    detail::RequireKnownKeys(files, {"policy.ppokit", "network.json", "task.json", "compute.json"}, path + ".sha256", errors);
    for (char const* file : {"policy.ppokit", "network.json", "task.json"})
        if (!files.contains(file)) errors.Fail(path + ".sha256." + file, "missing SHA-256 of the frozen policy file");
    for (auto const& [file, value] : files.items())
    {
        std::string const key = path + ".sha256." + file;
        std::string const digest = detail::RequireString(value, key, errors);
        if (digest.size() != 64 || digest.find_first_not_of("0123456789abcdef") != std::string::npos)
            errors.Fail(key, "expected SHA-256 as 64 lowercase hexadecimal digits");
        policy.sha256.emplace(file, digest);
    }

    policy.outputs = PolicyNames(node.at("outputs"), path + ".outputs", errors);
    std::size_t remaining = LargestValueCount - policy.outputs.size();
    Json const& inputs = node.at("inputs");
    detail::RequireObject(inputs, path + ".inputs", errors);
    if (inputs.empty() || inputs.size() > LargestValueCount)
        errors.Fail(path + ".inputs", "expected the observation groups of the frozen policy, in order");
    for (auto const& [group, values] : inputs.items())
    {
        std::string const key = path + ".inputs." + group;
        if (!detail::IsIdentifier(group)) errors.Fail(key, "observation group names must be identifiers");
        if (values.is_array()) policy.featureNames.emplace(group, PolicyNames(values, key, errors));
        std::size_t const size = values.is_array() ? values.size() : detail::RequireSize(values, key, LargestValueCount, errors);
        if (size > remaining) errors.Fail(key, "the policy holds more than " + std::to_string(LargestValueCount) + " values");
        remaining -= size;
        policy.inputs.emplace_back(group, size);
    }
    return policy;
}

/** @brief A block without its wires: its ports hold their constants. */
ComputeBlock ReadBlock(std::string const& name, Json const& node, std::string const& path, Sources const& sources,
    ErrorReporter const& errors)
{
    detail::RequireObject(node, path, errors);
    std::string const typePath = ChildPath(path, "type");
    if (!node.contains("type")) errors.Fail(typePath, "missing, e.g. \"input\" or \"range\"");
    std::string const type = detail::RequireString(node.at("type"), typePath, errors);
    auto const rule = std::find_if(Rules().begin(), Rules().end(), [&](Rule const& candidate) { return type == candidate.name; });
    if (rule == Rules().end())
    {
        std::string accepted;
        for (Rule const& known : Rules()) accepted += (accepted.empty() ? "" : ", ") + std::string(known.name);
        errors.Fail(typePath, "unknown block '" + type + "' (accepted: " + accepted + ")");
    }
    ComputeBlock block;
    block.name = name;
    block.type = rule->type;
    if (block.type == ComputeType::Input)
    {
        ReadInput(node, path, sources, block, errors);
        return block;
    }
    if (block.type == ComputeType::Policy)
    {
        block.policy = ReadPolicy(node, path, errors);
        block.size = block.policy->outputs.size();
        for (auto const& input : block.policy->inputs) block.ports.push_back({input.first, std::nullopt, {}});
        return block;
    }
    std::set<std::string> keys{"type"};
    if (block.type == ComputeType::Select) keys.insert(node.contains("names") ? "names" : "indices");
    if (HasOtherwise(block.type)) keys.insert("otherwise");
    if (block.type == ComputeType::Delay) keys.insert("steps");
    if (block.type == ComputeType::Smooth) keys.insert("keep");
    if (rule->computes) keys.insert("precision");
    if (rule->computes) keys.insert(rule->ports.begin(), rule->ports.end());
    detail::RequireKnownKeys(node, keys, path, errors);
    for (char const* port : rule->ports)
    {
        block.ports.push_back({port, std::nullopt, {}});
        if (rule->computes && node.contains(port))
            block.ports.back().constants = ReadConstants(node.at(port), ChildPath(path, port), errors);
    }
    if (node.contains("precision"))
    {
        Json const& precision = node.at("precision");
        if (precision != "float" && precision != "double") errors.Fail(ChildPath(path, "precision"), "expected \"double\" or \"float\"");
        block.single = precision == "float";
        for (ComputePort const& port : block.ports)
            for (double const constant : port.constants)
                if (block.single && std::fabs(constant) > static_cast<double>(std::numeric_limits<float>::max()))
                    errors.Fail(ChildPath(path, port.name), "too large for \"precision\": \"float\"");
    }
    if (node.contains("otherwise"))
    {
        std::string const otherwisePath = ChildPath(path, "otherwise");
        block.otherwise = detail::RequireFiniteNumber(node.at("otherwise"), otherwisePath, errors);
        if (block.single && std::fabs(block.otherwise) > static_cast<double>(std::numeric_limits<float>::max()))
            errors.Fail(otherwisePath, "too large for \"precision\": \"float\"");
    }
    if (node.contains("steps"))
    {
        std::string const stepsPath = ChildPath(path, "steps");
        double const steps = detail::RequireFiniteNumber(node.at("steps"), stepsPath, errors);
        if (steps < 1.0 || steps > static_cast<double>(LongestDelay) || steps != std::floor(steps))
            errors.Fail(stepsPath, "expected a whole number of steps, from 1 to " + std::to_string(LongestDelay));
        block.steps = static_cast<std::size_t>(steps);
    }
    if (block.type == ComputeType::Smooth)
    {
        std::string const keepPath = ChildPath(path, "keep");
        if (!node.contains("keep")) errors.Fail(keepPath, "missing: the part of its last value it keeps, e.g. 0.9");
        block.keep = detail::RequireFiniteNumber(node.at("keep"), keepPath, errors);
        if (block.keep < 0.0 || block.keep >= 1.0) errors.Fail(keepPath, "expected a number from 0 to less than 1");
    }
    if (block.type == ComputeType::Select && node.contains("names"))
    {
        std::string const namesPath = ChildPath(path, "names");
        if (!node.at("names").is_array() || node.at("names").empty() || node.at("names").size() > LargestValueCount)
            errors.Fail(namesPath, "expected the list of the values kept, e.g. [\"x\", \"y\"]");
        for (Json const& name : node.at("names"))
            block.names.push_back(detail::RequireString(name, namesPath + "[" + std::to_string(block.names.size()) + "]", errors));
    }
    else if (block.type == ComputeType::Select)
    {
        std::string const indicesPath = ChildPath(path, "indices");
        if (!node.contains("indices") || !node.at("indices").is_array() || node.at("indices").empty()
            || node.at("indices").size() > LargestValueCount)
            errors.Fail(indicesPath, "expected the list of the values kept, numbered from 0");
        for (Json const& index : node.at("indices"))
        {
            std::string const indexPath = indicesPath + "[" + std::to_string(block.indices.size()) + "]";
            try
            {
                block.indices.push_back(detail::CountOf<std::uint32_t>(index));
            }
            catch (Json::type_error const&)
            {
                errors.Fail(indexPath, "expected a whole number, from 0");
            }
        }
    }
    return block;
}

/** @brief The port an edge goes to. A concat gets the ports it is given: in1, in2... */
ComputePort& PortOf(ComputeBlock& block, std::string const& port, std::string const& path, ErrorReporter const& errors)
{
    if (block.type == ComputeType::Input) errors.Fail(path, "node '" + block.name + "' is an input and has no input port");
    if (block.type == ComputeType::Concat)
    {
        for (std::size_t number = 1; number <= LargestBlockCount; ++number)
        {
            if (port != "in" + std::to_string(number)) continue;
            while (block.ports.size() < number) block.ports.push_back({"in" + std::to_string(block.ports.size() + 1), std::nullopt, {}});
            return block.ports[number - 1];
        }
        errors.Fail(path, "a concat reads its ports in1, in2...: write \"" + block.name + ".in1\"");
    }
    std::string names;
    ComputePort* open = nullptr;
    std::size_t opened = 0;
    for (ComputePort& candidate : block.ports)
    {
        if (candidate.name == port) return candidate;
        names += (names.empty() ? "" : ", ") + candidate.name;
        if (candidate.constants.empty())
        {
            open = &candidate;
            ++opened;
        }
    }
    if (!port.empty()) errors.Fail(path, "node '" + block.name + "' has no port '" + port + "' (its ports: " + names + ")");
    if (opened != 1) errors.Fail(path, "say which port of '" + block.name + "': " + names);
    return *open;
}

void ReadEdges(Json const& zone, std::string const& zonePath, std::map<std::string, std::size_t> const& index,
    std::vector<ComputeBlock>& blocks, ErrorReporter const& errors)
{
    std::string const edgesPath = ChildPath(zonePath, "edges");
    if (!zone.contains("edges") || !zone.at("edges").is_array()) errors.Fail(edgesPath, "missing, e.g. [[\"source\", \"target.port\"], ...]");
    std::size_t position = 0;
    for (Json const& edge : zone.at("edges"))
    {
        std::string const path = edgesPath + "[" + std::to_string(position++) + "]";
        if (!edge.is_array() || edge.size() != 2 || !edge[0].is_string() || !edge[1].is_string())
            errors.Fail(path, "expected [\"source\", \"target\"] or [\"source\", \"target.port\"]");
        std::string const source = edge[0].get<std::string>();
        std::string const target = edge[1].get<std::string>();
        std::size_t const dot = target.find('.');
        auto const from = index.find(source);
        auto const to = index.find(target.substr(0, dot));
        if (from == index.end()) errors.Fail(path, "unknown source node '" + source + "' (a source has no port)");
        if (to == index.end()) errors.Fail(path, "unknown target node '" + target.substr(0, dot) + "'");
        ComputePort& port = PortOf(blocks[to->second], dot == std::string::npos ? std::string() : target.substr(dot + 1), path, errors);
        if (port.source) errors.Fail(path, "port '" + port.name + "' of '" + to->first + "' already has an edge");
        if (!port.constants.empty()) errors.Fail(path, "port '" + port.name + "' of '" + to->first + "' already has a constant");
        port.source = from->second;
    }
}

/** @brief Each block after those it reads; the order of the file otherwise. */
std::vector<std::size_t> Order(std::vector<ComputeBlock> const& blocks, std::string const& zonePath, ErrorReporter const& errors)
{
    std::vector<std::size_t> waiting(blocks.size(), 0);
    std::vector<std::vector<std::size_t>> readers(blocks.size());
    std::set<std::size_t> ready;
    for (std::size_t block = 0; block < blocks.size(); ++block)
    {
        for (ComputePort const& port : blocks[block].ports)
        {
            if (!port.source) continue;
            readers[*port.source].push_back(block);
            ++waiting[block];
        }
        if (waiting[block] == 0) ready.insert(block);
    }
    std::vector<std::size_t> order;
    while (!ready.empty())
    {
        std::size_t const block = *ready.begin();
        ready.erase(ready.begin());
        order.push_back(block);
        for (std::size_t const reader : readers[block])
            if (--waiting[reader] == 0) ready.insert(reader);
    }
    if (order.size() < blocks.size())
    {
        std::string cycle;
        for (std::size_t block = 0; block < blocks.size(); ++block)
            if (waiting[block] != 0) cycle += (cycle.empty() ? "'" : ", '") + blocks[block].name + "'";
        errors.Fail(ChildPath(zonePath, "edges"), "cycle between nodes " + cycle);
    }
    return order;
}

/** @brief Gives `block` the entities of one it reads, once: those of two sets do not go together. */
void TakeEntities(ComputeBlock& block, ComputeBlock const& source, std::vector<ComputeBlock> const& blocks, std::string const& path,
    ErrorReporter const& errors)
{
    if (block.entities && blocks[*block.entities].signal != blocks[*source.entities].signal)
        errors.Fail(path, "the entities of '" + blocks[*source.entities].name + "' are not those of '" + blocks[*block.entities].name
                + "': a block reads one set");
    block.entities = source.entities;
    block.capacity = source.capacity;
}

/** @brief The indices of a select written with the names of a set. */
void KeepNamed(ComputeBlock& block, ComputeBlock const& source, std::string const& path, ErrorReporter const& errors)
{
    for (std::size_t kept = 0; kept < block.names.size(); ++kept)
    {
        std::string const namePath = ChildPath(path, "names") + "[" + std::to_string(kept) + "]";
        if (!source.entities) errors.Fail(ChildPath(path, "names"), "for the values of a set: use \"indices\"");
        auto const found = std::find(source.names.begin(), source.names.end(), block.names[kept]);
        if (found == source.names.end()) errors.Fail(namePath, "'" + source.name + "' has no value '" + block.names[kept] + "'");
        block.indices.push_back(static_cast<std::size_t>(found - source.names.begin()));
    }
}

/** @brief The size of a block from those it reads, which are known. `budget` counts the values of the whole file. */
void InferSize(ComputeBlock& block, std::vector<ComputeBlock> const& blocks, std::string const& path, std::size_t& budget,
    ErrorReporter const& errors)
{
    if (block.type == ComputeType::Input)
    {
        if (block.capacity != 0) block.entities = blocks.size();
        return;
    }
    if (block.type == ComputeType::Concat && block.ports.empty()) errors.Fail(path, "a concat reads at least one node");
    std::size_t widest = 1;
    std::size_t total = 0;
    bool wired = false;
    bool flags = true;
    std::vector<std::size_t> sizes;
    ComputeBlock const* widestBlock = nullptr;
    for (ComputePort const& port : block.ports)
    {
        std::string const portPath = ChildPath(path, port.name);
        if (!port.source && block.policy) errors.Fail(portPath, "wire this observation group to the frozen policy");
        if (!port.source && port.constants.empty()) errors.Fail(portPath, "this port reads nothing: give it an edge or a constant");
        wired = wired || port.source;
        sizes.push_back(port.source ? blocks[*port.source].size : port.constants.size());
        flags = flags && port.source && blocks[*port.source].flag;
        total += sizes.back();
        widest = std::max(widest, sizes.back());
        if (!port.source) continue;
        ComputeBlock const& source = blocks[*port.source];
        if (widestBlock == nullptr || source.size > widestBlock->size) widestBlock = &source;
        if (source.entities) TakeEntities(block, source, blocks, portPath, errors);
    }
    if (!wired) errors.Fail(path, "reads constants only: write its result where it is used");
    auto const requireSize = [&](std::size_t port, std::size_t size) {
        if (sizes[port] != size)
            errors.Fail(ChildPath(path, block.ports[port].name),
                std::to_string(size) + (size == 1 ? " value is" : " values are") + " expected, " + std::to_string(sizes[port]) + " given");
    };
    if (block.type >= ComputeType::SetPresent)
        for (ComputePort const& port : block.ports)
            if (!port.source || !blocks[*port.source].entities) errors.Fail(ChildPath(path, port.name), "expected a set of entities");
    if (Remembers(block.type) && block.entities)
        errors.Fail(path, "remembers one value, and an entity may change its place at any step: gather the set first, e.g. with a set_mean");
    switch (block.type)
    {
    case ComputeType::Policy:
        for (std::size_t port = 0; port < sizes.size(); ++port) requireSize(port, block.policy->inputs[port].second);
        break;
    case ComputeType::Concat:
        block.size = total;
        block.flag = flags;
        for (ComputePort const& port : block.ports)
        {
            std::vector<std::string> const& names = blocks[*port.source].names;
            if (names.size() == blocks[*port.source].size) block.names.insert(block.names.end(), names.begin(), names.end());
        }
        if (block.names.size() != total || std::set<std::string>(block.names.begin(), block.names.end()).size() != total) block.names.clear();
        break;
    case ComputeType::SetPresent:
        block.size = 1;
        block.flag = true;
        break;
    case ComputeType::SetCount:
        block.size = 1;
        break;
    case ComputeType::SetNearest:
        requireSize(1, 1);
        [[fallthrough]];
    case ComputeType::SetSum:
    case ComputeType::SetMean:
    case ComputeType::SetMinimum:
    case ComputeType::SetMaximum:
        block.size = sizes[0];
        block.names = blocks[*block.ports[0].source].names;
        break;
    case ComputeType::Select:
        KeepNamed(block, blocks[*block.ports[0].source], path, errors);
        for (std::size_t place = 0; place < block.indices.size(); ++place)
            if (block.indices[place] >= sizes[0])
                errors.Fail(ChildPath(path, "indices") + "[" + std::to_string(place) + "]",
                    "the input has " + std::to_string(sizes[0]) + " values, numbered from 0");
        block.size = block.indices.size();
        block.flag = flags;
        block.names.clear();
        for (std::size_t const index : block.indices)
            if (blocks[*block.ports[0].source].names.size() == sizes[0]) block.names.push_back(blocks[*block.ports[0].source].names[index]);
        break;
    case ComputeType::Length:
        block.size = 1;
        break;
    case ComputeType::Dot:
        for (std::size_t port = 0; port < sizes.size(); ++port)
            if (sizes[port] != 1) requireSize(port, widest);
        block.size = 1;
        break;
    case ComputeType::ToBodyFrame:
        requireSize(0, 3);
        for (std::size_t angle = 1; angle < 4; ++angle) requireSize(angle, 1);
        block.size = 3;
        block.names = {"forward", "right", "up"};
        break;
    default:
        for (std::size_t port = 0; port < sizes.size(); ++port)
            if (sizes[port] != 1) requireSize(port, widest);
        block.size = widest;
        if (widestBlock->size == widest) block.names = widestBlock->names;
        block.flag = block.type == ComputeType::Less || block.type == ComputeType::Greater;
        break;
    }
    if (block.type == ComputeType::Range || block.type == ComputeType::Clamp)
    {
        // Bounds that come from the game are its own affair; those written here are read now.
        std::vector<double> const& low = block.ports[1].constants;
        std::vector<double> const& high = block.ports[2].constants;
        for (std::size_t index = 0; !low.empty() && !high.empty() && index < widest; ++index)
            if (!(low[low.size() == 1 ? 0 : index] < high[high.size() == 1 ? 0 : index]))
                errors.Fail(ChildPath(path, "maximum"), "must be greater than the minimum");
    }
    if (block.type == ComputeType::If)
    {
        auto const isFlag = [&](std::size_t port) { return block.ports[port].source && blocks[*block.ports[port].source].flag; };
        if (!isFlag(0)) errors.Fail(ChildPath(path, "condition"), "expected a flag: a flag of the game, less or greater");
        block.flag = isFlag(1) && isFlag(2);
    }
    if (Remembers(block.type)) budget += block.size * block.steps;
    budget += (total + block.size) * std::max<std::size_t>(1, block.capacity);
    if (GathersEntities(block.type))
    {
        block.entities.reset();
        block.capacity = 0;
    }
    if (budget > LargestValueCount) errors.Fail(path, "the computation holds more than " + std::to_string(LargestValueCount) + " values");
}

std::vector<ComputeBlock> ReadBlocks(Json const& zone, std::string const& zonePath, Sources const& sources, ErrorReporter const& errors)
{
    std::string const nodesPath = ChildPath(zonePath, "nodes");
    if (!zone.contains("nodes")) errors.Fail(nodesPath, "missing (an object of named nodes)");
    detail::RequireObject(zone.at("nodes"), nodesPath, errors);
    if (zone.at("nodes").size() > LargestBlockCount) errors.Fail(nodesPath, "at most " + std::to_string(LargestBlockCount) + " nodes");
    std::vector<ComputeBlock> written;
    std::map<std::string, std::size_t> index;
    for (auto const& [name, node] : zone.at("nodes").items())
    {
        std::string const path = ChildPath(nodesPath, name);
        if (!detail::IsIdentifier(name)) errors.Fail(path, "node names are identifiers (letters, digits, '_')");
        index[name] = written.size();
        written.push_back(ReadBlock(name, node, path, sources, errors));
        if (written.back().policy && zonePath != "observation")
            errors.Fail(path, "a frozen policy is read by the observation alone: show its values there");
    }
    ReadEdges(zone, zonePath, index, written, errors);

    std::vector<std::size_t> const order = Order(written, zonePath, errors);
    std::vector<std::size_t> place(written.size());
    for (std::size_t position = 0; position < order.size(); ++position) place[order[position]] = position;
    std::vector<ComputeBlock> blocks;
    std::vector<bool> readsPolicy;
    std::size_t budget = 0;
    for (std::size_t const from : order)
    {
        ComputeBlock block = std::move(written[from]);
        std::string const path = ChildPath(nodesPath, block.name);
        bool upstream = false;
        for (ComputePort& port : block.ports)
        {
            if (!port.source) continue;
            port.source = place[*port.source];
            upstream = upstream || readsPolicy[*port.source];
        }
        if (block.policy && upstream) errors.Fail(path, "a frozen policy cannot read another policy, even through other blocks");
        readsPolicy.push_back(upstream || block.policy.has_value());
        InferSize(block, blocks, path, budget, errors);
        blocks.push_back(std::move(block));
    }
    return blocks;
}

/** @brief The block of one value a field reads: "node", or "node.2" for the third value of a vector. */
std::size_t ValueOf(std::string const& source, std::string const& path, std::vector<ComputeBlock>& blocks,
    std::map<std::string, std::size_t>& places, ErrorReporter const& errors)
{
    auto const find = [&blocks, &places](std::string const& name) {
        auto const found = places.find(name);
        return found == places.end() ? blocks.size() : found->second;
    };
    std::size_t const dot = source.find('.');
    std::string const node = source.substr(0, dot);
    std::size_t const from = find(node);
    if (from == blocks.size()) errors.Fail(path, "unknown node '" + node + "'");
    std::size_t const size = blocks[from].size;
    if (dot == std::string::npos)
    {
        if (size != 1)
            errors.Fail(path, "node '" + node + "' gives " + std::to_string(size) + " values: say which one, \"" + node + ".0\" for the first");
        return from;
    }
    std::string const digits = source.substr(dot + 1);
    std::size_t value = 0;
    std::vector<std::string> const& names = blocks[from].names;
    auto const named = std::find(names.begin(), names.end(), digits);
    bool const presence = blocks[from].entities && digits == "present";
    if (presence || (blocks[from].entities && named != names.end()))
    {
        if (std::size_t const known = find(source); known != blocks.size()) return known;
        ComputeBlock block;
        block.name = source;
        block.type = presence ? ComputeType::SetPresent : ComputeType::Select;
        if (!presence) block.indices = {static_cast<std::size_t>(named - names.begin())};
        block.ports.push_back({"value", from, {}});
        block.flag = presence || blocks[from].flag;
        block.entities = blocks[from].entities;
        block.capacity = blocks[from].capacity;
        blocks.push_back(std::move(block));
        places.emplace(source, blocks.size() - 1);
        return blocks.size() - 1;
    }
    auto const read = std::from_chars(digits.data(), digits.data() + digits.size(), value);
    if (read.ec != std::errc{} || read.ptr != digits.data() + digits.size() || std::to_string(value) != digits || value >= size)
        errors.Fail(path, "node '" + node + "' gives " + std::to_string(size) + (size == 1 ? " value" : " values") + ", numbered from 0: \"" + node + ".0\"");
    std::size_t const known = find(source);
    if (known != blocks.size()) return known;
    // The same as a select of one value. No node of the file has a dot in its name.
    ComputeBlock block;
    block.name = source;
    block.type = ComputeType::Select;
    block.indices = {value};
    block.ports.push_back({"value", from, {}});
    block.flag = blocks[from].flag;
    block.entities = blocks[from].entities;
    block.capacity = blocks[from].capacity;
    blocks.push_back(std::move(block));
    places.emplace(source, blocks.size() - 1);
    return blocks.size() - 1;
}

/** @brief Whether the group is a set, from its fields: whose entities, and which field says who is there. */
void ReadEntities(ComputeGroup& group, std::vector<ComputeBlock> const& blocks, std::string const& fieldsPath, ErrorReporter const& errors)
{
    for (std::size_t field = 0; field < group.fields.size(); ++field)
    {
        ComputeBlock const& block = blocks[group.fields[field].block];
        if (!block.entities) continue;
        std::string const path = ChildPath(fieldsPath, group.fields[field].name);
        if (group.entities && blocks[*group.entities].signal != blocks[*block.entities].signal)
            errors.Fail(path, "the entities of '" + blocks[*block.entities].name + "' are not those of '" + blocks[*group.entities].name
                    + "': a group holds one set");
        group.entities = block.entities;
        group.capacity = block.capacity;
        if (block.type != ComputeType::SetPresent) continue;
        if (group.mask) errors.Fail(path, "the presence is already the value '" + group.fields[*group.mask].name + "'");
        group.mask = field;
    }
}

ComputeGroup ReadGroup(std::string const& name, Json const& value, std::string const& path, std::vector<ComputeBlock>& blocks,
    std::map<std::string, std::size_t>& places, TaskSchema const& task, ErrorReporter const& errors)
{
    auto const& groups = task.observation.groups;
    auto const found = std::find_if(groups.begin(), groups.end(), [&](ObservationGroup const& group) { return group.name == name; });
    bool const written = found != groups.end();
    ComputeGroup group;
    group.name = name;
    if (value == "native")
    {
        if (!written) errors.Fail(path, "the game writes no group '" + name + "' (task.json)");
        group.native = true;
        return group;
    }
    detail::RequireObject(value, path, errors);
    detail::RequireKnownKeys(value, {"fields", "replaces"}, path, errors);
    std::string const replacesPath = ChildPath(path, "replaces");
    if (value.contains("replaces"))
    {
        if (!value.at("replaces").is_boolean()) errors.Fail(replacesPath, "expected true or false");
        group.replaces = value.at("replaces").get<bool>();
    }
    if (written && !group.replaces)
        errors.Fail(path, "the game writes this group too (task.json): write \"native\" to keep it, or \"replaces\": true to compute it");
    if (!written && group.replaces) errors.Fail(replacesPath, "the game writes no group '" + name + "' to replace (task.json)");
    std::string const fieldsPath = ChildPath(path, "fields");
    if (!value.contains("fields")) errors.Fail(fieldsPath, "missing (an object: the name of each value, and its node)");
    detail::RequireObject(value.at("fields"), fieldsPath, errors);
    if (value.at("fields").empty()) errors.Fail(fieldsPath, "a group has at least one value");
    for (auto const& [field, node] : value.at("fields").items())
    {
        std::string const fieldPath = ChildPath(fieldsPath, field);
        if (!detail::IsIdentifier(field)) errors.Fail(fieldPath, "the names of the values are identifiers (letters, digits, '_')");
        std::string const source = detail::RequireString(node, fieldPath, errors);
        if (source.empty()) errors.Fail(fieldPath, "this value reads nothing: wire a block to it");
        group.fields.push_back({field, ValueOf(source, fieldPath, blocks, places, errors)});
    }
    ReadEntities(group, blocks, fieldsPath, errors);
    if (group.entities && !group.mask && (!written || (found->isSet && found->maskFeature)))
        errors.Fail(fieldsPath, "a set says who is there: add a value that reads \"" + blocks[*group.entities].name + ".present\"");
    if (!written) return group;
    if (found->isSet && !group.entities) errors.Fail(path, "the game writes a set of entities here: its values come from a set");
    if (!found->isSet && group.entities) errors.Fail(path, "the game writes the values of the agent here, not a set of entities");
    if (found->isSet && group.capacity != found->capacity)
        errors.Fail(path, "the game writes " + std::to_string(found->capacity) + " entities here, and '" + blocks[*group.entities].name + "' has "
                + std::to_string(group.capacity));
    if (group.fields.size() != found->features)
        errors.Fail(fieldsPath, "the game writes " + std::to_string(found->features) + " values in this group, not " + std::to_string(group.fields.size()));
    for (std::size_t feature = 0; feature < found->featureNames.size(); ++feature)
        if (group.fields[feature].name != found->featureNames[feature])
            errors.Fail(ChildPath(fieldsPath, group.fields[feature].name),
                "value " + std::to_string(feature + 1) + " of this group is '" + found->featureNames[feature] + "' in task.json");
    if (group.mask != found->maskFeature)
        errors.Fail(ChildPath(fieldsPath, group.fields[group.mask ? *group.mask : *found->maskFeature].name),
            found->maskFeature ? "value " + std::to_string(*found->maskFeature + 1) + " of this group is the presence in task.json"
                               : "the set of task.json has no presence");
    return group;
}

/** @brief The signals the blocks read, in the order of the catalog; the inputs then point into them. */
std::vector<SignalSpec> SignalsRead(std::vector<ComputeBlock>& blocks, std::vector<std::size_t> const& outputs,
    SignalCatalog const& catalog, std::string const& zonePath, char const* reader, ErrorReporter const& errors)
{
    std::vector<bool> used(blocks.size(), false);
    for (ComputeBlock const& block : blocks)
        for (ComputePort const& port : block.ports)
            if (port.source) used[*port.source] = true;
    for (std::size_t const output : outputs) used[output] = true;
    std::set<std::size_t> read;
    for (std::size_t block = 0; block < blocks.size(); ++block)
    {
        if (!used[block])
            errors.Fail(zonePath + ".nodes." + blocks[block].name,
                std::string("output is not used by any node or ") + reader + ": wire it, or remove the block");
        if (blocks[block].type == ComputeType::Input) read.insert(blocks[block].signal);
    }
    std::vector<SignalSpec> signals;
    std::map<std::size_t, std::size_t> place;
    for (std::size_t const signal : read)
    {
        place[signal] = signals.size();
        signals.push_back(catalog.signals[signal]);
    }
    for (ComputeBlock& block : blocks)
        if (block.type == ComputeType::Input) block.signal = place.at(block.signal);
    return signals;
}

/** @brief One more input for the blocks that remember: whether there was a step before, then what each of them kept. */
void AddMemory(std::vector<ComputeBlock>& blocks, std::vector<SignalSpec>& signals, std::vector<ZoneInput>& inputs)
{
    SignalSpec memory;
    memory.name = MemorySignal;
    memory.kind = SignalKind::Vector;
    for (ComputeBlock& block : blocks)
    {
        if (!Remembers(block.type)) continue;
        block.signal = signals.size();
        block.memory = memory.size;
        memory.size += block.size * block.steps;
    }
    if (memory.size == 1) return;
    signals.push_back(std::move(memory));
    ZoneInput input;
    input.moment = InputMoment::Memory;
    input.name = MemorySignal;
    inputs.push_back(std::move(input));
}

ZoneInput InputOf(SignalSpec const& signal, TaskSchema const& task)
{
    static std::map<std::string, InputMoment> const moments{{"signal", InputMoment::Now}, {"before", InputMoment::Before},
        {"after", InputMoment::After}, {"action", InputMoment::Action}, {"command", InputMoment::Command},
        {"previous", InputMoment::Previous}, {"episode", InputMoment::Start}, {"end", InputMoment::End}};
    std::size_t const dot = signal.name.find('.');
    ZoneInput input;
    input.name = signal.name.substr(dot + 1);
    input.moment = moments.at(signal.name.substr(0, dot));
    if (input.moment != InputMoment::Action && input.moment != InputMoment::Command && input.moment != InputMoment::Previous) return input;
    for (ActionGroup const& group : task.actions)
        for (std::size_t component = 0; component < group.Size(); ++component)
            if (group.componentNames[component] == input.name) input.component = group.offset + component;
    return input;
}

ComputeActions ReadActions(Json const& zone, SignalCatalog const& game, TaskSchema const& task, ErrorReporter const& errors)
{
    ComputeActions actions;
    detail::RequireObject(zone, "actions", errors);
    if (zone.empty()) return actions;
    detail::RequireKnownKeys(zone, {"nodes", "edges", "commands"}, "actions", errors);
    SignalCatalog const catalog = ActionCatalog(game, task);
    actions.blocks = ReadBlocks(zone, "actions",
        {catalog, "\"action.<name>\", \"previous.<name>\", \"signal.<name>\" or \"episode.start\""}, errors);
    std::string const commandsPath = "actions.commands";
    if (!zone.contains("commands")) errors.Fail(commandsPath, "missing, e.g. { \"throttle\": \"limited\" }");
    detail::RequireObject(zone.at("commands"), commandsPath, errors);
    std::map<std::string, std::size_t> places;
    for (std::size_t block = 0; block < actions.blocks.size(); ++block) places.emplace(actions.blocks[block].name, block);
    std::vector<std::size_t> outputs;
    for (auto const& [name, node] : zone.at("commands").items())
    {
        std::string const path = ChildPath(commandsPath, name);
        ComputeCommand command;
        command.name = name;
        ActionGroup const* group = nullptr;
        for (ActionGroup const& candidate : task.actions)
            for (std::size_t component = 0; component < candidate.Size(); ++component)
                if (candidate.componentNames[component] == name)
                {
                    group = &candidate;
                    command.component = candidate.offset + component;
                }
        if (group == nullptr) errors.Fail(path, "task.json has no action '" + name + "'");
        if (group->head != ActionHead::Gaussian) errors.Fail(path, "only a continuous action can be changed: this one is a choice");
        std::string const from = detail::RequireString(node, path, errors);
        if (from.empty()) errors.Fail(path, "this command reads nothing: wire a block to it");
        command.block = ValueOf(from, path, actions.blocks, places, errors);
        if (actions.blocks[command.block].entities)
            errors.Fail(path, "'" + from + "' gives a value for each entity: gather them first, e.g. with a set_sum");
        outputs.push_back(command.block);
        actions.commands.push_back(std::move(command));
    }
    actions.signals = SignalsRead(actions.blocks, outputs, catalog, "actions", "command", errors);
    for (SignalSpec const& signal : actions.signals) actions.inputs.push_back(InputOf(signal, task));
    AddMemory(actions.blocks, actions.signals, actions.inputs);
    return actions;
}

ComputeRewards ReadRewards(Json const& zone, SignalCatalog const& game, TaskSchema const& task, ErrorReporter const& errors)
{
    ComputeRewards rewards;
    detail::RequireObject(zone, "rewards", errors);
    if (zone.empty()) return rewards;
    detail::RequireKnownKeys(zone, {"nodes", "edges", "channels"}, "rewards", errors);
    SignalCatalog const catalog = RewardCatalog(game, task);
    rewards.blocks = ReadBlocks(zone, "rewards",
        {catalog, "\"before.<signal>\", \"after.<signal>\", \"action.<name>\", \"command.<name>\", \"previous.<name>\", \"end.terminated\" or \"end.truncated\""},
        errors);
    for (ComputeBlock const& block : rewards.blocks)
        if (Remembers(block.type))
            errors.Fail("rewards.nodes." + block.name, "a reward remembers nothing: read \"before.<signal>\", or show the value in the observation");
    std::string const channelsPath = "rewards.channels";
    if (!zone.contains("channels")) errors.Fail(channelsPath, "missing, e.g. { \"Speed\": { \"from\": \"speed\", \"weight\": 1 } }");
    detail::RequireObject(zone.at("channels"), channelsPath, errors);
    if (zone.at("channels").size() > LargestBlockCount) errors.Fail(channelsPath, "at most " + std::to_string(LargestBlockCount) + " rewards");
    std::map<std::string, std::size_t> places;
    for (std::size_t block = 0; block < rewards.blocks.size(); ++block) places.emplace(rewards.blocks[block].name, block);
    std::vector<std::size_t> outputs;
    for (auto const& [name, value] : zone.at("channels").items())
    {
        std::string const path = ChildPath(channelsPath, name);
        if (!detail::IsIdentifier(name)) errors.Fail(path, "reward names are identifiers (letters, digits, '_'); put free text in \"label\"");
        detail::RequireObject(value, path, errors);
        detail::RequireKnownKeys(value, {"from", "replaces", "label", "weight", "potential"}, path, errors);
        ComputeReward channel;
        channel.name = name;
        if (value.contains("replaces"))
        {
            if (!value.at("replaces").is_boolean()) errors.Fail(ChildPath(path, "replaces"), "expected true or false");
            channel.replaces = value.at("replaces").get<bool>();
        }
        bool const written = std::any_of(task.rewards.begin(), task.rewards.end(), [&name](RewardChannel const& known) { return known.name == name; });
        if (written && !channel.replaces)
            errors.Fail(path, "the game gives this reward too (task.json): write \"replaces\": true to compute it, or take another name");
        if (!written && channel.replaces) errors.Fail(ChildPath(path, "replaces"), "the game gives no reward '" + name + "' to replace (task.json)");
        for (char const* key : {"label", "weight", "potential"})
            if (channel.replaces && value.contains(key)) errors.Fail(ChildPath(path, key), "task.json says it for a reward of the game: remove it here");
        channel.label = value.contains("label") ? detail::RequireString(value.at("label"), ChildPath(path, "label"), errors) : name;
        if (channel.label.empty()) errors.Fail(ChildPath(path, "label"), "expected a non-empty string");
        if (value.contains("weight")) channel.weight = detail::RequireFiniteNumber(value.at("weight"), ChildPath(path, "weight"), errors);
        if (value.contains("potential"))
        {
            if (!value.at("potential").is_boolean()) errors.Fail(ChildPath(path, "potential"), "expected true or false");
            channel.potential = value.at("potential").get<bool>();
        }
        std::string const fromPath = ChildPath(path, "from");
        if (!value.contains("from")) errors.Fail(fromPath, "missing: the node that gives the points");
        std::string const from = detail::RequireString(value.at("from"), fromPath, errors);
        if (from.empty()) errors.Fail(fromPath, "this reward reads nothing: wire a block to it");
        channel.block = ValueOf(from, fromPath, rewards.blocks, places, errors);
        if (rewards.blocks[channel.block].entities)
            errors.Fail(fromPath, "'" + from + "' gives a value for each entity: gather them first, e.g. with a set_sum");
        outputs.push_back(channel.block);
        rewards.channels.push_back(std::move(channel));
    }
    rewards.signals = SignalsRead(rewards.blocks, outputs, catalog, "rewards", "reward", errors);
    for (SignalSpec const& signal : rewards.signals) rewards.inputs.push_back(InputOf(signal, task));
    return rewards;
}

} // namespace

bool Remembers(ComputeType type) noexcept
{
    return type == ComputeType::Delay || type == ComputeType::Change || type == ComputeType::Smooth || type == ComputeType::Total;
}

bool IsPolicyName(std::string const& name)
{
    if (!detail::IsIdentifier(name)) return false;
    std::string lower = name;
    for (char& c : lower)
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    if (lower == "latest" || lower == "con" || lower == "prn" || lower == "aux" || lower == "nul") return false;
    return !(lower.size() == 4 && (lower.compare(0, 3, "com") == 0 || lower.compare(0, 3, "lpt") == 0)
        && lower[3] >= '1' && lower[3] <= '9');
}

PolicySpec ParsePolicy(std::string_view text)
{
    ErrorReporter const errors("compute.json");
    Json const node = detail::ParseRootObject(text, errors);
    if (!node.contains("type") || node.at("type") != "policy") errors.Fail("type", "expected a policy block");
    return ReadPolicy(node, "policy", errors);
}

char const* ComputeTypeName(ComputeType type) noexcept
{
    for (Rule const& rule : Rules())
        if (rule.type == type) return rule.name;
    return "";
}

std::optional<ComputeType> ComputeTypeFromName(std::string_view name) noexcept
{
    for (Rule const& rule : Rules())
        if (name == rule.name) return rule.type;
    return std::nullopt;
}

std::vector<std::string> ComputeInputPorts(ComputeType type)
{
    for (Rule const& rule : Rules())
        if (rule.type == type) return {rule.ports.begin(), rule.ports.end()};
    return {};
}

bool TakesConstants(ComputeType type) noexcept
{
    return std::any_of(Rules().begin(), Rules().end(), [type](Rule const& rule) { return rule.type == type && rule.computes; });
}

ComputeSchema ParseCompute(std::string_view text, std::string_view sourceName, TaskSchema const& native)
{
    ErrorReporter const errors(sourceName);
    Json const root = detail::ParseRootObject(text, errors);
    detail::RequireKnownKeys(root, {"schema", "signals", "observation", "rewards", "actions"}, "", errors);
    if (!root.contains("schema") || root.at("schema") != "ppokit.compute/1") errors.Fail("schema", "expected \"ppokit.compute/1\"");
    if (!root.contains("signals")) errors.Fail("signals", "missing: the signals the game describes");
    if (!root.contains("observation")) errors.Fail("observation", "missing required key");

    ComputeSchema schema;
    schema.catalog = detail::ReadSignalCatalog(root.at("signals"), "signals", errors);
    Json const& zone = root.at("observation");
    detail::RequireObject(zone, "observation", errors);
    detail::RequireKnownKeys(zone, {"nodes", "edges", "groups"}, "observation", errors);
    SignalCatalog const readable = ObservationCatalog(schema.catalog, native);
    schema.blocks = ReadBlocks(zone, "observation", {readable, "\"signal.<name>\" or \"previous.<action>\""}, errors);
    for (ComputeBlock const& block : schema.blocks)
        if (block.policy && native.maximumAgents > 1)
            errors.Fail("observation.nodes." + block.name, "a frozen policy plays for one agent: task.json has a team");

    std::string const groupsPath = "observation.groups";
    if (!zone.contains("groups")) errors.Fail(groupsPath, "missing: the whole observation, in order, e.g. { \"flight\": \"native\" }");
    detail::RequireObject(zone.at("groups"), groupsPath, errors);
    if (zone.at("groups").size() > LargestBlockCount) errors.Fail(groupsPath, "at most " + std::to_string(LargestBlockCount) + " groups");
    std::map<std::string, std::size_t> places;
    for (std::size_t block = 0; block < schema.blocks.size(); ++block) places.emplace(schema.blocks[block].name, block);
    std::set<std::string> names;
    auto const takeName = [&names, &errors](std::string const& name, std::string const& path) {
        if (!names.insert(name).second) errors.Fail(path, "a value is already named '" + name + "' in another group");
    };
    std::size_t fields = 0;
    for (auto const& [name, value] : zone.at("groups").items())
    {
        std::string const path = ChildPath(groupsPath, name);
        if (!detail::IsIdentifier(name)) errors.Fail(path, "group names are identifiers (letters, digits, '_')");
        schema.groups.push_back(ReadGroup(name, value, path, schema.blocks, places, native, errors));
        fields += schema.groups.back().Size();
        // The rule of task.json: a value is known by its name alone.
        auto const written = std::find_if(native.observation.groups.begin(), native.observation.groups.end(),
            [&name](ObservationGroup const& candidate) { return candidate.name == name; });
        if (schema.groups.back().native && written != native.observation.groups.end() && !written->isSet)
            for (std::string const& feature : written->featureNames) takeName(feature, path);
        for (ComputeField const& field : schema.groups.back().fields)
            if (!schema.groups.back().entities) takeName(field.name, ChildPath(ChildPath(path, "fields"), field.name));
        if (fields > LargestValueCount) errors.Fail(path, "the computation gives more than " + std::to_string(LargestValueCount) + " values");
    }
    for (ObservationGroup const& group : native.observation.groups)
        if (!zone.at("groups").contains(group.name))
            errors.Fail(groupsPath, "the game writes group '" + group.name + "' and it is not here: write \"" + group.name
                    + "\": \"native\" at its place, or compute it");

    std::vector<std::size_t> outputs;
    for (ComputeGroup const& group : schema.groups)
        for (ComputeField const& field : group.fields) outputs.push_back(field.block);
    schema.signals = SignalsRead(schema.blocks, outputs, readable, "observation", "group", errors);
    for (SignalSpec& signal : schema.signals)
    {
        schema.inputs.push_back(InputOf(signal, native));
        if (schema.inputs.back().moment == InputMoment::Now) signal.name = schema.inputs.back().name;
    }
    AddMemory(schema.blocks, schema.signals, schema.inputs);
    if (root.contains("rewards")) schema.rewards = ReadRewards(root.at("rewards"), schema.catalog, native, errors);
    if (root.contains("actions")) schema.actions = ReadActions(root.at("actions"), schema.catalog, native, errors);
    return schema;
}

namespace {

void AddSignals(SignalCatalog& catalog, char const* moment, SignalCatalog const& game)
{
    for (SignalSpec signal : game.signals)
    {
        signal.name.insert(0, moment);
        catalog.signals.push_back(std::move(signal));
    }
}

void AddActions(SignalCatalog& catalog, char const* moment, TaskSchema const& task)
{
    for (ActionGroup const& group : task.actions)
        for (std::string const& component : group.componentNames)
        {
            SignalSpec signal;
            signal.name = moment + component;
            // The choice of a categorical action is its number, from 0.
            signal.kind = group.head == ActionHead::Bernoulli ? SignalKind::Flag : SignalKind::Number;
            catalog.signals.push_back(std::move(signal));
        }
}

void AddFlag(SignalCatalog& catalog, char const* name)
{
    SignalSpec signal;
    signal.name = name;
    signal.kind = SignalKind::Flag;
    catalog.signals.push_back(std::move(signal));
}

} // namespace

SignalCatalog ObservationCatalog(SignalCatalog const& game, TaskSchema const& task)
{
    SignalCatalog catalog;
    AddSignals(catalog, "signal.", game);
    AddActions(catalog, "previous.", task);
    return catalog;
}

SignalCatalog ActionCatalog(SignalCatalog const& game, TaskSchema const& task)
{
    SignalCatalog catalog = ObservationCatalog(game, task);
    AddActions(catalog, "action.", task);
    AddFlag(catalog, "episode.start");
    return catalog;
}

SignalCatalog RewardCatalog(SignalCatalog const& game, TaskSchema const& task)
{
    SignalCatalog catalog;
    AddSignals(catalog, "before.", game);
    AddSignals(catalog, "after.", game);
    for (char const* moment : {"action.", "command.", "previous."}) AddActions(catalog, moment, task);
    AddFlag(catalog, "end.terminated");
    AddFlag(catalog, "end.truncated");
    return catalog;
}

void RequireSignals(ComputeSchema const& compute, SignalCatalog const& library, std::string const& source)
{
    std::vector<SignalSpec> signals;
    auto const add = [&signals](std::vector<SignalSpec> const& read, std::vector<ZoneInput> const& inputs) {
        for (std::size_t input = 0; input < inputs.size(); ++input)
        {
            if (!OfTheGame(inputs[input].moment)) continue;
            signals.push_back(read[input]);
            signals.back().name = inputs[input].name;
        }
    };
    add(compute.signals, compute.inputs);
    add(compute.rewards.signals, compute.rewards.inputs);
    add(compute.actions.signals, compute.actions.inputs);
    for (SignalSpec const& read : signals)
    {
        SignalSpec const* const described = library.Find(read.name);
        if (described == nullptr) throw std::runtime_error(source + ": the computation reads signal '" + read.name + "', which the game does not describe");
        if (described->SameAs(read)) continue;
        std::string const what = described->kind != read.kind ? "kind" : described->capacity != read.capacity ? "\"max\""
            : read.capacity != 0 && described->names != read.names ? "names" : described->size != read.size ? "size" : described->unit != read.unit ? "unit"
            : described->names != read.names ? "names" : "\"team\"";
        throw std::runtime_error(source + ": the " + what + " of signal '" + read.name + "' changed since the computation was written");
    }
}

} // namespace ppokit::schema
