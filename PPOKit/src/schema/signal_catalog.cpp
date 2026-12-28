// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/schema/signal_catalog.cpp
 * @brief Reads the signals a library describes.
 */
#include "signal_catalog_json.hpp"

#include "ppokit/schema/json_count.hpp"

#include <algorithm>
#include <set>

namespace ppokit::schema {
namespace {

using detail::ChildPath;
using detail::ErrorReporter;
using detail::Json;

/** @brief Far above any game: a slip in one number must not fill the memory when the text is read. */
constexpr std::size_t LargestSignalCount = 4096;
constexpr std::size_t LargestVector = 4096;
constexpr std::size_t LargestRow = std::size_t{1} << 16U;

/** @brief Identifiers separated by dots. */
bool IsSignalName(std::string const& text)
{
    std::size_t begin = 0;
    while (true)
    {
        std::size_t const dot = text.find('.', begin);
        if (!detail::IsIdentifier(text.substr(begin, dot - begin))) return false;
        if (dot == std::string::npos) return true;
        begin = dot + 1;
    }
}

std::vector<std::string> ReadNames(Json const& value, std::string const& path, ErrorReporter const& errors)
{
    if (!value.is_array() || value.empty()) errors.Fail(path, "expected a list of names, e.g. [\"north\", \"east\"]");
    std::vector<std::string> names;
    std::set<std::string> known;
    for (Json const& name : value)
    {
        std::string const namePath = path + "[" + std::to_string(names.size()) + "]";
        names.push_back(detail::RequireString(name, namePath, errors));
        if (names.back().empty()) errors.Fail(namePath, "a name is not empty");
        if (!known.insert(names.back()).second) errors.Fail(namePath, "'" + names.back() + "' is written twice");
    }
    return names;
}

SignalSpec ReadSignal(Json const& value, std::string const& path, ErrorReporter const& errors)
{
    detail::RequireObject(value, path, errors);
    SignalSpec signal;
    if (!value.contains("name")) errors.Fail(ChildPath(path, "name"), "missing required key");
    signal.name = detail::RequireString(value.at("name"), ChildPath(path, "name"), errors);
    if (!IsSignalName(signal.name))
        errors.Fail(ChildPath(path, "name"), "expected identifiers separated by dots, e.g. \"flight.airspeed\"");
    std::string const kindPath = ChildPath(path, "kind");
    if (!value.contains("kind")) errors.Fail(kindPath, "missing: \"number\", \"vector\", \"flag\", \"category\" or \"set\"");
    std::string const kind = detail::RequireString(value.at("kind"), kindPath, errors);
    for (char const* reserved : {"image", "series", "text"})
        if (kind == reserved)
            errors.Fail(kindPath, "signal '" + signal.name + "' is a " + kind
                    + ": this version reads numbers, vectors, flags, categories and sets only");
    bool known = false;
    for (SignalKind const candidate : {SignalKind::Number, SignalKind::Vector, SignalKind::Flag, SignalKind::Category, SignalKind::Set})
    {
        if (kind != SignalKindName(candidate)) continue;
        signal.kind = candidate;
        known = true;
    }
    if (!known) errors.Fail(kindPath, "unknown kind '" + kind + "' (accepted: number, vector, flag, category, set)");

    std::set<std::string> keys{"name", "kind", "help", "team"};
    if (signal.kind == SignalKind::Number || signal.kind == SignalKind::Vector) keys.insert("unit");
    if (signal.kind == SignalKind::Vector) keys.insert("size");
    if (signal.kind == SignalKind::Vector || signal.kind == SignalKind::Category || signal.kind == SignalKind::Set) keys.insert("names");
    if (signal.kind == SignalKind::Set) keys.insert("max");
    detail::RequireKnownKeys(value, keys, path, errors);
    if (value.contains("unit")) signal.unit = detail::RequireString(value.at("unit"), ChildPath(path, "unit"), errors);
    if (value.contains("team"))
    {
        if (!value.at("team").is_boolean()) errors.Fail(ChildPath(path, "team"), "expected true or false");
        signal.team = value.at("team").get<bool>();
    }
    if (value.contains("help")) signal.help = detail::RequireString(value.at("help"), ChildPath(path, "help"), errors);
    if (signal.kind == SignalKind::Vector)
    {
        if (!value.contains("size")) errors.Fail(ChildPath(path, "size"), "missing: the number of values of the vector");
        signal.size = detail::RequireCount(value.at("size"), ChildPath(path, "size"), LargestVector, errors);
    }
    if (value.contains("names")) signal.names = ReadNames(value.at("names"), ChildPath(path, "names"), errors);
    if (signal.kind == SignalKind::Category && signal.names.empty())
        errors.Fail(ChildPath(path, "names"), "missing: the values of the category, in order");
    if (signal.kind == SignalKind::Vector && !signal.names.empty() && signal.names.size() != signal.size)
        errors.Fail(ChildPath(path, "names"), std::to_string(signal.size) + " names are expected, one for each value");
    if (signal.kind == SignalKind::Set)
    {
        if (!value.contains("max")) errors.Fail(ChildPath(path, "max"), "missing: the most entities the set holds");
        signal.capacity = detail::RequireCount(value.at("max"), ChildPath(path, "max"), LargestVector, errors);
        if (signal.names.empty()) errors.Fail(ChildPath(path, "names"), "missing: the values of an entity, in order");
        for (std::size_t name = 0; name < signal.names.size(); ++name)
        {
            std::string const namePath = ChildPath(path, "names") + "[" + std::to_string(name) + "]";
            // compute.json reads them as "rocks.x", and "rocks.present" is whether the entity is there.
            if (!detail::IsIdentifier(signal.names[name])) errors.Fail(namePath, "the values of an entity are identifiers (letters, digits, '_')");
            if (signal.names[name] == "present") errors.Fail(namePath, "'present' says whether an entity is there: take another name");
        }
        if (signal.names.size() + 1 > LargestRow / signal.capacity)
            errors.Fail(ChildPath(path, "max"), "the set holds more than " + std::to_string(LargestRow) + " values");
        signal.size = signal.capacity * (signal.names.size() + 1);
    }
    return signal;
}

} // namespace

char const* SignalKindName(SignalKind kind) noexcept
{
    switch (kind)
    {
    case SignalKind::Number:
        return "number";
    case SignalKind::Vector:
        return "vector";
    case SignalKind::Flag:
        return "flag";
    case SignalKind::Set:
        return "set";
    case SignalKind::Category:
        break;
    }
    return "category";
}

std::string SignalSpec::PartName(std::size_t value) const
{
    if (kind == SignalKind::Set)
    {
        std::size_t const presences = capacity * names.size();
        return value >= presences ? "[" + std::to_string(value - presences) + "].present"
                                  : "[" + std::to_string(value / names.size()) + "]." + names[value % names.size()];
    }
    if (kind != SignalKind::Vector || size == 1) return "";
    return names.empty() ? "[" + std::to_string(value) + "]" : "." + names[value];
}

bool SignalSpec::SameAs(SignalSpec const& other) const noexcept
{
    return name == other.name && kind == other.kind && size == other.size && unit == other.unit && names == other.names
        && team == other.team && capacity == other.capacity;
}

SignalSpec const* SignalCatalog::Find(std::string_view name) const noexcept
{
    auto const found = std::find_if(signals.begin(), signals.end(), [&](SignalSpec const& signal) { return signal.name == name; });
    return found == signals.end() ? nullptr : &*found;
}

namespace detail {

std::size_t RequireCount(Json const& value, std::string const& path, std::size_t largest, ErrorReporter const& errors)
{
    std::uint64_t count = 0;
    try
    {
        count = CountOf<std::uint64_t>(value);
    }
    catch (Json::type_error const&)
    {
        errors.Fail(path, "expected a whole number from 1 to " + std::to_string(largest));
    }
    if (count == 0 || count > largest) errors.Fail(path, "expected a whole number from 1 to " + std::to_string(largest));
    return static_cast<std::size_t>(count);
}

SignalCatalog ReadSignalCatalog(Json const& root, std::string const& path, ErrorReporter const& errors)
{
    RequireObject(root, path, errors);
    RequireKnownKeys(root, {"schema", "begin_step", "signals"}, path, errors);
    if (!root.contains("schema") || root.at("schema") != "ppokit.signals/1")
        errors.Fail(ChildPath(path, "schema"), "expected \"ppokit.signals/1\"");
    SignalCatalog catalog;
    if (root.contains("begin_step"))
    {
        if (!root.at("begin_step").is_boolean()) errors.Fail(ChildPath(path, "begin_step"), "expected true or false");
        catalog.beginStep = root.at("begin_step").get<bool>();
    }
    std::string const signalsPath = ChildPath(path, "signals");
    if (!root.contains("signals") || !root.at("signals").is_array()) errors.Fail(signalsPath, "missing (a list of signals)");
    Json const& signals = root.at("signals");
    if (signals.size() > LargestSignalCount) errors.Fail(signalsPath, "at most " + std::to_string(LargestSignalCount) + " signals");
    std::set<std::string> names;
    for (Json const& signal : signals)
    {
        std::string const signalPath = signalsPath + "[" + std::to_string(catalog.signals.size()) + "]";
        catalog.signals.push_back(ReadSignal(signal, signalPath, errors));
        std::string const& name = catalog.signals.back().name;
        if (!names.insert(name).second) errors.Fail(ChildPath(signalPath, "name"), "signal '" + name + "' is described twice");
    }
    return catalog;
}

} // namespace detail

SignalCatalog ParseSignalCatalog(std::string_view text, std::string_view sourceName)
{
    if (text.empty()) return {};
    ErrorReporter const errors(sourceName);
    return detail::ReadSignalCatalog(detail::ParseRootObject(text, errors), "", errors);
}

} // namespace ppokit::schema
