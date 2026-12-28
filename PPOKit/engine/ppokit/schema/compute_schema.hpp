// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/schema/compute_schema.hpp
 * @brief What a project computes from the signals of its game: compute.json, "ppokit.compute/1".
 * @details The blocks and the edges are written as in network.json. This version computes observations only.
 *
 * @code{.json}
 * {
 *   "schema": "ppokit.compute/1",
 *   "signals": { "schema": "ppokit.signals/1", "signals": [ { "name": "speed", "kind": "number", "unit": "m/s" } ] },
 *   "observation": {
 *     "nodes": {
 *       "speed":  { "type": "input", "from": "signal.speed" },
 *       "scaled": { "type": "range", "minimum": 60, "maximum": 480 },
 *       "bent":   { "type": "soft_saturate", "precision": "float" }
 *     },
 *     "edges": [ ["speed", "scaled"], ["scaled", "bent"] ],
 *     "groups": { "flight": { "replaces": true, "fields": { "speed": "bent" } }, "lidar": "native" }
 *   }
 * }
 * @endcode
 *
 * "groups" is the whole observation, in its order, the groups of the game included ("native"). A group that the
 * game also writes is computed only where "replaces" says so, with the same values in the same order. A field reads
 * a node of one value, or one value of a vector: "bent.2" is the third value of "bent".
 *
 * An input port takes an edge or a constant, a number or a list, under the name of the port. An edge that names no
 * port goes to the only port left without a constant. A port of one value serves every value of a vector.
 *
 * | Type | Ports | Gives |
 * |---|---|---|
 * | input | | "from": "signal.<name>" |
 * | policy | observation groups of the frozen model | deterministic action components, in task order |
 * | concat | in1, in2... | their values, one after the other |
 * | select | value | "indices": the values kept, in this order |
 * | add, subtract, multiply, divide | a, b | a + b, a - b, a x b, a / b |
 * | min, max | a, b | the smaller, the larger |
 * | abs, sqrt, tanh | value | |
 * | atan2 | y, x | the angle of the direction (x, y), in [-pi, pi] |
 * | sin, cos, asin | value | |
 * | clamp | value, minimum, maximum | |
 * | less, greater | a, b | a flag |
 * | if | condition, then, else | the condition is a flag |
 * | length | value | the square root of the sum of the squares |
 * | range | value, minimum, maximum | 2 ((value - minimum) / (maximum - minimum)) - 1: -1 at the minimum, 1 at the maximum |
 * | soft_saturate | value | itself within [-1, 1], then bends towards -2 and 2 |
 * | wrap_angle | value | the same angle in ]-pi, pi] |
 * | to_body_frame | vector, roll, pitch, heading | a vector (north, east, up) along the axes (forward, right, up) of the aircraft |
 */
#pragma once

#include "ppokit/schema/signal_catalog.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ppokit::schema {

enum class ComputeType : std::uint8_t
{
    Input,
    Concat,
    Select,
    Subtract,
    Multiply,
    Divide,
    Sine,
    Cosine,
    ArcSine,
    Clamp,
    Less,
    Greater,
    If,
    Length,
    Range,
    SoftSaturate,
    WrapAngle,
    ToBodyFrame,
    Add,
    Absolute,
    SquareRoot,
    HyperbolicTangent,
    ArcTangent,
    Minimum,
    Maximum,
    Policy
};

/** @brief The word of a type in compute.json. */
char const* ComputeTypeName(ComputeType type) noexcept;
/** @brief The type of a word; nothing for an unknown one. */
std::optional<ComputeType> ComputeTypeFromName(std::string_view name) noexcept;
/** @brief The fixed input ports. A concat or a policy declares its own ports. */
std::vector<std::string> ComputeInputPorts(ComputeType type);
/** @brief Its ports take constants, and it has a precision. */
bool TakesConstants(ComputeType type) noexcept;

/** @brief A single portable folder name below policies/, never a moving reference. */
bool IsPolicyName(std::string const& name);

/** @brief The files and ordered interface of one frozen model. */
struct PolicySpec final
{
    std::string model;
    std::map<std::string, std::string> sha256;
    /** @brief One port per observation group, in order, and its exact width. */
    std::vector<std::pair<std::string, std::size_t>> inputs;
    /** @brief Only groups that name their features. */
    std::map<std::string, std::vector<std::string>> featureNames;
    std::vector<std::string> outputs;
    std::uint32_t every = 1;
};

/** @brief Validates one policy node before its ports have been wired in the editor. */
PolicySpec ParsePolicy(std::string_view text);

/** @brief What an input port reads: a block, or constants. */
struct ComputePort final
{
    std::string name;
    /** @brief Position in ComputeSchema::blocks, always before the block that reads it; nothing for constants. */
    std::optional<std::size_t> source;
    std::vector<double> constants;
};

struct ComputeBlock final
{
    std::string name;
    ComputeType type = ComputeType::Input;
    /** @brief "precision": "float": computed as the same C++ on `float`. */
    bool single = false;
    /** @brief For an input: the signal, a position in ComputeSchema::signals. */
    std::size_t signal = 0;
    /** @brief For a select. */
    std::vector<std::size_t> indices;
    std::vector<ComputePort> ports;
    /** @brief Number of values it gives. */
    std::size_t size = 1;
    /** @brief Its values are 0 or 1. */
    bool flag = false;
    std::optional<PolicySpec> policy;
};

struct ComputeField final
{
    std::string name;
    /** @brief Position in ComputeSchema::blocks of a block of one value. */
    std::size_t block = 0;
};

struct ComputeGroup final
{
    std::string name;
    /** @brief Written by the game, as task.json says. */
    bool native = false;
    /** @brief Computed in place of the group of this name that the game writes. */
    bool replaces = false;
    std::vector<ComputeField> fields;
};

struct ComputeSchema final
{
    /** @brief The copy of the description that the file keeps. */
    SignalCatalog catalog;
    /** @brief The signals an input reads, in the order of the catalog. */
    std::vector<SignalSpec> signals;
    /** @brief Each block after those it reads. */
    std::vector<ComputeBlock> blocks;
    /** @brief The whole observation, in order. */
    std::vector<ComputeGroup> groups;
};

/**
 * @brief Reads compute.json.
 * @param native task.json: what the game writes.
 * @throws SchemaError with the path of the faulty key.
 */
ComputeSchema ParseCompute(std::string_view text, std::string_view sourceName, TaskSchema const& native);

/**
 * @brief Refuses a library whose signals are not those the computation reads: absent, or of another kind, size,
 *        unit or names. A signal nobody reads may change.
 * @throws std::runtime_error naming the signal; `source` says which library.
 */
void RequireSignals(ComputeSchema const& compute, SignalCatalog const& library, std::string const& source);

} // namespace ppokit::schema
