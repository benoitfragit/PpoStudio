// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/schema/compute_schema.hpp
 * @brief What a project computes from the signals of its game: compute.json, "ppokit.compute/1".
 * @details The blocks and the edges are written as in network.json. The agents of a team share the file: it is computed
 * for each of them, on its own signals.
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
 * A set of entities goes through the same blocks, one entity after the other: what a block reads beside it, a value of the
 * agent or a constant, serves every entity. A block reads the entities of one set alone. The set_ blocks make values of the
 * agent out of the entities present, in the order of their places.
 *
 * "groups" is the whole observation, in its order, the groups of the game included ("native"). A group that the
 * game also writes is computed only where "replaces" says so, with the same values in the same order. A field reads
 * a node of one value, or one value of a vector: "bent.2" is the third value of "bent". A group whose fields read a set is
 * a set of task.json, as many entities, 0 where there is none: "rocks.x" is a value by its name, "rocks.present" the
 * presence, which is its mask.
 *
 * @code{.json}
 * "rocks": { "fields": { "x": "scaled.x", "y": "scaled.y", "seen": "rocks.present" } }
 * @endcode
 *
 * An input port takes an edge or a constant, a number or a list, under the name of the port. An edge that names no
 * port goes to the only port left without a constant. A port of one value serves every value of a vector.
 *
 * | Type | Ports | Gives |
 * |---|---|---|
 * | input | | "from": "signal.<name>" |
 * | policy | observation groups of the frozen model | deterministic action components, in task order |
 * | concat | in1, in2... | their values, one after the other |
 * | select | value | "indices": the values kept, in this order; or "names", for a set |
 * | add, subtract, multiply, divide | a, b | a + b, a - b, a x b, a / b |
 * | min, max | a, b | the smaller, the larger |
 * | abs, sqrt, tanh | value | |
 * | atan2 | y, x | the angle of the direction (x, y), in [-pi, pi] |
 * | sin, cos, asin | value | |
 * | exp, log | value | log is the natural logarithm: minus infinity for 0 |
 * | dot | a, b | the sum of the products a x b, one value |
 * | clamp | value, minimum, maximum | |
 * | less, greater | a, b | a flag |
 * | if | condition, then, else | the condition is a flag |
 * | length | value | the square root of the sum of the squares |
 * | range | value, minimum, maximum | 2 ((value - minimum) / (maximum - minimum)) - 1: -1 at the minimum, 1 at the maximum |
 * | soft_saturate | value | itself within [-1, 1], then bends towards -2 and 2 |
 * | wrap_angle | value | the same angle in ]-pi, pi] |
 * | to_body_frame | vector, roll, pitch, heading | a vector (north, east, up) along the axes (forward, right, up) of the aircraft |
 * | delay | value | the value "steps" steps before, 1 when it is not written |
 * | change | value | the value less the one of the step before |
 * | smooth | value | "keep" x what it gave the step before + (1 - keep) x value |
 * | total | value | the sum of the value since the start of the episode |
 * | set_present | value | a flag for each place of the set: 1 where there is an entity |
 * | set_count | value | how many entities are there |
 * | set_sum | value | the sum of each value; 0 for an empty set |
 * | set_mean | value | their sum divided by their number |
 * | set_min, set_max | value | the smallest, the largest; one that is not a number is passed over, as by std::min |
 * | set_nearest | value, distance | the values of the entity whose distance is the smallest, the first of equal ones |
 *
 * delay, change, smooth and total remember, for each agent, until the end of its episode. They start from the first value they
 * read: a delay gives it until it has seen enough steps, a change gives 0. One step of the game is one step of theirs. They
 * read values of the agent, not a set, whose places change; a reward has "before" and "after" instead. In the zone, what they
 * keep is one more input, MemorySignal: a computation gives the same values for the same inputs.
 *
 * set_mean, set_min, set_max and set_nearest of an empty set give "otherwise", 0 when it is not written: a smallest
 * distance needs one, for 0 is a contact.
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
    Exponential,
    Logarithm,
    Dot,
    Policy,
    Delay,
    Change,
    Smooth,
    Total,
    SetPresent,
    SetCount,
    SetSum,
    SetMean,
    SetMinimum,
    SetMaximum,
    SetNearest
};

/** @brief The input that holds what the blocks remember; no signal of a game can have this name. */
inline constexpr char MemorySignal[] = "(memory)";
/** @brief The most steps a delay goes back. */
inline constexpr std::size_t LongestDelay = 256;

/** @brief It remembers a value from one step to the next. */
bool Remembers(ComputeType type) noexcept;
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
    /** @brief Number of values it gives, for each entity when it gives a set. */
    std::size_t size = 1;
    /** @brief Its values are 0 or 1. */
    bool flag = false;
    /** @brief It gives values for each entity of a set: the input that reads this set, a position in ComputeSchema::blocks. */
    std::optional<std::size_t> entities;
    /** @brief The places of this set; 0 without a set. */
    std::size_t capacity = 0;
    /** @brief The names of its values, when they are known. */
    std::vector<std::string> names;
    /** @brief For a set_ block: what an empty set gives. */
    double otherwise = 0.0;
    /** @brief For a delay, how many steps; for a smooth, the part of its last value it keeps. */
    std::size_t steps = 1;
    double keep = 0.0;
    /** @brief For a block that remembers: its first value in the input `signal`, which is MemorySignal. */
    std::size_t memory = 0;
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
    /** @brief For a set: the input its entities come from, its places, and the field that says who is there. */
    std::optional<std::size_t> entities;
    std::size_t capacity = 0;
    std::optional<std::size_t> mask;

    /** @brief The values computed for the observation; 0 for a group of the game. */
    std::size_t Size() const noexcept { return (entities ? capacity : 1) * fields.size(); }
};

/** @brief Where an input finds a value; the first word of "from" in compute.json. */
enum class InputMoment : std::uint8_t
{
    /** @brief "signal": the present state, for the observation and the actions. */
    Now,
    /** @brief "before", "after": the state the agent acted on, and the one it reached, for the rewards. */
    Before,
    After,
    /** @brief "action": what the policy decided, within its bounds. */
    Action,
    /** @brief "command": what the game received; "previous": what it received the step before. */
    Command,
    Previous,
    /** @brief "episode.start": 1 for the first action of an agent, whose previous commands do not exist. */
    Start,
    /** @brief "end": how the step ended. */
    End,
    /** @brief What delay, change, smooth and total kept of the steps before: no node names it. */
    Memory
};

/** @brief Its value is a signal that the game writes. */
constexpr bool OfTheGame(InputMoment moment) noexcept
{
    return moment == InputMoment::Now || moment == InputMoment::Before || moment == InputMoment::After;
}

/** @brief One input of a zone, whose name says the moment first: "after.robot", "action.throttle". */
struct ZoneInput final
{
    InputMoment moment = InputMoment::Now;
    /** @brief The signal of the game, the component of the action, or "terminated" and "truncated". */
    std::string name;
    /** @brief For an action or a command: its place in the action vector. */
    std::size_t component = 0;
};

struct ComputeReward final
{
    std::string name;
    /** @brief Computed in place of the channel of this name that the game writes. */
    bool replaces = false;
    /** @brief Position in ComputeRewards::blocks of a block of one value: the points, before the weight. */
    std::size_t block = 0;
    /** @brief As in task.json, which says them itself for a channel that `replaces`. */
    std::string label;
    double weight = 1.0;
    bool potential = false;
};

/** @brief The rewards of one step. Studio and the training read them; no exported agent does. */
struct ComputeRewards final
{
    /** @brief What the blocks read, named with their moment; `inputs` says where each is found. */
    std::vector<SignalSpec> signals;
    std::vector<ZoneInput> inputs;
    std::vector<ComputeBlock> blocks;
    /** @brief The computed channels; those of the game that are not here stay as they are. */
    std::vector<ComputeReward> channels;
};

struct ComputeCommand final
{
    /** @brief The component of the action it takes the place of, and its place in the action vector. */
    std::string name;
    std::size_t component = 0;
    /** @brief Position in ComputeActions::blocks of a block of one value. */
    std::size_t block = 0;
};

/**
 * @brief What the game receives instead of the action the policy decided: a filter, a limit of slope, a mix.
 * @details The learner keeps the action it drew; the command is brought within the bounds of task.json. A component
 * without a command goes to the game as it is.
 */
struct ComputeActions final
{
    std::vector<SignalSpec> signals;
    std::vector<ZoneInput> inputs;
    std::vector<ComputeBlock> blocks;
    std::vector<ComputeCommand> commands;
};

struct ComputeSchema final
{
    /** @brief The copy of the description that the file keeps. */
    SignalCatalog catalog;
    /** @brief The signals an input of the observation reads, in the order of the catalog, then the "previous.<name>" commands. */
    std::vector<SignalSpec> signals;
    std::vector<ZoneInput> inputs;
    /** @brief Each block after those it reads. */
    std::vector<ComputeBlock> blocks;
    /** @brief The whole observation, in order. */
    std::vector<ComputeGroup> groups;
    ComputeRewards rewards;
    ComputeActions actions;
};

/** @brief What the inputs of a zone can read, by their name in "from". */
SignalCatalog ObservationCatalog(SignalCatalog const& game, TaskSchema const& task);
SignalCatalog ActionCatalog(SignalCatalog const& game, TaskSchema const& task);
SignalCatalog RewardCatalog(SignalCatalog const& game, TaskSchema const& task);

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
