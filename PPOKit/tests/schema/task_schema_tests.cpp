// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief task.json parsing, validation messages, shape hash and generated layout header.
 */
#include "ppokit/schema/task_codegen.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "sample_task_layout.hpp"

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>

namespace {

using ppokit::schema::ParseTaskSchema;
using ppokit::schema::SchemaError;

int failures = 0;

void Check(bool condition, char const* description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

/** @brief Smallest valid task, extended by the tests through `extra` top-level members. */
std::string MinimalTask(std::string const& observation = R"({"own": {"size": 3}})",
    std::string const& actions = R"({"move": {"head": "gaussian", "size": 2}})",
    std::string const& rewards = R"({"Progress": {}})")
{
    return R"({"schema": "ppokit.task/1", "name": "minimal", "observation": )" + observation
        + R"(, "actions": )" + actions + R"(, "rewards": )" + rewards + "}";
}

/** @brief Checks that parsing fails with a message containing `expected`. */
void ExpectError(std::string const& text, std::string const& expected, char const* description)
{
    try
    {
        ParseTaskSchema(text, "task.json");
    }
    catch (SchemaError const& error)
    {
        bool const matches = std::string(error.what()).find(expected) != std::string::npos;
        if (!matches)
        {
            std::cerr << "  message was: " << error.what() << '\n';
        }
        Check(matches, description);
        return;
    }
    Check(false, description);
}

void ParsesLayoutsInWrittenOrder()
{
    auto const schema = ParseTaskSchema(MinimalTask(
        R"({"own": {"fields": ["b", "a"]}, "lidar": {"size": 4}, "tracks": {"set": {"capacity": 3, "features": 5, "mask": "last"}}})"),
        "task.json");
    Check(schema.observation.groups.size() == 3, "three observation groups");
    Check(schema.observation.groups[0].name == "own" && schema.observation.groups[1].name == "lidar",
        "groups keep the written order, not alphabetical order");
    Check(schema.observation.groups[1].offset == 2 && schema.observation.groups[2].offset == 6, "group offsets");
    Check(schema.observation.size == 2 + 4 + 15, "observation size includes every set entity");
    Check(schema.observation.groups[2].maskFeature == 4, "mask \"last\" is the final feature");
    Check(schema.cppNamespace == "ppokit::tasks::minimal", "default namespace");
    Check(schema.minimumAgents == 1 && schema.maximumAgents == 1, "single agent by default");
    Check(schema.actions[0].componentNames[1] == "move_1", "components named from the group when only a size is given");
    Check(!schema.critic, "critic reads the actor observation by default");
}

void ReportsFaultyKeys()
{
    auto const maximum = std::to_string(std::numeric_limits<std::size_t>::max());
    ExpectError(MinimalTask("{\"tracks\":{\"set\":{\"features\":2,\"capacity\":" + maximum + ",\"mask\":\"last\"}}}"),
        "exceeds the addressable size", "set width times capacity must fit");
    ExpectError(MinimalTask("{\"a\":{\"size\":" + maximum + "},\"b\":{\"size\":1}}"),
        "exceeds the addressable size", "groups must fit together");
    ExpectError(R"({"schema": "ppokit.task/2"})", "task.json: schema: expected \"ppokit.task/1\"", "wrong version");
    ExpectError(MinimalTask(R"({"own": {"size": 3, "colour": 1}})"), "observation.own.colour: unknown key",
        "unknown group key is named with its path");
    ExpectError(MinimalTask(R"({"red": {"set": {"features": 3}}})"), "observation.red.set: missing \"capacity\"",
        "set without capacity");
    ExpectError(MinimalTask(R"({"own": {"fields": ["x", "x"]}})"), "observation.own.fields[1]: duplicate name 'x'",
        "duplicate field");
    ExpectError(MinimalTask(R"({"a": {"fields": ["x"]}, "b": {"fields": ["x"]}})"),
        "observation.b.fields: feature 'x' already exists", "field names unique across groups");
    ExpectError(MinimalTask(R"({"own": {"size": 0}})"), "observation.own.size: expected a positive integer",
        "zero size");
    ExpectError(MinimalTask(R"({"own": {"size": 3}})", R"({"move": {"head": "beta", "size": 1}})"),
        "actions.move.head: expected \"gaussian\"", "unsupported head");
    ExpectError(MinimalTask(R"({"own": {"size": 3}})", R"({"move": {"head": "gaussian", "size": 1, "bounds": [1, 0]}})"),
        "actions.move.bounds: lower bound must be smaller", "inverted bounds");
    ExpectError(MinimalTask(R"({"own": {"size": 3}})", R"({"move": {"head": "gaussian", "size": 1}})",
                    R"({"Patrol tracking": {}})"),
        "rewards.Patrol tracking: channel names must be identifiers; put free text in \"label\"", "reward name");
    ExpectError(R"({"schema": "ppokit.task/1", "name": "x", "observation": {"a": {"size": 1}}, "rewards": {"R": {}}})",
        "task.json: actions: missing required key", "missing actions");
    ExpectError("{ not json", "task.json: invalid JSON", "syntax error");
}

/** @brief The minimal task with a "metrics" section. */
std::string TaskWithMetrics(std::string const& metrics)
{
    std::string text = MinimalTask();
    text.insert(text.size() - 1, R"(, "metrics": )" + metrics);
    return text;
}

void ShapeHashTracksShapesOnly()
{
    auto const reference = ParseTaskSchema(MinimalTask(), "task.json").shapeHash;
    auto const relabelled = ParseTaskSchema(MinimalTask(R"({"own": {"size": 3}})",
        R"({"move": {"head": "gaussian", "size": 2}})", R"({"Progress": {"label": "Other", "weight": 3}})"),
        "task.json").shapeHash;
    auto const resized = ParseTaskSchema(MinimalTask(R"({"own": {"size": 4}})"), "task.json").shapeHash;
    auto const renamed = ParseTaskSchema(MinimalTask(R"({"own": {"size": 3}})",
        R"({"move": {"head": "gaussian", "size": 2}})", R"({"Distance": {}})"), "task.json").shapeHash;
    Check(reference == relabelled, "labels and weights do not change the shape hash");
    Check(reference != resized, "a resized group changes the shape hash");
    Check(reference != renamed, "a renamed reward channel changes the shape hash");
    Check(reference == ParseTaskSchema(TaskWithMetrics(R"({"landed": {"kind": "flag"}})"), "task.json").shapeHash,
        "episode metrics do not change the shape hash");
}

/** @brief task.json "metrics": kinds, labels, units, and the faulty keys named. */
void ReadsEpisodeMetrics()
{
    auto const task = ParseTaskSchema(
        TaskWithMetrics(R"({"landed": {"kind": "flag"}, "stop_m": {"kind": "number", "label": "Stop", "unit": "m"}})"),
        "task.json");
    Check(task.metrics.size() == 2 && task.metrics[0].name == "landed" && task.metrics[0].label == "landed"
            && task.metrics[0].kind == ppokit::schema::MetricKind::Flag && task.metrics[1].unit == "m"
            && task.metrics[1].label == "Stop",
        "episode metrics keep their order, kind, label and unit");
    ExpectError(TaskWithMetrics(R"({"landed": {"kind": "bool"}})"), "metrics.landed.kind: expected \"flag\"",
        "an unknown metric kind");
    ExpectError(TaskWithMetrics(R"({"landed": {}})"), "metrics.landed.kind", "a metric without kind");
    ExpectError(TaskWithMetrics(R"({"stop m": {"kind": "number"}})"), "metric names must be identifiers",
        "a metric name that is not an identifier");
}

/** @brief A key written twice and a number too large for a double: located, never silently replaced. */
void LocatesFaultyJson()
{
    ExpectError(R"({"schema": "ppokit.task/1", "name": "a", "name": "b"})", "task.json: name: this key is written twice", "a key twice");
    ExpectError(MinimalTask(R"({"own": {"size": 3, "size": 4}})"), "task.json: observation.own.size: this key is written twice",
        "a key twice in a group");
    ExpectError(R"({"schema": 1, "list": [{"a": 1}, 2, {"a": 1, "a": 2}]})", "task.json: list[2].a: this key", "a key twice in a list");
    ExpectError(MinimalTask(R"({"own": {"size": 3}})", R"({"move": {"head": "gaussian", "size": 2, "bounds": [-1, 1e999]}})"),
        "task.json: actions.move.bounds[1]: the number is too large", "a number too large");
    ExpectError(R"({"schema": )", "task.json: invalid JSON: ", "a file cut short");
}

void GeneratesReadableHeader()
{
    Check(ppokit::schema::ToPascalCase("glide_path_error") == "GlidePathError", "snake_case to PascalCase");
    Check(ppokit::schema::ToPascalCase("Path") == "Path", "PascalCase is kept");
    auto const schema = ParseTaskSchema(MinimalTask(R"({"own": {"fields": ["speed"]}})"), "task.json");
    std::string const header = ppokit::schema::GenerateTaskLayoutHeader(schema, "task.json");
    Check(header.find("// Generated by ppokit-codegen from task.json.") == 0, "generated banner");
    Check(header.find("namespace ppokit::tasks::minimal {") != std::string::npos, "namespace");
    Check(header.find("enum class Slot : std::size_t") != std::string::npos, "slot enum for fully named layouts");
    Check(header == ppokit::schema::GenerateTaskLayoutHeader(schema, "task.json"), "deterministic output");
    bool rejected = false;
    try
    {
        ppokit::schema::GenerateTaskLayoutHeader(
            ParseTaskSchema(MinimalTask(R"({"size": {"size": 1}})"), "task.json"), "task.json");
    }
    catch (SchemaError const& error)
    {
        rejected = std::string(error.what()).find("reserved") != std::string::npos;
    }
    Check(rejected, "a group named like a generated member is rejected with a clear message");
}

/** @brief A valid task whose names C++ cannot take is refused by the generator, by its key; it stays readable. */
void RefusesNamesOutsideCpp()
{
    std::string const move = R"({"move": {"head": "gaussian", "size": 2}})";
    auto const refusal = [](std::string const& text) {
        auto const task = ParseTaskSchema(text, "task.json");
        try
        {
            ppokit::schema::GenerateTaskLayoutHeader(task, "task.json");
        }
        catch (SchemaError const& error)
        {
            return std::string(error.what());
        }
        return std::string();
    };
    auto const refused = [&](std::string const& text, std::string const& expected, char const* description) {
        std::string const message = refusal(text);
        bool const matches = message.find(expected) != std::string::npos;
        if (!matches) std::cerr << "  expected '" << expected << "', got '" << message << "'\n";
        Check(matches, description);
    };
    auto const with = [](std::string const& more) {
        std::string const task = MinimalTask();
        return task.substr(0, task.size() - 1) + ", " + more + "}";
    };
    refused(MinimalTask(R"({"own": {"fields": ["count"]}})"), "observation.own.count: the name 'Count' is reserved", "a feature named count");
    refused(MinimalTask(R"({"own": {"fields": ["_1"]}})"), "observation.own._1: '1' is not a valid C++ name", "a feature that starts with a digit");
    refused(MinimalTask(R"({"own": {"fields": ["_"]}})"), "observation.own._: ", "a feature without letter");
    refused(MinimalTask(R"({"own": {"size": 3}})", R"({"move": {"head": "gaussian", "names": ["count"]}})"),
        "actions.count: ", "an action named count");
    refused(MinimalTask(R"({"own": {"size": 3}})", move, R"({"count": {}})"), "rewards.count: ", "a reward named count");
    refused(MinimalTask(R"({"offset": {"size": 3}})"), "observation.offset: the group name 'Offset' is reserved", "a group named offset");
    refused(MinimalTask(R"({"observation": {"size": 3}})"), "observation.observation: ", "a group named like its layout");
    refused(MinimalTask(R"({"own_x": {"size": 1}, "ownX": {"size": 1}})"), "observation: names collide", "two groups of one struct");
    refused(with(R"("scenario": {"friend": {"type": "float", "range": [0, 1]}})"), "scenario.friend: 'friend' is a C++ keyword", "a keyword");
    refused(with(R"("scenario": {"Double": {"type": "float", "range": [0, 1]}})"), "scenario.Double: 'double'", "a keyword once converted");
    refused(with(R"("namespace": "game::int")"), "namespace: 'int' is a C++ keyword", "a namespace that is a keyword");
    Check(refusal(with(R"("scenario": {"count": {"type": "float", "range": [0, 1]}})")).empty(), "a parameter may be named count");
    Check(refusal(MinimalTask(R"({"features": {"size": 3}, "capacity": {"size": 2}})")).empty(), "a name no member takes is accepted");
    // The headers of the layout do not define them, and a project may include nothing else: it still builds.
    Check(refusal(MinimalTask(R"({"own": {"fields": ["EOF", "NAN"]}})")).empty(), "a macro of another header is accepted");

    std::string const label = R"({"Progress": {"label": "two\nlines \"q\" \u00018"}})";
    std::string const header = ppokit::schema::GenerateTaskLayoutHeader(
        ParseTaskSchema(MinimalTask(R"({"own": {"size": 3}})", move, label), "task.json"), "task.json");
    Check(header.find(R"("two\012lines \"q\" \0018",)") != std::string::npos, "control characters of a label are escaped");
}

// The fixture header is generated at build time by ppokit_generate_task_layout.
using Sample = ppokit::tests::sample::TaskLayout;
static_assert(Sample::MaximumAgents == 4);
static_assert(Sample::Observation::Size == 2 + 5 + 3 * 3);
static_assert(Sample::Observation::Lidar::Offset == 2 && Sample::Observation::RedTracks::Offset == 7);
static_assert(Sample::Observation::RedTracks::MaskFeature == 2);
static_assert(static_cast<std::size_t>(Sample::Observation::Own::Feature::HeadingError) == 1);
static_assert(Sample::Critic::Size == 2);
static_assert(Sample::Action::Size == 3 && Sample::Action::Brake::Offset == 2);
static_assert(!Sample::Action::Brake::Clipped && Sample::Action::Steer::Clipped);
static_assert(static_cast<std::size_t>(Sample::Action::Component::Brake0) == 2);
static_assert(Sample::Reward::Count == 2 && Sample::Reward::DefaultWeights[0] == 0.5);

void GeneratedFixtureMatchesRuntimeParse()
{
    Check(std::strcmp(Sample::Reward::Labels[0], "Patrol progress") == 0, "generated reward label");
    Check(std::strcmp(Sample::Action::ComponentNames[2], "brake_0") == 0, "generated component name");
    auto const schema = ppokit::schema::LoadTaskSchema(PPOKIT_SAMPLE_TASK);
    Check(schema.shapeHash == Sample::ShapeHash, "generated hash equals the runtime hash");
}

} // namespace

/** @brief Inputs of fixed shape may have a different physical meaning. */
void SemanticChanges()
{
    auto const original = ppokit::schema::LoadTaskSchema(PPOKIT_SAMPLE_TASK);
    auto const check = [&](auto changed) {
        Check(ppokit::schema::ShapeHash(original) == ppokit::schema::ShapeHash(changed)
                && ppokit::schema::SemanticHash(original) != ppokit::schema::SemanticHash(changed),
            "semantic edits preserve shape and change the policy contract");
    };
    auto task = original;
    task.actions.front().upperBound += 1.0;
    check(task);
    task = original;
    task.observation.groups.front().convention = "NED, metres";
    check(task);
    task = original;
    task.activities.push_back({"axis", 0, 0, ppokit::schema::ActivityTest::Above, 0.25});
    check(task);
}

/** @brief "map": "tanh": read, told apart from the others, and generated; the others keep their hash and their header. */
void TanhMapping()
{
    auto const read = [](std::string const& map) {
        return ParseTaskSchema(MinimalTask(R"({"own": {"size": 3}})", R"({"move": {"head": "gaussian", "size": 2, "bounds": [0, 4], "map": ")" + map + "\"}}"),
            "task.json");
    };
    auto const clip = read("clip");
    auto const none = read("none");
    auto const tanh = read("tanh");
    Check(tanh.actions[0].mapping == ppokit::schema::ActionMapping::Tanh && tanh.actions[0].upperBound == 4.0, "\"tanh\" is read");
    Check(ppokit::schema::ShapeHash(tanh) == ppokit::schema::ShapeHash(clip), "the map is not a shape");
    // The hashes version 2.3.0 gave: the checkpoints trained then still load.
    Check(ppokit::schema::SemanticHash(clip) == 13145877246021727680ULL, "the hash of \"clip\" is unchanged");
    Check(ppokit::schema::SemanticHash(none) == 4033307532380467185ULL, "the hash of \"none\" is unchanged");
    Check(ppokit::schema::SemanticHash(tanh) != ppokit::schema::SemanticHash(clip)
            && ppokit::schema::SemanticHash(tanh) != ppokit::schema::SemanticHash(none),
        "a policy trained with another map is refused");
    auto const header = [](auto const& schema) { return ppokit::schema::GenerateTaskLayoutHeader(schema, "task.json"); };
    Check(header(tanh).find("Tanh = true;") != std::string::npos && header(tanh).find("Clipped = false;") != std::string::npos,
        "the generated layout says that the command is a tanh");
    Check(header(clip).find("Tanh") == std::string::npos && header(none).find("Tanh") == std::string::npos,
        "and nothing more than before for the others");
    ExpectError(MinimalTask(R"({"own": {"size": 3}})", R"({"move": {"head": "gaussian", "size": 2, "map": "sigmoid"}})"),
        "actions.move.map: expected \"clip\", \"none\" or \"tanh\"", "an unknown map");
    ExpectError(MinimalTask(R"({"own": {"size": 3}})", R"({"move": {"head": "gaussian", "size": 2, "map": "tanh", "bounds": [-3e38, 3e38]}})"),
        "actions.move.bounds", "bounds whose distance is infinite in single precision");
}

int main()
{
    ReadsEpisodeMetrics();
    ParsesLayoutsInWrittenOrder();
    ReportsFaultyKeys();
    ShapeHashTracksShapesOnly();
    SemanticChanges();
    TanhMapping();
    GeneratesReadableHeader();
    RefusesNamesOutsideCpp();
    LocatesFaultyJson();
    GeneratedFixtureMatchesRuntimeParse();
    if (failures != 0)
    {
        std::cerr << failures << " task schema check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "PPOKit task schema tests passed\n";
    return EXIT_SUCCESS;
}
