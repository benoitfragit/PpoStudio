// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The dynamic range block: its values against a table computed by hand, what it refuses, the
 *        identity of a network that has one, and the learners of one agent and of a team that train it.
 */
#include "ppokit/graph/dynamic_range_node.hpp"
#include "ppokit/graph/graph_learner.hpp"
#include "ppokit/graph/team_graph_learner.hpp"
#include "ppokit/runtime/collector.hpp"
#include "ppokit/schema/block_graph_schema.hpp"

#include "support/exact_values.hpp"

#include <nlohmann/json.hpp>

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <new>
#include <random>
#include <string>
#include <vector>

namespace {

/** @brief Calls of the global operator new of this program: a pass allocates nothing. */
std::atomic<long> allocations{0};

} // namespace

void* operator new(std::size_t size)
{
    ++allocations;
    if (void* const memory = std::malloc(size == 0 ? 1 : size))
    {
        return memory;
    }
    throw std::bad_alloc();
}

void operator delete(void* memory) noexcept
{
    std::free(memory);
}

void operator delete(void* memory, std::size_t /*size*/) noexcept
{
    std::free(memory);
}

namespace {

using namespace ppokit;
using graph::DynamicRangeMode;
using graph::DynamicRangeNode;
using Json = nlohmann::ordered_json;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

template<typename Action>
std::string MessageOf(Action&& action)
{
    try
    {
        action();
    }
    catch (std::exception const& error)
    {
        return error.what();
    }
    return {};
}

bool Contains(std::string const& text, std::string const& part)
{
    return text.find(part) != std::string::npos;
}

/** @brief One line of the table, written by hand: margins are for a scale of 100. */
struct Expected final
{
    float value;
    float minimum;
    float maximum;
    float relative;
    float centered;
    float low;
    float high;
};

constexpr Expected Table[] = {
    {250.F, 150.F, 350.F, 0.5F, 0.F, 1.F, 1.F},
    {250.F, 240.F, 260.F, 0.5F, 0.F, 0.1F, 0.1F},
    {250.F, 240.F, 340.F, 0.1F, -0.8F, 0.1F, 0.9F},
    {250.F, 260.F, 360.F, -0.1F, -1.2F, -0.1F, 1.1F},
    {250.F, 150.F, 250.F, 1.F, 1.F, 1.F, 0.F},
    {250.F, 250.F, 350.F, 0.F, -1.F, 0.F, 1.F},
    {250.F, 140.F, 240.F, 1.1F, 1.2F, 1.1F, -0.1F},
};
constexpr std::size_t TableRows = std::size(Table);

/** @brief The expected outputs of a line in one mode. */
std::vector<float> Outputs(Expected const& line, DynamicRangeMode mode)
{
    switch (mode)
    {
    case DynamicRangeMode::Relative:
        return {line.relative};
    case DynamicRangeMode::Centered:
        return {line.centered};
    case DynamicRangeMode::Margins:
        break;
    }
    return {line.low, line.high};
}

/** @brief The three inputs of a node, one column per port. */
struct Columns final
{
    std::array<std::vector<float>, 3> values;

    void Add(float value, float minimum, float maximum)
    {
        values[0].push_back(value);
        values[1].push_back(minimum);
        values[2].push_back(maximum);
    }
    std::array<graph::Signal, 3> Signals() const
    {
        return {graph::Signal{values[0].data(), nullptr}, {values[1].data(), nullptr}, {values[2].data(), nullptr}};
    }
    std::size_t Rows() const { return values[0].size(); }
};

std::vector<float> Run(DynamicRangeNode& node, Columns const& columns)
{
    auto const signals = columns.Signals();
    float const* const output = node.Forward(signals.data(), columns.Rows()).values;
    return {output, output + columns.Rows() * node.OutputShape().width};
}

constexpr DynamicRangeMode Modes[] = {DynamicRangeMode::Relative, DynamicRangeMode::Centered, DynamicRangeMode::Margins};

void ValuesOfTheTable()
{
    for (DynamicRangeMode const mode : Modes)
    {
        std::string const name = "mode " + std::to_string(static_cast<int>(mode));
        DynamicRangeNode node(mode, 100.F, "speed");
        std::size_t const width = node.OutputShape().width;
        Check(width == (mode == DynamicRangeMode::Margins ? 2U : 1U), name + ": width of the output");
        Columns columns;
        std::vector<float> alone;
        for (Expected const& line : Table)
        {
            columns.Add(line.value, line.minimum, line.maximum);
            Columns one;
            one.Add(line.value, line.minimum, line.maximum);
            std::vector<float> const values = Run(node, one);
            std::vector<float> const expected = Outputs(line, mode);
            for (std::size_t index = 0; index < width; ++index)
            {
                Check(std::abs(values[index] - expected[index]) < 1e-6F,
                    name + ": value " + std::to_string(line.value) + " in [" + std::to_string(line.minimum) + ", "
                        + std::to_string(line.maximum) + "] gives " + std::to_string(values[index]));
            }
            alone.insert(alone.end(), values.begin(), values.end());
        }
        // The same lines together, in another order.
        node.Reserve(TableRows);
        Check(tests::SameValues(Run(node, columns), alone), name + ": a batch gives the bits of its rows");
        Columns mixed;
        std::vector<float> expected;
        for (std::size_t row = 0; row < TableRows; ++row)
        {
            std::size_t const from = (3 * row + 2) % TableRows;
            mixed.Add(Table[from].value, Table[from].minimum, Table[from].maximum);
            expected.insert(expected.end(), alone.begin() + static_cast<std::ptrdiff_t>(from * width),
                alone.begin() + static_cast<std::ptrdiff_t>((from + 1) * width));
        }
        auto const signals = mixed.Signals();
        long const before = allocations;
        float const* const output = node.Forward(signals.data(), TableRows).values;
        bool const allocated = allocations != before; // Read before the message below, which allocates.
        Check(!allocated, name + ": a pass allocates nothing");
        Check(tests::SameValues(output, expected.data(), expected.size()), name + ": mixed rows keep their own limits");
    }
}

void NarrowAndExtremeIntervals()
{
    float const next = std::nextafter(250.F, 300.F);
    float const tiny = std::numeric_limits<float>::denorm_min();
    for (auto const& [low, high] : {std::pair{250.F, next}, std::pair{0.F, tiny}, std::pair{-tiny, tiny}})
    {
        DynamicRangeNode relative(DynamicRangeMode::Relative);
        relative.Reserve(2);
        Columns columns;
        columns.Add(low, low, high);
        columns.Add(high, low, high);
        Check(Run(relative, columns) == (std::vector<float>{0.F, 1.F}), "the narrowest interval keeps its two ends");
    }
    float const largest = std::numeric_limits<float>::max();
    DynamicRangeNode centered(DynamicRangeMode::Centered);
    Columns wide;
    wide.Add(0.F, -largest, largest);
    Check(Run(centered, wide) == std::vector<float>{0.F}, "the widest interval does not overflow");
}

void RefusedRows()
{
    float const nan = std::numeric_limits<float>::quiet_NaN();
    float const infinity = std::numeric_limits<float>::infinity();
    struct Case final
    {
        float value, minimum, maximum;
        char const* reason;
    };
    Case const cases[] = {
        {nan, 0.F, 1.F, "must be finite"}, {0.F, nan, 1.F, "must be finite"}, {0.F, 0.F, nan, "must be finite"},
        {infinity, 0.F, 1.F, "must be finite"}, {0.F, -infinity, 1.F, "must be finite"},
        {0.F, 0.F, infinity, "must be finite"}, {250.F, 260.F, 240.F, "minimum must be below the maximum"},
        {250.F, 250.F, 250.F, "minimum must be below the maximum"}, {0.F, 0.F, 0.F, "minimum must be below the maximum"},
    };
    for (DynamicRangeMode const mode : Modes)
    {
        DynamicRangeNode node(mode, 100.F, "speed");
        node.Reserve(2);
        for (Case const& wrong : cases)
        {
            Columns columns;
            columns.Add(250.F, 150.F, 350.F);
            columns.Add(wrong.value, wrong.minimum, wrong.maximum);
            Run(node, [] { Columns good; good.Add(250.F, 150.F, 350.F); good.Add(250.F, 240.F, 340.F); return good; }());
            auto const signals = columns.Signals();
            float const* const output = node.Forward(signals.data(), 1).values;
            std::string const message = MessageOf([&] { node.Forward(signals.data(), 2); });
            Check(Contains(message, "dynamic range 'speed': row 1 of a batch of 2") && Contains(message, wrong.reason),
                "a row is refused with the block and the row: " + message);
            bool cleared = true;
            for (std::size_t index = 0; index < 2 * node.OutputShape().width; ++index) cleared = cleared && output[index] == 0.F;
            Check(cleared, "a refused pass leaves no value behind");
        }
    }
    DynamicRangeNode relative(DynamicRangeMode::Relative, 1.F, "speed");
    Columns inverted;
    inverted.Add(250.5F, 260.F, 240.F);
    Check(Contains(MessageOf([&] { Run(relative, inverted); }), "value 250.5, minimum 260, maximum 240"),
        "the message gives what was read");
    Columns unbounded;
    unbounded.Add(3e38F, 0.F, std::numeric_limits<float>::denorm_min());
    Check(Contains(MessageOf([&] { Run(relative, unbounded); }), "too large for a float"), "a result past a float is refused");
    DynamicRangeNode margins(DynamicRangeMode::Margins, 1e-30F);
    Columns high;
    high.Add(0.F, 0.F, 1e30F);
    Check(Contains(MessageOf([&] { Run(margins, high); }), "too large for a float"), "so is the second margin alone");
    for (float const scale : {0.F, -1.F, nan, infinity})
    {
        Check(Contains(MessageOf([&] { DynamicRangeNode(DynamicRangeMode::Margins, scale); }), "finite and positive"),
            "a scale of " + std::to_string(scale) + " is refused");
    }
}

/** @brief The gradients of the three inputs against centred differences of the formulas, in double. */
void Gradients()
{
    auto const loss = [](DynamicRangeMode mode, std::array<double, 3> const& x) {
        double const relative = (x[0] - x[1]) / (x[2] - x[1]);
        if (mode == DynamicRangeMode::Relative) return 0.7 * relative;
        if (mode == DynamicRangeMode::Centered) return 0.7 * (2.0 * relative - 1.0);
        return 0.7 * (x[0] - x[1]) / 4.0 - 1.3 * (x[2] - x[0]) / 4.0;
    };
    for (DynamicRangeMode const mode : Modes)
    {
        DynamicRangeNode node(mode, 4.F);
        Columns columns;
        columns.Add(2.5F, 1.F, 6.F);
        Run(node, columns);
        std::array<float, 3> gradients{1.F, 1.F, 1.F};
        std::array<float*, 3> const targets{&gradients[0], &gradients[1], &gradients[2]};
        std::array<float, 2> const seed{0.7F, -1.3F};
        node.Backward(seed.data(), targets.data(), 1);
        for (std::size_t input = 0; input < 3; ++input)
        {
            std::array<double, 3> above{2.5, 1.0, 6.0};
            std::array<double, 3> below = above;
            above[input] += 1e-5;
            below[input] -= 1e-5;
            double const expected = (loss(mode, above) - loss(mode, below)) / 2e-5;
            Check(std::abs(gradients[input] - 1.0 - expected) < 1e-6, "gradient of input " + std::to_string(input)
                    + " in mode " + std::to_string(static_cast<int>(mode)) + ", added to what was there");
        }
    }
}

std::filesystem::path const Fixture{PPOKIT_DYNAMIC_RANGE_PROJECT};
std::filesystem::path const Team{PPOKIT_TEAM_LINE_GRAPH_PROJECT};

Json Read(std::filesystem::path const& path)
{
    std::ifstream file(path);
    return Json::parse(file);
}

schema::TaskSchema TaskOf(Json const& task)
{
    return schema::ParseTaskSchema(task.dump(), "task.json");
}

schema::BlockGraphSchema GraphsOf(Json const& network, schema::TaskSchema const& task)
{
    return schema::ParseBlockGraph(network.dump(), "network.json", task);
}

schema::BlockSpec const& BlockOf(schema::BlockNetworkSpec const& network, std::string const& name)
{
    for (schema::BlockSpec const& block : network.blocks)
    {
        if (block.name == name) return block;
    }
    throw std::runtime_error("no block " + name);
}

void Expect(Json const& network, Json const& task, std::string const& description, std::string const& message)
{
    std::string const refusal = MessageOf([&] { GraphsOf(network, TaskOf(task)); });
    Check(Contains(refusal, message), description + ", got: " + (refusal.empty() ? "no refusal" : refusal));
}

void InNetworkJson()
{
    Json const task = Read(Fixture / "task.json");
    Json const network = Read(Fixture / "network.json");
    schema::TaskSchema const parsed = TaskOf(task);
    Check(schema::BlockTypeFromName("dynamic_range") == schema::BlockType::DynamicRange
            && schema::BlockInputPorts(schema::BlockType::DynamicRange, 0)
                == std::vector<std::string>{"value", "minimum", "maximum"},
        "a block type with three named ports");

    schema::BlockSpec const margins = BlockOf(GraphsOf(network, parsed).actor, "range");
    Check(margins.rangeMode == DynamicRangeMode::Margins && margins.scale == 100.F
            && margins.output == graph::Shape::Vector(2),
        "margins: two values, in units of the scale");
    for (char const* const mode : {"", "relative", "centered"})
    {
        Json changed = network;
        Json& range = changed["actor"]["nodes"]["range"];
        range = Json{{"type", "dynamic_range"}};
        if (*mode != '\0') range["mode"] = mode;
        schema::BlockSpec const block = BlockOf(GraphsOf(changed, parsed).actor, "range");
        Check(block.output == graph::Shape::Vector(1)
                && block.rangeMode
                    == (std::string(mode) == "centered" ? DynamicRangeMode::Centered : DynamicRangeMode::Relative),
            std::string("mode '") + mode + "': one value");
    }

    auto const ranged = [&](Json const& range) {
        Json changed = network;
        changed["actor"]["nodes"]["range"] = range;
        return changed;
    };
    Expect(ranged({{"type", "dynamic_range"}, {"mode", "percent"}}), task, "an unknown mode is refused",
        "actor.nodes.range.mode: expected \"relative\"");
    Expect(ranged({{"type", "dynamic_range"}, {"mode", 1}}), task, "a mode that is no text is refused",
        "actor.nodes.range.mode: expected \"relative\"");
    Expect(ranged({{"type", "dynamic_range"}, {"mode", "margins"}}), task, "margins need their scale",
        "actor.nodes.range.scale: missing");
    Expect(ranged({{"type", "dynamic_range"}, {"scale", 100}}), task, "a scale without margins is refused",
        "actor.nodes.range.scale: a scale divides the margins");
    for (Json const& scale : {Json(0), Json(-100), Json(1e300), Json(1e-300), Json("100"), Json(nullptr)})
    {
        Expect(ranged({{"type", "dynamic_range"}, {"mode", "margins"}, {"scale", scale}}), task,
            "scale " + scale.dump() + " is refused", "actor.nodes.range.scale: expected a positive number");
    }
    Expect(ranged({{"type", "dynamic_range"}, {"activation", "tanh"}}), task, "an unknown setting is refused",
        "actor.nodes.range.activation");

    auto const wired = [&](Json const& edges) {
        Json changed = network;
        changed["actor"]["edges"] = edges;
        return changed;
    };
    Json const edges = network["actor"]["edges"];
    Json without = edges;
    without.erase(5);
    without.push_back(Json::array({"maximum", "trunk2"}));
    Json unwired = wired(without);
    unwired["actor"]["nodes"]["trunk2"] = Json{{"type", "dense"}, {"width", 2}};
    Expect(unwired, task, "a port without a wire is refused", "actor.nodes.range.maximum: input port is not wired");
    Json unnamed = edges;
    unnamed[3] = Json::array({"speed", "range"});
    Expect(wired(unnamed), task, "a wire must name its port", "name one (value, minimum or maximum)");
    Json twice = edges;
    twice[4] = Json::array({"minimum", "range.value"});
    Expect(wired(twice), task, "two wires on a port are refused", "port 'range.value' is already wired from 'speed'");
    Json whole = edges;
    whole[3] = Json::array({"flight", "range.value"});
    Json wide = wired(whole);
    Expect(wide, task, "a port reads one value", "actor.nodes.range.value: expects vector[1], node 'flight' gives vector[3]: "
                                                 "keep the one value it reads with a select block");
    Json same = network;
    same["actor"]["nodes"]["maximum"]["indices"] = Json::array({1});
    Expect(same, task, "the two limits are two fields",
        "actor.nodes.range.maximum: reads 'tas_min_mps' of observation.flight, as the port minimum does");
    Json layer = network;
    layer["actor"]["nodes"]["minimum"] = Json{{"type", "dense"}, {"width", 1}};
    Expect(layer, task, "the output of a layer is no limit",
        "actor.nodes.range.minimum: a dynamic range reads the values as the environment writes them");
}

/** @brief The fields are followed through select and concat blocks, whatever their order. */
void FollowsTheFields()
{
    Json task = Read(Fixture / "task.json");
    task["observation"]["other"] = Json{{"fields", {"a", "b"}}, {"normalize", "running"}};
    task["observation"]["flight"]["normalize"] = Json{{"mode", "running"}, {"exclude", {"tas_mps", "tas_min_mps", "tas_max_mps"}}};
    Json network = Read(Fixture / "network.json");
    network["critic"] = Json::parse(R"({"nodes": {"in": {"type": "input", "from": "observation.other"}, "value": {"type": "value"}},
        "edges": [["in", "value"]]})");
    Check(MessageOf([&] { GraphsOf(network, TaskOf(task)); }).empty(), "fields left out of the normalization are accepted");

    // joined = [a, b, tas_mps, tas_min_mps, tas_max_mps]: the ports read values 2, 3 and 4 of it.
    Json& actor = network["actor"];
    actor["nodes"]["other"] = Json{{"type", "input"}, {"from", "observation.other"}};
    actor["nodes"]["joined"] = Json{{"type", "concat"}};
    actor["nodes"]["speed"]["indices"] = Json::array({2});
    actor["nodes"]["minimum"]["indices"] = Json::array({3});
    actor["nodes"]["maximum"]["indices"] = Json::array({4});
    actor["edges"][0] = Json::array({"joined", "speed"});
    actor["edges"][1] = Json::array({"joined", "minimum"});
    actor["edges"][2] = Json::array({"joined", "maximum"});
    actor["edges"].push_back(Json::array({"other", "joined.in1"}));
    actor["edges"].push_back(Json::array({"flight", "joined.in2"}));
    Check(MessageOf([&] { GraphsOf(network, TaskOf(task)); }).empty(), "the exact fields are followed through a concat");
    actor["nodes"]["minimum"]["indices"] = Json::array({1});
    Expect(network, task, "a normalized value behind a concat is refused with its name",
        "actor.nodes.range.minimum: reads 'b' of observation.other, which \"normalize\" in task.json changes");
    actor["nodes"]["minimum"]["indices"] = Json::array({3});
    task["observation"]["flight"]["normalize"]["exclude"] = Json::array({"tas_mps", "tas_min_mps"});
    Expect(network, task, "one normalized limit is enough to refuse",
        "actor.nodes.range.maximum: reads 'tas_max_mps' of observation.flight, which \"normalize\" in task.json changes");
}

std::uint64_t IdentityOf(Json const& network, schema::TaskSchema const& task)
{
    return schema::ArtifactIdentityOf(task, GraphsOf(network, task)).graphHash;
}

using Learner = graph::GraphLearner<3, 1>;

core::PpoSettings Settings(std::uint32_t seed)
{
    core::PpoSettings settings;
    settings.actorLearningRate = 3e-3;
    settings.criticLearningRate = 3e-3;
    settings.minibatch = 64;
    settings.epochs = 4;
    settings.seed = seed;
    return settings;
}

Learner MakeLearner(schema::TaskSchema const& task, schema::BlockGraphSchema const& graphs, std::uint32_t seed)
{
    return Learner(schema::BuildGraph(graphs.actor), schema::BuildGraph(graphs.critic),
        schema::MakePolicyLayout(graphs, task), Settings(seed));
}

std::vector<float> Weights(graph::Graph& network)
{
    std::vector<float> weights;
    for (graph::Parameter const* const parameter : network.Parameters())
    {
        weights.insert(weights.end(), parameter->value.begin(), parameter->value.end());
    }
    return weights;
}

/** @brief A speed that never changes between limits that move at every step: the right throttle follows them alone. */
class MovingLimits final
{
public:
    std::array<float, 3> Reset()
    {
        step_ = 0;
        return Show();
    }

    runtime::StepOutcome<double> Step(std::array<float, 1> const& action, std::array<float, 3>& next)
    {
        double const error = action[0] - Wanted();
        ++step_;
        next = Show();
        return {-error * error, step_ == 32 ? runtime::StepEnd::Truncated : runtime::StepEnd::Running};
    }

    /** @brief What the throttle should be: the middle of the limits, seen from the speed. */
    float Wanted() const noexcept { return 0.8F * std::sin(0.7F * static_cast<float>(step_)); }

private:
    std::array<float, 3> Show() const noexcept
    {
        float const middle = 250.F + 100.F * Wanted();
        float const half = 30.F + 20.F * std::cos(1.1F * static_cast<float>(step_));
        return {250.F, middle - half, middle + half};
    }

    int step_ = 0;
};

/** @brief Trains, saves, loads and refuses the weights of a network that looks the same and is not. */
void OneAgent()
{
    schema::TaskSchema const task = TaskOf(Read(Fixture / "task.json"));
    Json const network = Read(Fixture / "network.json");
    schema::BlockGraphSchema const graphs = GraphsOf(network, task);
    Learner learner = MakeLearner(task, graphs, 17);
    std::vector<float> const before = Weights(learner.Actor());
    MovingLimits game;
    Learner::Buffer buffer(256);
    runtime::RolloutCollector<MovingLimits, Learner, Learner::Buffer> collector(game, learner);
    collector.Collect(buffer);
    double const first = collector.Statistics().MeanReturn();
    for (int update = 0; update < 40; ++update)
    {
        learner.Update(buffer);
        collector.ResetStatistics();
        collector.Collect(buffer);
    }
    double const last = collector.Statistics().MeanReturn();
    Check(Weights(learner.Actor()) != before && last > 0.5 * first, "a layer after the block learns to follow the limits ("
            + std::to_string(first) + " -> " + std::to_string(last) + ")");

    std::filesystem::path const file = std::filesystem::temp_directory_path() / "ppokit_dynamic_range.ppokit";
    auto const identity = schema::ArtifactIdentityOf(task, graphs);
    learner.SaveTraining(file, identity);
    Learner reopened = MakeLearner(task, graphs, 29);
    reopened.LoadTraining(file, identity);
    bool same = true;
    for (Expected const& line : Table)
    {
        std::array<float, 3> const observation{line.value, line.minimum, line.maximum};
        same = same && learner.Mean(observation) == reopened.Mean(observation)
            && learner.Value(observation) == reopened.Value(observation);
    }
    Check(same, "a model saved and opened again decides the same, bit for bit");

    // The same tensors with another meaning.
    auto const refuses = [&](Json const& saved, Json const& asked, std::string const& what) {
        schema::BlockGraphSchema const from = GraphsOf(saved, task);
        schema::BlockGraphSchema const to = GraphsOf(asked, task);
        MakeLearner(task, from, 17).SaveTraining(file, schema::ArtifactIdentityOf(task, from));
        Learner other = MakeLearner(task, to, 41);
        std::vector<float> const actor = Weights(other.Actor());
        std::vector<float> const critic = Weights(other.Critic());
        for (bool const training : {true, false})
        {
            std::string const refusal = MessageOf([&] {
                if (training) other.LoadTraining(file, schema::ArtifactIdentityOf(task, to));
                else other.LoadPolicy(file, schema::ArtifactIdentityOf(task, to));
            });
            Check(Contains(refusal, "trained for another network"), what + ": its weights are refused, got: " + refusal);
            Check(Weights(other.Actor()) == actor && Weights(other.Critic()) == critic, what + ": nothing was loaded");
        }
    };
    auto const inMode = [&](Json const& range) {
        Json changed = network;
        changed["actor"]["nodes"]["range"] = range;
        return changed;
    };
    Json const relative = inMode({{"type", "dynamic_range"}, {"mode", "relative"}});
    refuses(relative, inMode({{"type", "dynamic_range"}, {"mode", "centered"}}), "relative, then centered");
    refuses(network, inMode({{"type", "dynamic_range"}, {"mode", "margins"}, {"scale", 101}}), "another scale");
    Check(IdentityOf(relative, task) == IdentityOf(inMode({{"type", "dynamic_range"}}), task),
        "the default mode written or not is the same network");
    Json swapped = network;
    swapped["actor"]["edges"][4] = Json::array({"maximum", "range.minimum"});
    swapped["actor"]["edges"][5] = Json::array({"minimum", "range.maximum"});
    Check(IdentityOf(network, task) != IdentityOf(swapped, task), "the wiring of the ports is part of the identity");
    std::filesystem::remove(file);
}

/** @brief One pass over many environments gives what each gives alone, and an invalid one changes nothing. */
void ManyEnvironments()
{
    schema::TaskSchema const task = TaskOf(Read(Fixture / "task.json"));
    schema::BlockGraphSchema const graphs = GraphsOf(Read(Fixture / "network.json"), task);
    graph::GraphLearnerCore together(schema::BuildGraph(graphs.actor), schema::BuildGraph(graphs.critic),
        schema::MakePolicyLayout(graphs, task), Settings(17), 3, 1);
    Learner alone = MakeLearner(task, graphs, 17);
    together.ReserveEnvironments(TableRows);
    std::vector<std::array<float, 3>> observations;
    std::vector<float const*> rows;
    for (Expected const& line : Table) observations.push_back({line.value, line.minimum, line.maximum});
    for (auto const& observation : observations) rows.push_back(observation.data());
    std::array<double, TableRows> values{};
    std::array<std::uint32_t, TableRows> environments{};
    for (std::size_t row = 0; row < TableRows; ++row) environments[row] = static_cast<std::uint32_t>(row);
    together.ValueAll(environments.data(), rows.data(), values.data(), TableRows);
    bool same = true;
    for (std::size_t row = 0; row < TableRows; ++row) same = same && values[row] == alone.Value(observations[row]);
    Check(same, "a batch of environments gives the values of each");

    std::vector<float> const weights = Weights(together.Actor());
    observations[2] = {250.F, 260.F, 240.F};
    std::string const refusal =
        MessageOf([&] { together.ValueAll(environments.data(), rows.data(), values.data(), TableRows); });
    Check(Contains(refusal, "dynamic range 'range': environment 2 reads"), "a wrong row of a batch is named: " + refusal);

    // Past the first batch of the pass too.
    constexpr std::size_t Many = 200;
    graph::GraphLearnerCore crowd(schema::BuildGraph(graphs.actor), schema::BuildGraph(graphs.critic),
        schema::MakePolicyLayout(graphs, task), Settings(17), 3, 1);
    crowd.ReserveEnvironments(Many);
    std::vector<std::array<float, 3>> crowdRows(Many, {250.F, 200.F, 300.F});
    crowdRows[170] = {250.F, 300.F, 200.F};
    std::vector<float const*> crowdPointers;
    for (auto const& row : crowdRows) crowdPointers.push_back(row.data());
    std::vector<std::array<float, 1>> crowdActions(Many);
    std::vector<float*> actionPointers;
    for (auto& action : crowdActions) actionPointers.push_back(action.data());
    std::vector<double> crowdValues(Many);
    std::vector<double> logProbabilities(Many);
    std::string const inCrowd = MessageOf([&] {
        crowd.DecideAll(crowdPointers.data(), actionPointers.data(), logProbabilities.data(), crowdValues.data(), Many);
    });
    Check(Contains(inCrowd, "environment 170 reads"), "a wrong environment is named whatever its batch: " + inCrowd);

    Learner::Buffer collected(64);
    MovingLimits game;
    runtime::RolloutCollector<MovingLimits, Learner, Learner::Buffer>(game, alone).Collect(collected);
    std::vector<float> const before = Weights(alone.Actor());
    Learner::Buffer buffer(64);
    for (std::size_t row = 0; row < collected.Size(); ++row)
    {
        auto transition = collected[row];
        if (row == 40) transition.observation = {250.F, 260.F, 240.F};
        buffer.Append(transition);
    }
    Check(Contains(MessageOf([&] { alone.Update(buffer); }), "dynamic range 'range'"), "an update meets the wrong row");
    Check(Weights(alone.Actor()) == before, "the interrupted update is undone");
}

constexpr std::size_t Agents = 3;
constexpr int EpisodeSteps = 8;
constexpr int DestroyedAt = 4;

/** @brief The team of tests/fixtures/team_line_graph, its actor reading a range, with or without a memory. */
struct TeamNetworks final
{
    explicit TeamNetworks(bool memory)
    {
        Json taskText = Read(Team / "task.json");
        taskText["observation"] = Read(Fixture / "task.json")["observation"];
        Json graphText = Read(Team / "network.json");
        Json actor = Read(Fixture / "network.json")["actor"];
        actor["nodes"]["embed"] = memory ? Json{{"type", "gru"}, {"width", 4}} : Json{{"type", "dense"}, {"width", 4}};
        actor["edges"][6] = Json::array({"range", "embed"});
        actor["edges"].push_back(Json::array({"embed", "trunk"}));
        graphText["actor"] = actor;
        text = graphText;
        taskJson = taskText;
        task = TaskOf(taskText);
        graphs = GraphsOf(graphText, task);
    }

    Json text;
    Json taskJson;
    schema::TaskSchema task;
    schema::BlockGraphSchema graphs;
};

struct TrainedTeam final
{
    std::vector<float> actions;
    std::vector<float> weights;
};

/**
 * @brief Two updates of a team whose second agent is destroyed half-way through each episode, its row then
 *        filled with `ignored`; the third slot is empty.
 * @param wrongAt Clock at which the first agent, alive, shows limits in the wrong order; -1 for never.
 */
TrainedTeam TrainTeam(TeamNetworks const& networks, float ignored, int wrongAt = -1)
{
    core::PpoSettings settings;
    settings.seed = 29;
    settings.minibatch = 8;
    settings.epochs = 2;
    graph::TeamGraphLearner learner(networks.task, networks.graphs, settings, 2 * EpisodeSteps, 1, 4);
    std::vector<float> observations(Agents * 3);
    std::vector<float> actions(Agents);
    std::array<std::uint8_t, Agents> available{};
    auto const show = [&](int clock) {
        int const step = clock % EpisodeSteps;
        available = {static_cast<std::uint8_t>(step < DestroyedAt ? 1 : 0), 1, 0};
        for (std::size_t agent = 0; agent < Agents; ++agent)
        {
            float const low = 200.F + 40.F * std::sin(static_cast<float>(clock) + static_cast<float>(agent));
            std::array<float, 3> row{ignored, ignored, ignored};
            if (available[agent] != 0) row = {250.F, low, low + 60.F + 5.F * static_cast<float>(step)};
            if (agent == 1 && clock == wrongAt) std::swap(row[1], row[2]);
            std::copy(row.begin(), row.end(), observations.begin() + static_cast<std::ptrdiff_t>(3 * agent));
        }
    };
    TrainedTeam trained;
    for (int clock = 0; clock < 4 * EpisodeSteps; ++clock)
    {
        show(clock);
        learner.Act(observations.data(), available.data(), actions.data(), false);
        trained.actions.insert(trained.actions.end(), actions.begin(), actions.end());
        bool const last = clock % EpisodeSteps == EpisodeSteps - 1;
        std::array<double, Agents> const rewards{0.5 - actions[1], actions[1], 0.0};
        // A real end: nobody needs the limits of the last observation, even of a living agent.
        if (last) std::fill(observations.begin(), observations.end(), 0.F);
        else show(clock + 1);
        learner.Observe(observations.data(), available.data(), rewards.data(),
            last ? runtime::StepEnd::Terminated : runtime::StepEnd::Running);
    }
    Check(learner.Updates() == 2, "a team trains through a dynamic range");
    trained.weights = Weights(learner.Models().Actor());
    std::vector<float> const critic = Weights(learner.Models().Critic());
    trained.weights.insert(trained.weights.end(), critic.begin(), critic.end());
    return trained;
}

/** @brief A destroyed agent and an empty slot have no limits; a living one must have them in order. */
void TeamWithALoss()
{
    for (bool const memory : {false, true})
    {
        std::string const name = memory ? "with a memory" : "without memory";
        TeamNetworks const networks(memory);
        TrainedTeam const zeros = TrainTeam(networks, 0.F);
        Check(tests::SameValues(zeros.weights, TrainTeam(networks, 0.F).weights), name + ": two trainings are the same");
        bool idle = true;
        for (int clock = 0; clock < 4 * EpisodeSteps; ++clock)
        {
            idle = idle && (clock % EpisodeSteps < DestroyedAt || zeros.actions[static_cast<std::size_t>(clock) * Agents] == 0.F);
        }
        Check(idle, name + ": a destroyed agent does not act");
        for (float const ignored : {1.F, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()})
        {
            TrainedTeam const other = TrainTeam(networks, ignored);
            Check(other.actions == zeros.actions && other.weights == zeros.weights,
                name + ": the row of a destroyed agent changes nothing (" + std::to_string(ignored) + ")");
        }
        std::string const refusal = MessageOf([&] { TrainTeam(networks, 0.F, 13); });
        // The first agent is destroyed by then: the batch starts with the second one.
        Check(Contains(refusal, "dynamic range 'range': agent 1 reads") && Contains(refusal, "minimum must be below the maximum"),
            name + ": limits in the wrong order stop a living agent: " + refusal);
    }
}

/** @brief The critic of a team reads what the actor computed: no raw limit there. */
void TeamCriticHasNoRawField()
{
    TeamNetworks const networks(false);
    Json text = networks.text;
    Json& critic = text["critic"];
    critic["nodes"]["range"] = Json{{"type", "dynamic_range"}};
    critic["edges"].push_back(Json::array({"living_fraction", "range.value"}));
    critic["edges"].push_back(Json::array({"team_fraction", "range.minimum"}));
    critic["edges"].push_back(Json::array({"team_fraction", "range.maximum"}));
    critic["edges"].push_back(Json::array({"range", "all.in6"}));
    Expect(text, networks.taskJson, "a critic group is no measure", "Put the dynamic range in the actor");
}

} // namespace

int main()
{
    try
    {
        ValuesOfTheTable();
        NarrowAndExtremeIntervals();
        RefusedRows();
        Gradients();
        InNetworkJson();
        FollowsTheFields();
        OneAgent();
        ManyEnvironments();
        TeamWithALoss();
        TeamCriticHasNoRawField();
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: unexpected exception: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0)
    {
        std::cerr << failures << " dynamic range check(s) failed\n";
        return 1;
    }
    std::cout << "PPOKit dynamic range tests passed\n";
    return 0;
}
