// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/tests/compute/compute_tests.cpp
 * @brief The operations against the same C++, the plans against their recipe, the hash, the refusals, the allocations.
 */
#include "ppokit/compute/input_comparison.hpp"
#include "ppokit/compute/plan.hpp"
#include "ppokit/compute/project_task.hpp"
#include "ppokit/schema/compute_schema.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <new>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace ppokit;
using compute::Operation;
using Json = nlohmann::ordered_json;

std::atomic<long> allocations{0};
/** @brief ComputationHash of tests/fixtures/compute/compute.json. */
constexpr std::uint64_t PinnedCraneHash = 2957710792358423182ULL;
/** @brief ComputationHash of Fleet(), which reads a set. */
constexpr std::uint64_t PinnedFleetHash = 13606431567031664819ULL;

int failures = 0;
int checks = 0;

void Check(bool condition, std::string const& what)
{
    ++checks;
    if (condition) return;
    if (++failures <= 40) std::cerr << "FAILED: " << what << '\n';
}

void CheckRefused(std::function<void()> const& body, std::vector<std::string> const& words, std::string const& what)
{
    try
    {
        body();
    }
    catch (std::exception const& refusal)
    {
        std::string const message = refusal.what();
        for (std::string const& word : words)
            Check(message.find(word) != std::string::npos, what + ": \"" + message + "\" does not say \"" + word + "\"");
        return;
    }
    Check(false, what + ": accepted");
}

/** @brief The same bits, every NaN being the same. */
template<typename T>
bool Same(T a, T b)
{
    return std::memcmp(&a, &b, sizeof a) == 0 || (std::isnan(a) && std::isnan(b));
}

/** @brief An operation written directly, apart from the table under test. */
template<typename T>
T Direct(Operation operation, T a, T b, T c)
{
    switch (operation)
    {
    case Operation::Negate: return -a;
    case Operation::Absolute: return std::fabs(a);
    case Operation::SquareRoot: return std::sqrt(a);
    case Operation::Sine: return std::sin(a);
    case Operation::Cosine: return std::cos(a);
    case Operation::ArcSine: return std::asin(a);
    case Operation::HyperbolicTangent: return std::tanh(a);
    case Operation::Add: return a + b;
    case Operation::Subtract: return a - b;
    case Operation::Multiply: return a * b;
    case Operation::Divide: return a / b;
    case Operation::Remainder: return std::remainder(a, b);
    case Operation::CopySign: return std::copysign(a, b);
    case Operation::Less: return a < b ? T(1) : T(0);
    case Operation::LessEqual: return a <= b ? T(1) : T(0);
    case Operation::Greater: return a > b ? T(1) : T(0);
    case Operation::Clamp:
        if (a < b) return b;
        return a > c ? c : a;
    case Operation::Choose: return a != T(0) ? b : c;
    case Operation::ToSingle: return static_cast<float>(a);
    case Operation::ArcTangent: return std::atan2(a, b);
    case Operation::Minimum: return std::min(a, b);
    case Operation::Maximum: return std::max(a, b);
    }
    return a;
}

constexpr std::array<Operation, 22> All{Operation::Negate, Operation::Absolute, Operation::SquareRoot, Operation::Sine, Operation::Cosine,
    Operation::ArcSine, Operation::HyperbolicTangent, Operation::Add, Operation::Subtract, Operation::Multiply, Operation::Divide,
    Operation::Remainder, Operation::CopySign, Operation::Less, Operation::LessEqual, Operation::Greater, Operation::Clamp, Operation::Choose,
    Operation::ToSingle, Operation::ArcTangent, Operation::Minimum, Operation::Maximum};

/** @brief `operation` alone in a plan, on three signals. */
compute::Recipe Alone(Operation operation, bool single)
{
    compute::Recipe recipe;
    for (char const* name : {"x", "y", "z"}) recipe.signals.push_back({name, schema::SignalKind::Number, 1, "", "", {}});
    recipe.blocks = {"alone"};
    std::array<std::uint32_t, 3> in{};
    for (std::uint32_t k = 0; k < 3; ++k) in[k] = recipe.AddSignal(k, 0, 0);
    recipe.outputs.push_back({"group.value", recipe.Add(operation, single, 0, in[0], in[1], in[2]), 0});
    recipe.groups.push_back({"group", false, 1});
    return recipe;
}

void TestOperations()
{
    double const inf = std::numeric_limits<double>::infinity();
    double const nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> const edges{0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 1.5, 2.0, 2.5, 3.141592653589793, -3.141592653589793, 6.283185307179586, 1e-6,
        1e-13, 1e-310, -1e-310, 1e-45, 1e30, -1e30, 1e300, 0.1, 1.0000000000000002, inf, -inf, nan};
    std::mt19937_64 random(1);
    for (Operation const operation : All)
    {
        std::string const name = compute::OperationName(operation);
        compute::Runner inDouble(compute::Plan::Compile(Alone(operation, false)));
        compute::Runner inFloat(compute::Plan::Compile(Alone(operation, true)));
        std::uint64_t wrong = 0;
        std::uint64_t wrongPlan = 0;
        auto const one = [&](double a, double b, double c) {
            double const expected = Direct<double>(operation, a, b, c);
            wrong += Same(compute::Apply(operation, false, a, b, c), expected) ? 0 : 1;
            float const fa = static_cast<float>(a), fb = static_cast<float>(b), fc = static_cast<float>(c);
            float const expectedFloat = Direct<float>(operation, fa, fb, fc);
            double const got = compute::Apply(operation, true, fa, fb, fc);
            wrong += Same(static_cast<float>(got), expectedFloat) && Same(got, static_cast<double>(expectedFloat)) ? 0 : 1;
            auto const planned = [&](compute::Runner& runner, std::array<double, 3> const& in, float wanted) {
                float out = -7.F;
                try
                {
                    runner.Run(in.data(), &out);
                }
                catch (std::runtime_error const&)
                {
                    return !std::isfinite(wanted) && out == -7.F;
                }
                return Same(out, wanted);
            };
            wrongPlan += planned(inDouble, {a, b, c}, static_cast<float>(expected)) ? 0 : 1;
            wrongPlan += planned(inFloat, {fa, fb, fc}, expectedFloat) ? 0 : 1;
        };
        for (double const a : edges)
            for (double const b : edges)
                for (double const c : edges) one(a, b, c);
        for (int draw = 0; draw < 200000; ++draw)
        {
            // Any bits, then usual values.
            std::array<double, 3> in{};
            for (double& value : in)
            {
                std::uint64_t const bits = random();
                float any = 0.F;
                std::uint32_t const low = static_cast<std::uint32_t>(bits);
                std::memcpy(&any, &low, sizeof any);
                value = draw % 2 == 0 ? static_cast<double>(any) : (static_cast<double>(bits >> 11U) * 0x1p-53 - 0.5) * 20.0;
            }
            one(in[0], in[1], in[2]);
        }
        Check(wrong == 0, name + ": " + std::to_string(wrong) + " results are not those of the same C++");
        Check(wrongPlan == 0, name + ": " + std::to_string(wrongPlan) + " results of a plan are not those of the same C++");
    }
    // Written down, for a reader and for a library that would not follow IEEE 754.
    auto const gives = [&](Operation operation, double a, double b, double c, double expected, char const* what) {
        Check(Same(compute::Apply(operation, false, a, b, c), expected), what);
        Check(Same(compute::Apply(operation, true, a, b, c), expected), std::string(what) + ", float");
    };
    gives(Operation::Divide, 1, 0, 0, inf, "1 / 0");
    gives(Operation::Divide, 1, -0.0, 0, -inf, "1 / -0");
    gives(Operation::Divide, 0, 0, 0, nan, "0 / 0");
    gives(Operation::SquareRoot, -1, 0, 0, nan, "sqrt(-1)");
    gives(Operation::SquareRoot, -0.0, 0, 0, -0.0, "sqrt(-0)");
    gives(Operation::ArcSine, 1.5, 0, 0, nan, "asin(1.5)");
    gives(Operation::ArcTangent, 0, 0, 0, 0, "atan2(0, 0)");
    gives(Operation::Minimum, nan, 1, 0, nan, "the first side stays when one is NaN");
    gives(Operation::Remainder, 2.5, 1, 0, 0.5, "2.5 is nearer to 2, which is even");
    gives(Operation::Remainder, 1.5, 1, 0, -0.5, "1.5 is nearer to 2, which is even");
    gives(Operation::Remainder, 1, 0, 0, nan, "remainder by 0");
    gives(Operation::CopySign, 2, -0.0, 0, -2, "-0 is negative");
    gives(Operation::Less, nan, 1, 0, 0, "NaN is not less");
    gives(Operation::Greater, nan, 1, 0, 0, "NaN is not greater");
    gives(Operation::LessEqual, nan, nan, 0, 0, "NaN is not equal");
    gives(Operation::Clamp, nan, 0, 1, nan, "NaN goes through a clamp");
    gives(Operation::Clamp, -5, 1, -1, 1, "the lower bound wins when the bounds are crossed");
    gives(Operation::Clamp, 5, 1, -1, -1, "the upper bound when the bounds are crossed");
    gives(Operation::Choose, -0.0, 1, 2, 2, "-0 is not a yes");
    Check(compute::Apply(Operation::ToSingle, false, 1e-6) == static_cast<double>(1e-6F), "to_single rounds in double too");
    Check(compute::Apply(Operation::ToSingle, true, 1e-6) == static_cast<double>(1e-6F), "to_single rounds");
    Check(compute::Apply(Operation::ToSingle, true, 1e300) == inf, "to_single beyond the largest float");
}

/** @brief Random recipes, choices inside choices: the plan gives what the recipe says, computed in full. */
void TestPlansAgainstRecipes()
{
    std::mt19937 random(7);
    std::uint64_t wrong = 0;
    std::uint64_t accepted = 0;
    std::uint64_t refused = 0;
    std::uint64_t unsettled = 0;
    for (int trial = 0; trial < 6000; ++trial)
    {
        compute::Recipe recipe;
        recipe.signals = {{"v", schema::SignalKind::Vector, 3, "", "", {}}, {"n", schema::SignalKind::Number, 1, "", "", {}}};
        recipe.blocks = {"b"};
        for (std::uint32_t k = 0; k < 3; ++k) (void)recipe.AddSignal(0, k, 0);
        (void)recipe.AddSignal(1, 0, 0);
        (void)recipe.AddConstant(0.5, 0);
        (void)recipe.AddConstant(-2.0, 0);
        std::size_t const count = 5 + random() % 40;
        for (std::size_t k = 0; k < count; ++k)
        {
            Operation const operation = random() % 3 == 0 ? Operation::Choose : All[random() % All.size()];
            auto const any = [&] { return static_cast<std::uint32_t>(random() % recipe.terms.size()); };
            // Often the same condition: such choices share their sides.
            std::uint32_t const a = trial % 2 == 0 && operation == Operation::Choose ? static_cast<std::uint32_t>(random() % 2) : any();
            std::uint32_t const b = any(), c = any();
            // Single precision reads floats, as the recipes of the blocks do.
            bool const single = random() % 3 == 0;
            auto const read = [&](std::uint32_t term) { return single ? recipe.Add(Operation::ToSingle, true, 0, term) : term; };
            std::uint32_t const ra = read(a), rb = read(b), rc = read(c);
            (void)recipe.Add(operation, single, 0, ra, rb, rc);
        }
        recipe.groups.push_back({"g", false, 3});
        for (int k = 0; k < 3; ++k) recipe.outputs.push_back({"g.o", static_cast<std::uint32_t>(recipe.terms.size() - 1 - random() % 8), 0});
        compute::Runner runner(compute::Plan::Compile(recipe));
        for (int state = 0; state < 20; ++state)
        {
            std::array<double, 4> in{};
            for (double& value : in) value = random() % 5 == 0 ? 0.0 : (static_cast<double>(random()) / 4294967296.0 - 0.5) * 6.0;
            auto const valuesOf = [&](bool turned) {
                std::vector<double> values;
                for (compute::Term const& term : recipe.terms)
                {
                    if (term.kind == compute::TermKind::Signal) values.push_back(in[term.signal * 3 + term.component]);
                    else if (term.kind == compute::TermKind::Constant) values.push_back(term.constant);
                    else
                    {
                        std::array<double, 3> read{values[term.arguments[0]], values[term.arguments[1]], values[term.arguments[2]]};
                        if (turned && term.operation == Operation::CopySign && std::isnan(read[1])) read[1] = -read[1];
                        values.push_back(term.single ? Direct<float>(term.operation, static_cast<float>(read[0]), static_cast<float>(read[1]),
                                             static_cast<float>(read[2]))
                                                     : Direct<double>(term.operation, read[0], read[1], read[2]));
                    }
                }
                std::array<float, 3> outputs{};
                for (std::size_t k = 0; k < 3; ++k) outputs[k] = static_cast<float>(values[recipe.outputs[k].term]);
                return outputs;
            };
            std::array<float, 3> const expected = valuesOf(false);
            // The sign of "not a number" changes with the compiler: what copysign makes of it is not compared.
            std::array<float, 3> const turned = valuesOf(true);
            bool open = false;
            bool finite = true;
            for (std::size_t k = 0; k < 3; ++k)
            {
                finite = finite && std::isfinite(expected[k]);
                open = open || (std::memcmp(&expected[k], &turned[k], sizeof(float)) != 0 && (std::isfinite(expected[k]) || std::isfinite(turned[k])));
            }
            unsettled += open ? 1 : 0;
            std::array<float, 3> got{9.F, 9.F, 9.F};
            try
            {
                runner.Run(in.data(), got.data());
                ++accepted;
                bool const same = open || (finite && std::memcmp(expected.data(), got.data(), sizeof expected) == 0);
                if (!same && ++wrong <= 3)
                    for (std::size_t k = 0; k < 3; ++k)
                        std::cerr << "recipe " << trial << ", state " << state << ", " << compute::OperationName(recipe.terms[recipe.outputs[k].term].operation)
                                  << ": " << got[k] << " instead of " << expected[k] << '\n';
            }
            catch (std::runtime_error const&)
            {
                ++refused;
                wrong += (finite && !open) || got[0] != 9.F ? 1 : 0;
            }
        }
    }
    std::cout << accepted << " random runs, " << refused << " refused, " << unsettled << " left out\n";
    Check(wrong == 0, std::to_string(wrong) + " runs of a plan are not those of its recipe");
    Check(accepted > 20000 && refused > 500 && unsettled < 500, std::to_string(unsettled) + " runs left out: random recipes give finite and other values");
}

std::string ReadFile(char const* path)
{
    std::ifstream file(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

schema::TaskSchema const& CraneTask()
{
    static schema::TaskSchema const task = schema::LoadTaskSchema(PPOKIT_COMPUTE_FIXTURE "/task.json");
    return task;
}
Json const& Crane()
{
    static Json const file = Json::parse(ReadFile(PPOKIT_COMPUTE_FIXTURE "/compute.json"));
    return file;
}
std::uint64_t HashOf(Json const& file, schema::TaskSchema const& task = CraneTask())
{
    return compute::ComputationHash(compute::Expand(schema::ParseCompute(file.dump(), "compute.json", task))).value();
}

void TestHash()
{
    std::uint64_t const crane = HashOf(Crane());
    // Written down once: another value means that every model trained on a computation is refused.
    Check(crane == PinnedCraneHash, "the hash of the crane is pinned, not " + std::to_string(crane));

    auto const with = [&](std::function<void(Json&)> const& change) {
        Json file = Crane();
        change(file);
        return HashOf(file);
    };
    // What does not count.
    Check(with([](Json& f) {
        std::string text = f.dump();
        for (std::size_t at = 0; (at = text.find("\"bent\"", at)) != std::string::npos;) text.replace(at, 6, "\"other\"");
        for (std::size_t at = 0; (at = text.find("\"bent.", at)) != std::string::npos;) text.replace(at, 6, "\"other.");
        f = Json::parse(text);
    }) == crane, "the name of a block does not count");
    Check(with([](Json& f) {
        Json nodes = Json::object();
        std::vector<std::string> names;
        for (auto const& [name, node] : f["observation"]["nodes"].items()) names.push_back(name);
        for (auto name = names.rbegin(); name != names.rend(); ++name) nodes[*name] = f["observation"]["nodes"][*name];
        f["observation"]["nodes"] = nodes;
        std::reverse(f["observation"]["edges"].begin(), f["observation"]["edges"].end());
    }) == crane, "the order of the blocks and of the edges does not count");
    Check(with([](Json& f) { f["signals"]["signals"].push_back({{"name", "new"}, {"kind", "flag"}}); }) == crane, "a signal nobody reads does not count");
    Check(with([](Json& f) { f["signals"]["signals"][0]["help"] = "text"; }) == crane, "the help of a signal does not count");
    Check(with([](Json& f) {
        f["observation"]["nodes"]["again"] = {{"type", "sin"}};
        f["observation"]["edges"].push_back({"roll", "again"});
        f["observation"]["groups"]["load"]["fields"]["roll_sin"] = "again";
        for (Json& edge : f["observation"]["edges"]) if (edge[0] == "roll_sin") edge[0] = "again";
        f["observation"]["nodes"].erase("roll_sin");
        Json kept = Json::array();
        for (Json const& edge : f["observation"]["edges"]) if (edge[1] != "roll_sin") kept.push_back(edge);
        f["observation"]["edges"] = kept;
    }) == crane, "a block written again does not count");
    Check(with([](Json& f) { f["observation"]["nodes"]["bent"]["precision"] = "double"; }) == crane, "\"double\" written or not");
    // What counts.
    std::vector<std::uint64_t> hashes{crane};
    auto const differs = [&](std::function<void(Json&)> const& change, char const* what) {
        std::uint64_t const hash = with(change);
        Check(std::find(hashes.begin(), hashes.end(), hash) == hashes.end(), what);
        hashes.push_back(hash);
    };
    auto const swap = [](Json& f, std::string const& node, std::string const& a, std::string const& b) {
        for (Json& edge : f["observation"]["edges"])
            if (edge[1] == node + "." + a) edge[1] = node + "." + b;
            else if (edge[1] == node + "." + b) edge[1] = node + "." + a;
    };
    differs([&](Json& f) { swap(f, "turn", "a", "b"); }, "a - b is not b - a");
    differs([&](Json& f) { swap(f, "push_north", "a", "b"); }, "the order of a product counts");
    differs([](Json& f) { f["observation"]["nodes"]["bounded"]["maximum"] = 1.0000000000000002; }, "the last bit of a constant counts");
    differs([](Json& f) { f["observation"]["nodes"]["moving"]["b"] = -0.0; }, "the sign of a zero counts");
    differs([](Json& f) { f["observation"]["nodes"]["bent"]["precision"] = "float"; }, "the precision counts");
    differs([](Json& f) { f["signals"]["signals"][2]["unit"] = "kt"; }, "the unit of a signal read counts");
    differs([](Json& f) { f["signals"]["signals"][2]["names"][0] = "x"; }, "the names of a signal read count");
    differs([](Json& f) {
        f["signals"]["signals"][4]["name"] = "target.track";
        f["observation"]["nodes"]["goal_heading"]["from"] = "signal.target.track";
    }, "the name of a signal read counts");
    differs([](Json& f) { std::swap(f["observation"]["groups"]["load"]["fields"]["roll_sin"], f["observation"]["groups"]["load"]["fields"]["roll_cos"]); },
        "the place of a value counts");
    differs([](Json& f) { f["observation"]["nodes"]["roll_sin"]["type"] = "cos"; }, "the operation counts");
}

std::string const SmallTask = R"({"schema": "ppokit.task/1", "name": "small",
    "observation": {"flight": {"fields": ["speed", "turn"]}, "lidar": {"size": 4}, "goal": {"fields": ["left"]}},
    "actions": {"move": {"head": "gaussian", "names": ["x"], "bounds": [-1, 1]}}, "rewards": {"Goal": {"weight": 1.0}}})";
std::string const SmallCompute = R"({"schema": "ppokit.compute/1",
    "signals": {"schema": "ppokit.signals/1", "signals": [{"name": "speed", "kind": "number", "unit": "m/s"}, {"name": "v", "kind": "vector", "size": 2},
        {"name": "ok", "kind": "flag"}, {"name": "phase", "kind": "category", "names": ["a", "b"]}, {"name": "other", "kind": "number"}]},
    "observation": {
        "nodes": {"speed": {"type": "input", "from": "signal.speed"}, "v": {"type": "input", "from": "signal.v"}, "ok": {"type": "input", "from": "signal.ok"},
            "scaled": {"type": "range", "minimum": 60, "maximum": 480}, "bent": {"type": "soft_saturate"}, "size": {"type": "length"},
            "part": {"type": "divide"}, "chosen": {"type": "if", "else": 0}},
        "edges": [["speed", "scaled"], ["scaled", "bent"], ["v", "size"], ["speed", "part.a"], ["size", "part.b"], ["ok", "chosen.condition"], ["part", "chosen.then"]],
        "groups": {"flight": {"replaces": true, "fields": {"speed": "bent", "turn": "chosen"}}, "lidar": "native", "goal": "native"}},
    "rewards": {}, "actions": {}})";

void TestReader()
{
    schema::TaskSchema const task = schema::ParseTaskSchema(SmallTask, "task.json");
    Json const small = Json::parse(SmallCompute);
    schema::ComputeSchema const read = schema::ParseCompute(SmallCompute, "compute.json", task);
    Check(read.blocks.size() == 8 && read.signals.size() == 3 && read.catalog.signals.size() == 5, "the signals read are apart from those described");
    Check(read.groups.size() == 3 && read.groups[1].native && !read.groups[0].native, "the groups keep their order");

    auto const refuse = [&](std::function<void(Json&)> const& change, std::vector<std::string> const& words) {
        Json file = small;
        change(file);
        CheckRefused([&] { (void)schema::ParseCompute(file.dump(), "compute.json", task); }, words, words.front());
    };
    auto const node = [&](char const* name, Json const& value, std::vector<std::string> const& words) {
        refuse([&](Json& f) { f["observation"]["nodes"][name] = value; }, words);
    };
    auto const edge = [&](Json const& value, std::vector<std::string> const& words) {
        refuse([&](Json& f) { f["observation"]["edges"].push_back(value); }, words);
    };
    refuse([](Json& f) { f["schema"] = "ppokit.compute/2"; }, {"schema"});
    refuse([](Json& f) { f["critic_only"] = Json::array(); }, {"critic_only", "unknown key"});
    refuse([](Json& f) { f["rewards"] = {{"nodes", Json::object()}}; }, {"rewards.edges", "missing"});
    refuse([](Json& f) { f["actions"] = Json::array(); }, {"actions", "expected an object"});
    refuse([](Json& f) { f.erase("signals"); }, {"signals", "missing"});
    refuse([](Json& f) { f.erase("observation"); }, {"observation", "missing"});
    refuse([](Json& f) { f["observation"]["every"] = 2; }, {"observation.every"});
    refuse([](Json& f) { f["signals"]["signals"][1]["size"] = -2; }, {"signals.signals[1].size"});
    refuse([](Json& f) { f["signals"]["signals"][1]["kind"] = "image"; }, {"signals.signals[1].kind", "image"});
    node("speed", {{"type", "input"}, {"from", "signal.sped"}}, {"nodes.speed.from", "sped"});
    node("speed", {{"type", "input"}, {"from", "speed"}}, {"nodes.speed.from"});
    node("speed", {{"type", "input"}, {"from", "signal.phase"}}, {"nodes.speed.from", "category"});
    node("scaled", {{"type", "range"}, {"minimum", 60}, {"maximum", 1e39}, {"precision", "float"}}, {"nodes.scaled.maximum", "too large", "float"});
    node("bent", {{"type", "gru"}}, {"nodes.bent.type", "gru", "soft_saturate"});
    node("bent", {{"type", "soft_saturate"}, {"limit", 2}}, {"nodes.bent.limit", "unknown key"});
    node("bent", {{"type", "soft_saturate"}, {"precision", "half"}}, {"nodes.bent.precision"});
    node("scaled", {{"type", "range"}, {"minimum", 60}, {"maximum", "x"}}, {"nodes.scaled.maximum", "finite"});
    node("scaled", {{"type", "range"}, {"minimum", 60}, {"maximum", {100, 200}}}, {"fields.speed", "'bent' gives 2 values"});
    node("scaled", {{"type", "range"}, {"minimum", {1, 2, 3}}, {"maximum", {1, 2}}}, {"nodes.scaled.maximum", "3", "2"});
    node("scaled", {{"type", "range"}, {"minimum", 60}}, {"edges[0]", "value, minimum, maximum"});
    node("scaled", {{"type", "range"}, {"minimum", 60}, {"maximum", 60}}, {"nodes.scaled.maximum", "greater than the minimum"});
    node("scaled", {{"type", "clamp"}, {"minimum", {0, 5}}, {"maximum", 4}}, {"nodes.scaled.maximum", "greater than the minimum"});
    node("alone", {{"type", "sin"}}, {"nodes.alone.value", "reads nothing"});
    node("alone", {{"type", "sin"}, {"value", 1}}, {"nodes.alone", "constants only"});
    node("alone", {{"type", "input"}, {"from", "signal.other"}}, {"nodes.alone", "not used"});
    node("a b", {{"type", "sin"}}, {"a b", "identifiers"});
    node("ok", {{"type", "input"}, {"from", "signal.speed"}}, {"nodes.chosen.condition", "flag"});
    node("size", {{"type", "to_body_frame"}, {"roll", 0}, {"pitch", 0}, {"heading", 0}}, {"nodes.size.vector", "3", "2"});
    node("size", {{"type", "select"}, {"indices", {0, 2}}}, {"nodes.size.indices[1]", "2 values"});
    node("size", {{"type", "select"}, {"indices", {0, -1}}}, {"nodes.size.indices[1]", "whole number"});
    node("size", {{"type", "select"}, {"indices", {1e300}}}, {"nodes.size.indices[0]", "whole number"});
    node("size", {{"type", "select"}, {"indices", {4294967296LL}}}, {"nodes.size.indices[0]", "whole number"});
    node("size", {{"type", "select"}, {"indices", Json::array()}}, {"nodes.size.indices"});
    edge({"speed", "scaled"}, {"edges[7]", "already has an edge"});
    edge({"speed", "scaled.minimum"}, {"edges[7]", "already has a constant"});
    edge({"speed", "part.c"}, {"edges[7]", "'c'", "a, b"});
    edge({"speed", "part"}, {"edges[7]", "which port"});
    edge({"gone", "part.a"}, {"edges[7]", "unknown source node 'gone'"});
    edge({"speed", "gone"}, {"edges[7]", "unknown target node 'gone'"});
    edge({"speed", "v"}, {"edges[7]", "is an input"});
    edge({"speed"}, {"edges[7]", "expected"});
    refuse([](Json& f) { f["observation"]["edges"][0][0] = "bent"; }, {"observation.edges", "cycle", "'scaled'", "'bent'"});
    refuse([](Json& f) { f["observation"]["edges"][1][0] = "bent"; }, {"observation.edges", "cycle", "'bent'"});
    auto const groups = [&](Json const& value, std::vector<std::string> const& words) {
        refuse([&](Json& f) { f["observation"]["groups"] = value; }, words);
    };
    Json const flight = small["observation"]["groups"]["flight"];
    Json const fields = flight["fields"];
    groups({{"flight", {{"fields", fields}}}, {"lidar", "native"}, {"goal", "native"}}, {"groups.flight", "replaces"});
    groups({{"flight", flight}, {"lidar", "native"}}, {"observation.groups", "'goal'", "not here"});
    groups({{"flight", flight}, {"lidar", "native"}, {"goal", "native"}, {"new", "native"}}, {"groups.new", "no group"});
    groups({{"flight", flight}, {"lidar", "native"}, {"goal", "native"}, {"new", flight}}, {"groups.new.replaces", "no group"});
    groups({{"flight", {{"replaces", true}, {"fields", {{"speed", "bent"}}}}}, {"lidar", "native"}, {"goal", "native"}}, {"groups.flight.fields", "2 values"});
    groups({{"flight", {{"replaces", true}, {"fields", {{"turn", "bent"}, {"speed", "chosen"}}}}}, {"lidar", "native"}, {"goal", "native"}}, {"fields.turn", "'speed'"});
    groups({{"flight", {{"replaces", true}, {"fields", {{"speed", "v"}, {"turn", "chosen"}}}}}, {"lidar", "native"}, {"goal", "native"}}, {"fields.speed", "2 values", "\"v.0\" for the first"});
    groups({{"flight", {{"replaces", true}, {"fields", {{"speed", "gone"}, {"turn", "chosen"}}}}}, {"lidar", "native"}, {"goal", "native"}}, {"fields.speed", "'gone'"});

    // One value of a vector, named by its field: the same computation as a select, hence the same models.
    auto const turnReads = [&](char const* source) {
        Json file = small;
        file["observation"]["groups"]["flight"]["fields"]["turn"] = source;
        return file;
    };
    Json withSelect = turnReads("second");
    withSelect["observation"]["nodes"]["second"] = {{"type", "select"}, {"indices", {1}}};
    withSelect["observation"]["edges"].push_back({"v", "second"});
    auto const alone = [](Json file) {
        // What the fixture computed for this value is no longer read.
        for (char const* name : {"ok", "size", "part", "chosen"}) file["observation"]["nodes"].erase(name);
        Json kept = Json::array();
        for (Json const& wire : file["observation"]["edges"])
        {
            std::string const target = wire[1].get<std::string>();
            if (target == "scaled" || target == "bent" || target == "second") kept.push_back(wire);
        }
        file["observation"]["edges"] = kept;
        return file;
    };
    Check(HashOf(alone(turnReads("v.1")), task) == HashOf(alone(withSelect), task), "\"v.1\" is a select of the second value");
    Check(HashOf(alone(turnReads("v.0")), task) != HashOf(alone(withSelect), task), "and not of the first");
    auto const reads = [&](char const* source, std::vector<std::string> const& words) {
        refuse([&](Json& f) { f["observation"]["groups"]["flight"]["fields"]["turn"] = source; }, words);
    };
    for (char const* source : {"v.2", "v.-1", "v.01", "v.", "v.x", "v.1.0", "v.99999999999999999999999"}) reads(source, {"fields.turn", "'v' gives 2 values", "numbered from 0"});
    reads("speed.1", {"fields.turn", "'speed' gives 1 value,"});
    reads("gone.0", {"fields.turn", "'gone'"});
    reads("", {"fields.turn", "reads nothing"});
    refuse([](Json& f) { f["observation"]["groups"]["more"] = {{"fields", {{"left", "bent"}}}}; }, {"compute.json", "groups.more", "already named 'left'"});
    CheckRefused([&] { (void)schema::ParseCompute(R"({"schema": "ppokit.compute/1", "schema": "ppokit.compute/1"})", "c", task); }, {"schema", "twice"}, "a key twice");

    // Sizes that would fill the memory, from a small file.
    refuse([](Json& f) {
        f["signals"]["signals"][1]["size"] = 4096;
        Json& nodes = f["observation"]["nodes"];
        Json& edges = f["observation"]["edges"];
        for (int k = 0; k < 40; ++k)
        {
            std::string const name = "wide" + std::to_string(k);
            nodes[name] = {{"type", "concat"}};
            for (int port = 1; port < 5; ++port) edges.push_back({k == 0 ? "v" : "wide" + std::to_string(k - 1), name + ".in" + std::to_string(port)});
        }
    }, {"more than 65536 values"});
    refuse([](Json& f) { for (int k = 0; k < 2000; ++k) f["observation"]["nodes"]["n" + std::to_string(k)] = {{"type", "sin"}}; }, {"observation.nodes", "at most"});
    refuse([](Json& f) {
        f["observation"]["nodes"]["c"] = {{"type", "concat"}};
        f["observation"]["edges"].push_back({"speed", "c.in1000000000"});
    }, {"edges[7]", "in1, in2"});

    // A library that changed.
    auto library = read.catalog;
    schema::RequireSignals(read, library, "game");
    library.signals[4].unit = "ft";
    schema::RequireSignals(read, library, "game");
    library.signals[0].unit = "kt";
    CheckRefused([&] { schema::RequireSignals(read, library, "game"); }, {"game", "unit", "'speed'"}, "a unit that changed");
    library = read.catalog;
    library.signals[1].size = 3;
    CheckRefused([&] { schema::RequireSignals(read, library, "game"); }, {"size", "'v'"}, "a size that changed");
    library.signals.erase(library.signals.begin() + 2);
    library.signals[1].size = 2;
    CheckRefused([&] { schema::RequireSignals(read, library, "game"); }, {"'ok'", "does not describe"}, "a signal that is gone");

    // Every group from the game: nothing is computed, nothing is hashed.
    schema::ComputeSchema const nothing = schema::ParseCompute(R"({"schema": "ppokit.compute/1", "signals": {"schema": "ppokit.signals/1", "signals": []},
        "observation": {"nodes": {}, "edges": [], "groups": {"flight": "native", "lidar": "native", "goal": "native"}}})", "compute.json", task);
    Check(!compute::ComputationHash(compute::Expand(nothing)), "no computation, no hash");
}

/** @brief Two scalar ports and a two-value decision. No file is opened by the schema reader. */
void TestPolicyContract()
{
    Json file = Json::parse(R"({"schema":"ppokit.compute/1",
        "signals":{"schema":"ppokit.signals/1","signals":[{"name":"x","kind":"number"},{"name":"y","kind":"number"}]},
        "observation":{"nodes":{"x":{"type":"input","from":"signal.x"},"y":{"type":"input","from":"signal.y"},
            "gate":{"type":"policy","model":"gate_v1","inputs":{"left":["distance"],"right":1},"outputs":["open","close"]}},
            "edges":[["x","gate.left"],["y","gate.right"]],"groups":{"controls":{"fields":{"answer":"gate.0"}}}}})");
    for (char const* name : {"policy.ppokit", "network.json", "task.json", "compute.json"})
        file["observation"]["nodes"]["gate"]["sha256"][name] = std::string(64, 'a');
    auto const draft = schema::ParsePolicy(file["observation"]["nodes"]["gate"].dump());
    Check(draft.every == 1 && draft.inputs.size() == 2 && draft.outputs.size() == 2, "policy ports before wiring");
    CheckRefused([] { (void)schema::ParsePolicy(R"({"type":"input"})"); }, {"type", "policy"}, "wrong draft type");
    std::uint64_t const original = HashOf(file, {});
    auto const changed = [&](auto edit) {
        Json copy = file;
        Json& drawing = copy["observation"];
        edit(drawing["nodes"]["gate"], drawing);
        return HashOf(copy, {});
    };
    Check(changed([](Json& node, Json&) { node["every"] = 1; node["model"] = "copy"; }) == original, "pins identify a policy");
    Check(changed([](Json& node, Json&) { node["every"] = 2; }) != original, "policy cadence counts");
    for (char const* name : {"policy.ppokit", "network.json", "task.json", "compute.json"})
        Check(changed([&](Json& node, Json&) { node["sha256"][name] = std::string(64, 'b'); }) != original,
            std::string("policy hash includes ") + name);
    Check(changed([](Json&, Json& d) { std::swap(d["edges"][0][0], d["edges"][1][0]); }) != original, "policy input order counts");
    Check(changed([](Json&, Json& d) { d["groups"]["controls"]["fields"]["answer"] = "gate.1"; }) != original,
        "the selected policy output counts");

    auto const refuse = [&](auto edit, char const* detail) {
        CheckRefused([&] { (void)changed(edit); }, {"observation.nodes.", detail}, detail);
    };
    for (char const* model : {"latest", "LaTeSt", "../other", "x\\y"})
        refuse([&](Json& node, Json&) { node["model"] = model; }, "gate.model");
    for (Json const& every : Json::array({0, -1, 1.5, 4294967296ULL}))
        refuse([&](Json& node, Json&) { node["every"] = every; }, "gate.every");
    refuse([](Json& node, Json&) { node["sha256"].erase("policy.ppokit"); }, "sha256.policy.ppokit");
    refuse([](Json& node, Json&) { node["sha256"]["task.json"] = std::string(64, 'z'); }, "sha256.task.json");
    refuse([](Json& node, Json&) { node["inputs"]["right"] = 2; }, "2 values are expected");
    refuse([](Json& node, Json& d) {
        Json const copy = node;
        d["nodes"]["via"] = {{"type", "abs"}};
        d["nodes"]["again"] = copy;
        d["nodes"]["again"]["inputs"] = {{"both", 2}};
        d["edges"].push_back({"gate", "via"});
        d["edges"].push_back({"via", "again"});
        d["groups"]["controls"]["fields"]["answer"] = "again.0";
    }, "cannot read another policy");
}

void TestNotFinite()
{
    schema::TaskSchema const task = schema::ParseTaskSchema(SmallTask, "task.json");
    compute::Runner runner(compute::Plan::Compile(compute::Expand(schema::ParseCompute(SmallCompute, "compute.json", task))));
    std::array<float, 2> out{5.F, 5.F};
    // speed, v[0], v[1], ok
    std::array<double, 4> state{270.0, 3.0, 4.0, 1.0};
    runner.Run(state.data(), out.data());
    Check(out[0] == 0.F && out[1] == 54.F, "a state in the middle");
    state = {270.0, 0.0, 0.0, 0.0};
    runner.Run(state.data(), out.data());
    Check(out[1] == 0.F, "a division by zero that is not chosen does no harm");
    state[3] = 1.0;
    out = {5.F, 5.F};
    CheckRefused([&] { runner.Run(state.data(), out.data()); }, {"'flight.turn'", "block 'part' (divide)", "inf", "'speed' = 270", "'v[0]' = 0"}, "a division by zero");
    Check(out[0] == 5.F && out[1] == 5.F, "a refused state writes nothing");
    state = {std::numeric_limits<double>::quiet_NaN(), 3.0, 4.0, 0.0};
    CheckRefused([&] { runner.Run(state.data(), out.data()); }, {"'flight.speed'", "signal 'speed' is nan", "block 'speed'"}, "a signal that is NaN");
    state = {1e300, 1.0, 0.0, 1.0};
    CheckRefused([&] { runner.Run(state.data(), out.data()); }, {"'flight.turn'", "block 'chosen'", "largest float"}, "a value beyond float");
    state = {270.0, 3.0, 4.0, 1.0};
    runner.Run(state.data(), out.data());
    Check(out[1] == 54.F, "the next state is computed as if nothing had happened");
}

/** @brief A game that writes no observation: the whole of it is computed, under the names compute.json gives. */
void TestNothingWritten()
{
    Json game = Json::parse(SmallTask);
    game["observation"] = Json::object();
    Json file = Json::parse(SmallCompute);
    file["observation"]["groups"] = Json::parse(R"({"flight": {"fields": {"speed": "bent", "turn": "chosen"}}})");
    std::filesystem::path const root = std::filesystem::temp_directory_path() / "ppokit_compute_nothing_written";
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);
    auto const write = [&root](char const* name, Json const& value) { std::ofstream(root / name) << value.dump(); };
    write("task.json", game);
    write("compute.json", file);
    write("project.json", Json{{"compute", "compute.json"}});
    schema::TaskSchema const native = schema::LoadTaskSchema(root / "task.json");
    Check(native.observation.size == 0 && native.observation.groups.empty(), "the game writes nothing");
    schema::TaskSchema const task = compute::LoadEffectiveTask(root);
    Check(task.observation.size == 2 && task.observation.groups.size() == 1 && task.observation.groups[0].name == "flight",
        "the agent sees what is computed");
    file["observation"]["groups"]["flight"]["replaces"] = true;
    write("compute.json", file);
    CheckRefused([&] { (void)compute::LoadEffectiveTask(root); }, {"flight"}, "nothing to replace");
    write("project.json", Json::object());
    CheckRefused([&] { (void)compute::LoadEffectiveTask(root); }, {"observation", "at least one group", "compute"}, "nobody makes the observation");
    std::filesystem::remove_all(root);
}

/** @brief What a computation of "speed" and "turn" never played over these states of "speed" and "v". */
std::vector<std::string> UnseenOver(char const* nodes, char const* edges, std::vector<std::vector<double>> const& states)
{
    Json file = Json::parse(SmallCompute);
    Json& zone = file["observation"];
    zone["nodes"] = Json::parse(nodes);
    zone["edges"] = Json::parse(edges);
    zone["groups"]["flight"]["fields"] = Json{{"speed", "out"}, {"turn", "speed"}};
    compute::ProjectTask task;
    task.native = task.effective = schema::ParseTaskSchema(SmallTask, "task.json");
    task.compute = schema::ParseCompute(file.dump(), "compute.json", task.native);
    compute::InputComparison comparison(task);
    compute::Runner runner(compute::Plan::Compile(compute::Expand(*task.compute)));
    for (std::vector<double> const& state : states)
    {
        std::vector<float> computed(2);
        runner.Run(state.data(), computed.data());
        comparison.Add(state.data(), computed.data(), computed, runner);
    }
    return comparison.Unseen();
}

/** @brief A transfer keeps a model only when each way through the computation was compared with the game. */
void TestSidesPlayed()
{
    auto const says = [](std::vector<std::string> const& unseen, std::vector<std::string> const& expected, std::string const& what) {
        std::string lines;
        for (std::string const& line : unseen) lines += "\n  " + line;
        Check(unseen == expected, what + ":" + lines);
    };
    using States = std::vector<std::vector<double>>;
    // One comparison leads two choices, the second inside the first and under another condition.
    char const* const nested = R"({"speed": {"type": "input", "from": "signal.speed"}, "v": {"type": "input", "from": "signal.v"},
        "x": {"type": "select", "indices": [0]}, "fast": {"type": "greater", "b": 5}, "near": {"type": "less", "b": 1},
        "inner": {"type": "if", "then": 2, "else": 3}, "alone": {"type": "if", "then": 0, "else": 1}, "outer": {"type": "if"}, "out": {"type": "add"}})";
    char const* const wires = R"([["v", "x"], ["speed", "fast.a"], ["x", "near.a"], ["fast", "inner.condition"], ["fast", "alone.condition"],
        ["near", "outer.condition"], ["inner", "outer.then"], ["speed", "outer.else"], ["outer", "out.a"], ["alone", "out.b"]])";
    says(UnseenOver(nested, wires, States{{9, 0, 0}, {9, 2, 0}, {1, 2, 0}}), {"flight.speed: 'inner' never missed its condition"},
        "a choice inside another is followed on its own");
    says(UnseenOver(nested, wires, States{{9, 2, 0}, {1, 2, 0}}),
        {"flight.speed: 'inner' never met its condition", "flight.speed: 'inner' never missed its condition",
            "flight.speed: 'near' never met its condition"},
        "a choice never reached");
    says(UnseenOver(nested, wires, States{{9, 0, 0}, {1, 0, 0}, {9, 2, 0}}), {}, "both ways of both choices");
    says(UnseenOver(nested, wires, States{{9, 0, 0}, {9, 2, 0}}), {"flight.speed: 'fast' never missed its condition"},
        "what the comparison never did is said once");

    for (char const* type : {"min", "max"})
    {
        std::string const nodes = std::string(R"({"speed": {"type": "input", "from": "signal.speed"}, "out": {"type": ")") + type + R"(", "b": 4}})";
        char const* const edge = R"([["speed", "out.a"]])";
        bool const smaller = std::string(type) == "min";
        std::string const first = "flight.speed: 'out' never took its first value";
        std::string const second = "flight.speed: 'out' never took its second value";
        says(UnseenOver(nodes.c_str(), edge, States{{3}, {2}}), {smaller ? second : first}, std::string(type) + " under its bound");
        says(UnseenOver(nodes.c_str(), edge, States{{5}, {6}}), {smaller ? first : second}, std::string(type) + " over its bound");
        says(UnseenOver(nodes.c_str(), edge, States{{4}}), {first, second}, std::string(type) + " of two equal values shows neither");
        says(UnseenOver(nodes.c_str(), edge, States{{3}, {5}}), {}, std::string(type) + " on both sides");
    }
}

std::string const FleetTask = R"({"schema": "ppokit.task/1", "name": "fleet",
    "observation": {"own": {"fields": ["x"]}, "near": {"set": {"capacity": 3, "fields": ["seen", "dx"], "mask": "seen"}}},
    "actions": {"move": {"head": "gaussian", "names": ["x"], "bounds": [-1, 1]}}, "rewards": {"Goal": {"weight": 1.0}}})";

/** @brief Three entities of x and y, and the x of the agent; the group "own" reads the block "out". */
Json Fleet()
{
    return Json::parse(R"({"schema": "ppokit.compute/1",
        "signals": {"schema": "ppokit.signals/1", "signals": [{"name": "x", "kind": "number"}, {"name": "v", "kind": "vector", "size": 2},
            {"name": "boats", "kind": "set", "max": 3, "names": ["x", "y"]}, {"name": "birds", "kind": "set", "max": 3, "names": ["x", "z"]}]},
        "observation": {
            "nodes": {"x": {"type": "input", "from": "signal.x"}, "boats": {"type": "input", "from": "signal.boats"},
                "east": {"type": "select", "names": ["x"]}, "gap": {"type": "subtract"}, "out": {"type": "set_min"}},
            "edges": [["boats", "east"], ["east", "gap.a"], ["x", "gap.b"], ["gap", "out"]],
            "groups": {"own": {"replaces": true, "fields": {"x": "out"}},
                "near": {"replaces": true, "fields": {"seen": "boats.present", "dx": "gap"}}}}})");
}

/** @brief What `out`, of this type, gives for these boats, of an x and a y; the agent is at x = 0. */
std::vector<float> Gathered(Json const& out, std::vector<std::array<double, 2>> const& boats, std::array<double, 3> const& present)
{
    static schema::TaskSchema const task = schema::ParseTaskSchema(FleetTask, "task.json");
    Json file = Fleet();
    file["observation"]["nodes"]["out"] = out;
    Json& edges = file["observation"]["edges"];
    edges.erase(3);
    if (out["type"] == "set_nearest")
    {
        file["observation"]["nodes"]["north"] = {{"type", "select"}, {"names", {"y"}}};
        edges.push_back({"boats", "north"});
        edges.push_back({"north", "out.value"});
        edges.push_back({"gap", "out.distance"});
    }
    else edges.push_back({"gap", "out"});
    compute::Runner runner(compute::Plan::Compile(compute::Expand(schema::ParseCompute(file.dump(), "compute.json", task))));
    std::vector<double> row{0.0};
    for (std::array<double, 2> const& boat : boats) row.insert(row.end(), boat.begin(), boat.end());
    row.insert(row.end(), present.begin(), present.end());
    std::vector<float> values(7);
    runner.Run(row.data(), values.data());
    return values;
}

void TestSets()
{
    schema::TaskSchema const task = schema::ParseTaskSchema(FleetTask, "task.json");
    double const nan = std::numeric_limits<double>::quiet_NaN();
    double const infinity = std::numeric_limits<double>::infinity();
    struct Case final
    {
        char const* type;
        float all;   ///< Boats at x = 3, -1 and 0.1.
        float first; ///< The first and the last alone.
        float none;
    };
    for (Case const& one : {Case{"set_count", 3.F, 2.F, 0.F}, Case{"set_sum", static_cast<float>(3.0 - 1.0 + 0.1), static_cast<float>(3.0 + 0.1), 0.F},
             Case{"set_mean", static_cast<float>((3.0 - 1.0 + 0.1) / 3.0), static_cast<float>((3.0 + 0.1) / 2.0), 7.F},
             Case{"set_min", -1.F, 0.1F, 7.F}, Case{"set_max", 3.F, 3.F, 7.F}, Case{"set_nearest", 20.F, 30.F, 7.F}})
    {
        Json out{{"type", one.type}};
        if (one.none == 7.F) out["otherwise"] = 7;
        std::vector<std::array<double, 2>> const boats{{3, 10}, {-1, 20}, {0.1, 30}};
        std::vector<float> const all = Gathered(out, boats, {1, 1, 1});
        Check(all == std::vector<float>{one.all, 1.F, 3.F, 1.F, -1.F, 1.F, 0.1F}, std::string(one.type) + " of three entities");
        std::vector<float> const two = Gathered(out, boats, {1, 0, 1});
        Check(two == std::vector<float>{one.first, 1.F, 3.F, 0.F, 0.F, 1.F, 0.1F}, std::string(one.type) + " leaves an empty place out");
        Check(Gathered(out, boats, {0, 0, 0}) == std::vector<float>{one.none, 0.F, 0.F, 0.F, 0.F, 0.F, 0.F}, std::string(one.type) + " of nobody");
        out.erase("otherwise");
        Check(Gathered(out, boats, {0, 0, 0})[0] == 0.F, std::string(one.type) + " of nobody is 0 unless said otherwise");
        // What stands in an empty place is never computed.
        Check(Gathered(out, {{3, 10}, {nan, nan}, {0.1, 30}}, {1, 0, 1})[0] == one.first, std::string(one.type) + " never reads an empty place");
    }
    Check(Gathered({{"type", "set_nearest"}}, {{2, 10}, {1, 20}, {1, 30}}, {1, 1, 1})[0] == 20.F, "the first of two as near");
    float const third = static_cast<float>(1.0 / 3.0);
    Check(Gathered({{"type", "set_sum"}, {"precision", "float"}}, {{0.1, 0}, {0.2, 0}, {third, 0}}, {1, 1, 1})[0] == 0.F + 0.1F + 0.2F + third,
        "a sum in single precision");
    CheckRefused([&] { (void)Gathered({{"type", "set_count"}}, {{1, 0}, {infinity, 0}, {1, 0}}, {1, 1, 1}); },
        {"'near.dx' of entity 1", "signal 'boats[1].x' is inf"}, "the entity of a value that is not finite");

    // What is refused.
    auto const refuse = [&](std::function<void(Json&)> const& change, std::vector<std::string> const& words) {
        Json file = Fleet();
        change(file);
        CheckRefused([&] { (void)schema::ParseCompute(file.dump(), "compute.json", task); }, words, words.front());
    };
    auto const node = [&](char const* name, Json const& value, std::vector<std::string> const& words) {
        refuse([&](Json& f) { f["observation"]["nodes"][name] = value; }, words);
    };
    auto const near = [&](Json const& fields, std::vector<std::string> const& words) {
        refuse([&](Json& f) { f["observation"]["groups"]["near"]["fields"] = fields; }, words);
    };
    node("east", {{"type", "select"}, {"names", {"z"}}}, {"nodes.east.names[0]", "no value 'z'"});
    node("east", {{"type", "select"}, {"names", Json::array()}}, {"nodes.east.names"});
    node("east", {{"type", "select"}, {"names", {"x"}}, {"indices", {0}}}, {"nodes.east.indices", "unknown key"});
    node("out", {{"type", "set_sum"}, {"otherwise", 1}}, {"nodes.out.otherwise", "unknown key"});
    node("out", {{"type", "set_min"}, {"otherwise", "x"}}, {"nodes.out.otherwise"});
    node("out", {{"type", "set_min"}, {"otherwise", 1e39}, {"precision", "float"}}, {"nodes.out.otherwise", "too large"});
    refuse([](Json& f) { f["observation"]["edges"][3][0] = "x"; }, {"nodes.out.value", "expected a set"});
    refuse([](Json& f) {
        f["observation"]["nodes"]["x"]["from"] = "signal.birds";
        f["observation"]["edges"][2] = {"x", "gap.b"};
    }, {"nodes.gap.b", "'x' are not those of 'boats'", "one set"});
    refuse([](Json& f) {
        f["observation"]["nodes"]["x"]["from"] = "signal.v";
        f["observation"]["edges"][0][0] = "x";
        f["observation"]["edges"].erase(2);
        f["observation"]["nodes"]["gap"]["b"] = 1;
    }, {"nodes.east.names", "\"indices\""});
    refuse([](Json& f) { f["observation"]["groups"]["own"]["fields"]["x"] = "gap"; }, {"groups.own", "not a set"});
    near({{"seen", "out"}, {"dx", "x"}}, {"groups.near", "from a set"});
    near({{"seen", "gap"}, {"dx", "gap"}}, {"groups.near.fields", "\"boats.present\""});
    near({{"seen", "gap"}, {"dx", "boats.present"}}, {"fields.dx", "presence"});
    near({{"seen", "boats.present"}, {"dx", "boats.z"}}, {"fields.dx", "boats"});
    near({{"seen", "boats.present"}, {"dx", "boats"}}, {"fields.dx", "2 values"});
    refuse([](Json& f) { f["signals"]["signals"][2]["max"] = 4; }, {"groups.near", "3 entities", "has 4"});
    refuse([](Json& f) {
        f["observation"]["nodes"]["birds"] = {{"type", "input"}, {"from", "signal.birds"}};
        f["observation"]["groups"]["near"]["fields"]["dx"] = "birds.x";
    }, {"fields.dx", "'birds' are not those of 'boats'", "one set"});
    refuse([](Json& f) {
        f["rewards"] = {{"nodes", {{"boats", {{"type", "input"}, {"from", "after.boats"}}}}}, {"edges", Json::array()},
            {"channels", {{"Goal", {{"from", "boats.x"}, {"replaces", true}}}}}};
    }, {"Goal.from", "for each entity", "set_sum"});

    // The hash: written down once, like the one of the crane.
    std::uint64_t const fleet = HashOf(Fleet(), task);
    Check(fleet == PinnedFleetHash, "the hash of the fleet is pinned, not " + std::to_string(fleet));
    std::vector<std::uint64_t> hashes{fleet};
    auto const differs = [&](std::function<void(Json&)> const& change, char const* what) {
        Json file = Fleet();
        change(file);
        std::uint64_t const hash = HashOf(file, task);
        Check(std::find(hashes.begin(), hashes.end(), hash) == hashes.end(), what);
        hashes.push_back(hash);
    };
    differs([](Json& f) { f["signals"]["signals"][2]["names"][1] = "w"; }, "the values of an entity count");
    differs([](Json& f) { f["signals"]["signals"][2]["team"] = true; }, "whose set it is counts");
    differs([](Json& f) { f["observation"]["nodes"]["out"]["otherwise"] = 1; }, "what nobody gives counts");
    differs([](Json& f) { f["observation"]["nodes"]["out"]["type"] = "set_max"; }, "the way to gather counts");
    Json indices = Fleet();
    indices["observation"]["nodes"]["east"] = {{"type", "select"}, {"indices", {0}}};
    indices["observation"]["groups"]["near"]["fields"]["dx"] = "gap.0";
    Check(HashOf(indices, task) == fleet, "a value by its name or by its number");

    // A library that changed.
    auto library = schema::ParseCompute(Fleet().dump(), "compute.json", task);
    schema::SignalCatalog wider = library.catalog;
    wider.signals[2].capacity = 4;
    CheckRefused([&] { schema::RequireSignals(library, wider, "game"); }, {"\"max\"", "'boats'"}, "a set that changed");
}

/** @brief A side that one entity went through was compared: the others go through the same operations. */
void TestSetsPlayed()
{
    schema::TaskSchema const native = schema::ParseTaskSchema(FleetTask, "task.json");
    compute::ProjectTask task;
    task.native = task.effective = native;
    Json file = Fleet();
    file["observation"]["nodes"]["near"] = {{"type", "less"}, {"b", 1}};
    file["observation"]["edges"].push_back({"gap", "near.a"});
    file["observation"]["groups"]["near"]["fields"]["dx"] = "near";
    task.compute = schema::ParseCompute(file.dump(), "compute.json", native);
    auto const unseen = [&](std::vector<std::vector<double>> const& states) {
        compute::InputComparison comparison(task);
        compute::Runner runner(compute::Plan::Compile(compute::Expand(*task.compute)));
        for (std::vector<double> const& state : states)
        {
            std::vector<float> computed(7);
            runner.Run(state.data(), computed.data());
            comparison.Add(state.data(), computed.data(), computed, runner);
        }
        return comparison.Unseen();
    };
    auto const is = [](std::vector<std::string> const& lines, std::vector<std::string> const& expected, std::string const& what) {
        std::string all;
        for (std::string const& line : lines) all += "\n  " + line;
        Check(lines == expected, what + ":" + all);
    };
    // x of the agent, three places of x and y, who is there
    std::vector<double> const falls{0, 5, 0, 0.5, 0, 9, 0, 1, 1, 0};
    std::vector<double> const rises{0, 0.5, 0, 5, 0, 9, 0, 1, 1, 0};
    std::vector<double> const nobody{0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    std::vector<double> const alone{0, 5, 0, 0, 0, 0, 0, 1, 0, 0};
    is(unseen({falls, rises, nobody}), {}, "every way was played");
    is(unseen({falls, rises}), {"own.x: 'out' never had an empty set"}, "an empty set");
    is(unseen({nobody}), {"own.x: 'out' never had an entity", "own.x: 'out' never had to choose between two entities, each way",
        "near.dx: 'near' never had an entity", "near.dx: 'near' never met its condition", "near.dx: 'near' never missed its condition"}, "nobody at all");
    is(unseen({alone, nobody}), {"own.x: 'out' never had to choose between two entities, each way", "near.dx: 'near' never met its condition"},
        "one entity is chosen from nothing");
}

void TestAllocations()
{
    compute::Runner runner(compute::Plan::Compile(compute::Expand(schema::ParseCompute(Crane().dump(), "compute.json", CraneTask()))));
    std::vector<double> signals(23, 1.0);
    for (std::size_t k = 15; k < 19; ++k) signals[k] = -1.0;
    for (std::size_t k = 19; k < 23; ++k) signals[k] = 2.0;
    std::vector<float> out(17);
    long const before = allocations.load();
    for (int run = 0; run < 10000; ++run)
    {
        signals[0] = 0.001 * run;
        runner.Run(signals.data(), out.data());
    }
    long const added = allocations.load() - before;
    Check(added == 0, "a run allocates nothing");
}

} // namespace

void* operator new(std::size_t size)
{
    ++allocations;
    if (void* const memory = std::malloc(size == 0 ? 1 : size)) return memory;
    throw std::bad_alloc();
}
void operator delete(void* memory) noexcept { std::free(memory); }
void operator delete(void* memory, std::size_t) noexcept { std::free(memory); }

int main()
{
    TestOperations();
    TestPlansAgainstRecipes();
    TestReader();
    TestNotFinite();
    TestHash();
    TestPolicyContract();
    TestNothingWritten();
    TestSidesPlayed();
    TestSets();
    TestSetsPlayed();
    TestAllocations();
    std::cout << checks << " checks, " << failures << " failures\n";
    return failures == 0 ? 0 : 1;
}
