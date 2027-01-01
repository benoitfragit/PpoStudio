// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/** @brief External, metadata-free dense models. The fixture is independent of the Studio ONNX writer. */
#include "onnx_codec.hpp"
#include "onnx_exchange.hpp"

#include "ppokit/graph/graph_learner.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ppokit;
namespace fs = std::filesystem;
namespace onnx = tools::onnx;

void Check(bool valid, std::string const& description)
{
    if (!valid) throw std::runtime_error(description);
}

// ONNX 1.24.0, checker.check_model(..., full_check=True). Reproduce with onnx.helper,
// ir_version=8, opset 17, graph name 'mlp', float32 x[1,3] -> y[1,1].
// z=MatMul(x,W), t=Tanh(z), y=Gemm(t,V,transB=1) with no biases.
// W=make_tensor('W',1,[3,2],[0.25,1.25,2.25,-0.5,-1,-1.5]) (packed float_data).
// V=numpy_helper.from_array(np.array([[0.5,-1]],dtype=np.float32),'V') (raw_data).
constexpr char ExternalModel[] =
    "\x08\x08\x3a\xaa\x01\x0a\x11\x0a\x01\x78\x0a\x01\x57\x12\x01\x7a\x22\x06\x4d\x61\x74\x4d"
    "\x75\x6c\x0a\x0c\x0a\x01\x7a\x12\x01\x74\x22\x04\x54\x61\x6e\x68\x0a\x1e\x0a\x01\x74\x0a"
    "\x01\x56\x12\x01\x79\x22\x04\x47\x65\x6d\x6d\x2a\x0d\x0a\x06\x74\x72\x61\x6e\x73\x42\x18"
    "\x01\xa0\x01\x02\x12\x03\x6d\x6c\x70\x2a\x23\x08\x03\x08\x02\x10\x01\x22\x18\x00\x00\x80"
    "\x3e\x00\x00\xa0\x3f\x00\x00\x10\x40\x00\x00\x00\xbf\x00\x00\x80\xbf\x00\x00\xc0\xbf\x42"
    "\x01\x57\x2a\x13\x08\x01\x08\x02\x10\x01\x42\x01\x56\x4a\x08\x00\x00\x00\x3f\x00\x00\x80"
    "\xbf\x5a\x13\x0a\x01\x78\x12\x0e\x0a\x0c\x08\x01\x12\x08\x0a\x02\x08\x01\x0a\x02\x08\x03"
    "\x62\x13\x0a\x01\x79\x12\x0e\x0a\x0c\x08\x01\x12\x08\x0a\x02\x08\x01\x0a\x02\x08\x01\x42"
    "\x04\x0a\x00\x10\x11";

void ExternalFile(fs::path const& path)
{
    auto const fixture = path.parent_path() / "external.onnx";
    std::ofstream file(fixture, std::ios::binary);
    file.write(ExternalModel, sizeof(ExternalModel) - 1);
    file.close();
    Check(file.good(), "write ONNX fixture");
    auto const task = schema::ParseTaskSchema(R"({
        "schema":"ppokit.task/1","name":"plane","namespace":"plane","observation":{"pos":{"size":3}},
        "actions":{"controls":{"head":"gaussian","size":1,"map":"none"}},"rewards":{"Goal":{}}
    })", "task.json");
    auto const graphs = schema::ParseBlockGraph(R"({
        "schema":"ppokit.graph/2",
        "actor":{"nodes":{"pos":{"type":"input","from":"observation.pos"},
            "h":{"type":"dense","width":2,"activation":"tanh"},"mean":{"type":"gaussian_head"}},
            "edges":[["pos","h"],["h","mean"]]},
        "critic":{"nodes":{"pos":{"type":"input","from":"observation.pos"},"value":{"type":"value"}},
            "edges":[["pos","value"]]}
    })", "network.json", task);
    tools::PolicyExportSetup setup;
    setup.task = &task;
    setup.graphs = &graphs;
    onnx::Import(setup, fixture, path);
    graph::GraphLearnerCore learner(schema::BuildGraph(graphs.actor), schema::BuildGraph(graphs.critic),
        schema::MakePolicyLayout(graphs, task), setup.settings, task.observation.size, task.actionSize);
    learner.LoadPolicy(path, schema::ArtifactIdentityOf(task, graphs));
    // ONNX Runtime 1.32.0 CPUExecutionProvider. Allow for tanh differences across math libraries.
    auto const compare = [&](std::array<float, 3> input, float expected) {
        float result = 0.F;
        learner.Mean(input.data(), &result);
        Check(std::abs(result - expected) <= 1.e-6F, "ONNX Runtime agreement on a bias-free actor");
    };
    compare({-0.5F, 0.5F, 0.25F}, 1.1658581F);
    compare({0, 0, 0}, 0.F);
    compare({1, 1, 1}, 1.0877231F);
    fs::remove(path);
    auto const withOpset = [&](char version) {
        std::string model(ExternalModel, sizeof(ExternalModel) - 1);
        model.back() = version;
        std::ofstream(fixture, std::ios::binary) << model;
    };
    withOpset(10); // Gemm-9 still requires a bias.
    bool refused = false;
    try { onnx::Import(setup, fixture, path); }
    catch (std::exception const&) { refused = true; }
    Check(refused && !fs::exists(path), "reject an opset with different Gemm semantics");
    withOpset(29);
    onnx::Import(setup, fixture, path);
    learner.LoadPolicy(path, schema::ArtifactIdentityOf(task, graphs));
    compare({1, 1, 1}, 1.0877231F);
    fs::remove(path);
    fs::remove(fixture);
}

struct Project final
{
    explicit Project(std::string const& head = "gaussian")
    {
        std::string const action = head == "categorical"
            ? R"({"head":"categorical","names":["move"],"categories":2})"
            : R"({"head":")" + head + R"(","names":["pitch","roll"]})";
        task = schema::ParseTaskSchema(R"({
            "schema":"ppokit.task/1","name":"plane","namespace":"plane",
            "observation":{"pos":{"size":2},"speed":{"size":1}},
            "actions":{"controls":)" + action + R"(},"rewards":{"Goal":{}}
        })", "task.json");
        graphs = schema::ParseBlockGraph(R"({
            "schema":"ppokit.graph/2",
            "actor":{
                "nodes":{
                    "a":{"type":"input","from":"observation.pos"},
                    "b":{"type":"input","from":"observation.speed"},
                    "both":{"type":"concat"},
                    "trunk":{"type":"mlp","layers":2,"width":2,"activation":"relu"},
                    "out":{"type":")" + head + R"(_head"}
                },
                "edges":[["a","both.in1"],["b","both.in2"],["both","trunk"],["trunk","out"]]
            },
            "critic":{
                "nodes":{"pos":{"type":"input","from":"observation.pos"},"value":{"type":"value"}},
                "edges":[["pos","value"]]
            }
        })", "network.json", task);
    }

    tools::PolicyExportSetup Setup() const
    {
        tools::PolicyExportSetup setup;
        setup.graphs = &graphs;
        setup.task = &task;
        setup.settings.initialLogStd = -0.75;
        return setup;
    }

    schema::TaskSchema task;
    schema::BlockGraphSchema graphs;
};

onnx::Graph Example()
{
    onnx::Graph model;
    model.inputs = {{"observation", {-1, 3}}};
    model.outputs = {{"scores", {-1, 2}}};
    model.initializers = {
        {"W1", {2, 3}, std::vector<float>{1, 0.25F, -2, -1, 0.5F, 2}},
        {"b1", {2}, std::vector<float>{0.75F, 0.125F}},
        {"W2", {2, 2}, std::vector<float>{0.25F, 1, -1, 0.5F}},
        {"b2", {1, 2}, std::vector<float>{-0.125F, 0.25F}},
        {"W3", {2, 2}, std::vector<float>{2, 1, -2, 2}},
        {"b3", {2}, std::vector<float>{2, -2}}};
    model.nodes = {
        {"Gemm", {"observation", "W1", "b1"}, {"x"}, {{"transB", std::int64_t{1}}}},
        {"Relu", {"x"}, {"z"}, {}},
        {"MatMul", {"z", "W2"}, {"product"}, {}},
        {"Add", {"b2", "product"}, {"y"}, {}},
        {"Relu", {"y"}, {"t"}, {}},
        {"Gemm", {"t", "W3", "b3"}, {"scores"}, {{"alpha", 1.F}, {"beta", 1.F}}}};
    return model;
}

void RoundTrip(fs::path const& path, std::string const& head)
{
    Project const project(head);
    auto const setup = project.Setup();
    auto const& task = project.task;
    auto const& graphs = project.graphs;
    std::string const report = onnx::ImportExternal(Example(), setup, path);
    Check(report.find(head) != std::string::npos, "import report names the head");
    graph::GraphLearnerCore learner(schema::BuildGraph(graphs.actor), schema::BuildGraph(graphs.critic),
        schema::MakePolicyLayout(graphs, task), setup.settings, task.observation.size, task.actionSize);
    auto const header = learner.LoadPolicy(path, schema::ArtifactIdentityOf(task, graphs));
    Check(header.kind == artifacts::ArtifactKind::Policy && header.updates == 0, "fresh inference policy");
    if (head == "gaussian")
    {
        Check(learner.GaussianHead()->LogStd().value == std::vector<float>(2, -0.75F), "initial_log_std from project");
    }
    // Binary fractions keep these small reference calculations exact, including the bias addition.
    for (auto const& input : std::vector<std::array<float, 3>>{
             {0.5F, -1, 0.25F}, {1, 2, -1}, {-1, 2, 3}, {0, 0, 0}, {-3.375F, -4, 0}})
    {
        float const a = std::max(0.F, input[0] + input[1] / 4 - 2 * input[2] + 0.75F);
        float const b = std::max(0.F, -input[0] + input[1] / 2 + 2 * input[2] + 0.125F);
        float const c = std::max(0.F, a / 4 - b - 0.125F);
        float const d = std::max(0.F, a + b / 2 + 0.25F);
        float const first = 2 * c - 2 * d + 2;
        float const second = c + 2 * d - 2;
        float action[2]{};
        learner.Mean(input.data(), action);
        auto const* logits = learner.Actor().Output(0).values;
        Check(logits[0] == first && logits[1] == second, "both affine layouts, bias and activations");
        if (head == "gaussian")
            Check(action[0] == first && action[1] == second, "raw means before clipping");
        else if (head == "categorical")
            Check(action[0] == (second > first ? 1.F : 0.F), "categorical logit ordering");
        else
            Check(action[0] == (first > 0 ? 1.F : 0.F) && action[1] == (second > 0 ? 1.F : 0.F), "binary logits");
    }
    fs::remove(path);
}

void ReaderRefusals()
{
    auto const refuse = [](std::string const& graph, std::string const& reason) {
        try { (void)onnx::ReadExternalGraph(graph); }
        catch (std::runtime_error const& error)
        {
            Check(std::string(error.what()).find(reason) != std::string::npos, error.what());
            return;
        }
        throw std::runtime_error("expected refusal for " + reason);
    };
    auto model = Example();
    model.inputs.front().shape[0] = model.outputs.front().shape[0] = 1;
    auto external = model;
    external.initializers.erase(external.initializers.begin());
    // GraphProto.initializer W1[2,3], FLOAT, two external_data entries and data_location EXTERNAL.
    refuse(onnx::EncodeGraph(external) +
        "\x2a\x33\x08\x02\x08\x03\x10\x01\x42\x02W1\x6a\x16\x0a\x08location\x12\x0amodel.data"
        "\x6a\x0d\x0a\x06offset\x12\x03" "128\x70\x01", "external_data=False");

    model.nodes.push_back({"Softmax", {"scores"}, {"probs"}, {{"axis", std::int64_t{-1}}}});
    model.outputs.front().name = "probs";
    refuse(onnx::EncodeGraph(model), "Softmax. Export raw logits");
    model.nodes.back().op = "LogSoftmax";
    refuse(onnx::EncodeGraph(model), "LogSoftmax");
    // A full policy has several outputs. Diagnose that before any node or attribute.
    model.outputs.push_back({"scores", {1, 2}});
    refuse(onnx::EncodeGraph(model), "one output tensor. Export only the actor");
}

/** @brief A plain dense model says nothing of a dynamic range: it is refused, never imported as if the block were absent. */
void DynamicRangeIsRefused(fs::path const& path)
{
    auto const task = schema::ParseTaskSchema(R"({
        "schema":"ppokit.task/1","name":"plane","namespace":"plane",
        "observation":{"speed":{"size":1},"low":{"size":1},"high":{"size":1}},
        "actions":{"controls":{"head":"gaussian","names":["pitch","roll"]}},"rewards":{"Goal":{}}
    })", "task.json");
    auto const graphs = schema::ParseBlockGraph(R"({
        "schema":"ppokit.graph/2",
        "actor":{
            "nodes":{
                "speed":{"type":"input","from":"observation.speed"},"low":{"type":"input","from":"observation.low"},
                "high":{"type":"input","from":"observation.high"},
                "range":{"type":"dynamic_range","mode":"margins","scale":100},"out":{"type":"gaussian_head"}
            },
            "edges":[["speed","range.value"],["low","range.minimum"],["high","range.maximum"],["range","out"]]
        },
        "critic":{
            "nodes":{"speed":{"type":"input","from":"observation.speed"},"value":{"type":"value"}},
            "edges":[["speed","value"]]
        }
    })", "network.json", task);
    tools::PolicyExportSetup setup;
    setup.task = &task;
    setup.graphs = &graphs;
    std::string reason;
    try { onnx::ImportExternal(Example(), setup, path); }
    catch (tools::PolicyExportError const& error) { reason = error.what(); }
    Check(reason.find("unsupported actor block 'range' (dynamic_range)") != std::string::npos && !fs::exists(path),
        "a dynamic range is refused by name on an external import: " + reason);
}

void Refusals(fs::path const& path)
{
    auto const refuse = [&](std::string const& reason, auto change) {
        Project project;
        onnx::Graph model = Example();
        change(model, project);
        try
        {
            onnx::ImportExternal(model, project.Setup(), path);
        }
        catch (tools::PolicyExportError const& error)
        {
            Check(!fs::exists(path), "refusal wrote an artifact");
            Check(std::string(error.what()).find(reason) != std::string::npos, error.what());
            return;
        }
        throw std::runtime_error("expected refusal for " + reason);
    };
    refuse("transA", [](auto& m, auto&) { m.nodes[0].attributes.push_back({"transA", std::int64_t{1}}); });
    refuse("transB", [](auto& m, auto&) { m.nodes[0].attributes[0].value = std::int64_t{2}; });
    refuse("alpha", [](auto& m, auto&) { m.nodes.back().attributes[0].value = 2.F; });
    refuse("attributes", [](auto& m, auto&) { m.nodes[2].attributes.push_back({"alpha", 1.F}); });
    refuse("shape [3, 2]. The project expects [2, 3]", [](auto& m, auto&) { m.initializers[0].shape = {3, 2}; });
    refuse("shape [2, 1]. The project expects [2] or [1, 2]", [](auto& m, auto&) { m.initializers[3].shape = {2, 1}; });
    refuse("[batch, 3] and [batch, 3]. The project expects [batch, 3] and [batch, 2]",
        [](auto& m, auto&) { m.outputs[0].shape = {-1, 3}; });
    refuse("shape", [](auto& m, auto&) { m.inputs[0].shape = {1, 3}; });
    refuse("shape", [](auto& m, auto&) { m.initializers[0].data = std::vector<float>{1}; });
    refuse("float32", [](auto& m, auto&) { m.initializers[1].data = std::vector<double>{0, 0}; });
    refuse("finite", [](auto& m, auto&) {
        m.initializers[1].data = std::vector<float>{0, std::numeric_limits<float>::infinity()};
    });
    refuse("Relu", [](auto& m, auto&) { m.nodes[1].op = "Tanh"; });
    refuse("connection", [](auto& m, auto&) { m.nodes[2].inputs[0] = "x"; });
    refuse("connection", [](auto& m, auto&) { m.nodes[3].inputs.clear(); });
    refuse("constant", [](auto& m, auto&) { m.nodes[3].inputs[0] = "z"; });
    refuse("duplicate", [](auto& m, auto&) { m.nodes[4].outputs[0] = "x"; });
    refuse("unused", [](auto& m, auto&) { m.nodes.back().inputs.pop_back(); });
    refuse("output", [](auto& m, auto&) { m.outputs[0].name = "x"; });
    refuse("Softmax", [](auto& m, auto&) { m.nodes.push_back({"Softmax", {"scores"}, {"probs"}, {}}); });
    refuse("order", [](auto&, auto& p) {
        for (auto& block : p.graphs.actor.blocks)
            if (block.name == "both") std::swap(block.sources[0], block.sources[1]);
    });
    refuse("normalization", [](auto&, auto& p) {
        p.task.observation.groups[0].normalization.mode = core::ObservationNormalization::Running;
        p.task.observation.groups[0].normalization.excluded.assign(2, false);
    });
    refuse("tanh", [](auto&, auto& p) { p.task.actions[0].mapping = schema::ActionMapping::Tanh; });
    refuse("log_std", [](auto&, auto& p) { p.graphs.actor.blocks.back().logStd.stateDependent = true; });
    refuse("conditional", [](auto&, auto& p) { p.task.activities.emplace_back(); });
    refuse("single agent", [](auto&, auto& p) { p.task.maximumAgents = 2; });
}

} // namespace

int main()
{
    try
    {
        fs::path const folder = fs::temp_directory_path() / ("ppokit_onnx_" + std::to_string(std::random_device{}()));
        Check(fs::create_directory(folder), "cannot create test directory");
        fs::path const path = folder / "actor.ppokit";
        ExternalFile(path);
        RoundTrip(path, "gaussian");
        RoundTrip(path, "categorical");
        RoundTrip(path, "bernoulli");
        ReaderRefusals();
        Refusals(path);
        DynamicRangeIsRefused(path);
        fs::remove(folder);
        return 0;
    }
    catch (std::exception const& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
