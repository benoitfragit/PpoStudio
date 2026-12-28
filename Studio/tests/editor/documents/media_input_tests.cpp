// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/editor/documents/media_input_tests.cpp
 * @brief Insert an encoder on a live input and read the resulting graph as training does.
 */
#include "ppokit/editor/graph_document.hpp"
#include "ppokit/editor/media_input.hpp"
#include "ppokit/editor/observation_graph.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

namespace {

using namespace ppokit;
using editor::GraphDocument;
using editor::MediaInput;
using editor::Network;

constexpr char Task[] = R"({
  "schema":"ppokit.task/1", "name":"camera", "namespace":"camera",
  "observation":{"sensor":{"size":48}},
  "actions":{"move":{"head":"categorical","names":["direction"],"categories":2}},
  "rewards":{"Progress":{"label":"Progress"}}
})";

constexpr char Graph[] = R"({
  "schema":"ppokit.graph/2",
  "actor":{
    "nodes":{"read":{"type":"input","from":"observation.sensor"},
             "small":{"type":"dense","width":4,"activation":"relu"},
             "join":{"type":"concat"},"move":{"type":"categorical_head"}},
    "edges":[["read","small"],["small","join.in1"],["read","join.in2"],["join","move"]]
  },
  "critic":{
    "nodes":{"read":{"type":"input","from":"observation.sensor"},"score":{"type":"value"}},
    "edges":[["read","score"]]
  }
})";

void Check(bool condition, std::string const& description)
{
    if (!condition) throw std::runtime_error(description);
}

std::string Refused(GraphDocument& document, schema::TaskSchema const& task, MediaInput const& settings)
{
    std::string const graph = document.GraphJson();
    std::string const layout = document.LayoutJson();
    bool const undo = document.CanUndo();
    bool const redo = document.CanRedo();
    try
    {
        editor::InsertMediaInput(document, Network::Actor, "read", task, settings);
    }
    catch (std::invalid_argument const& error)
    {
        Check(*error.what() != '\0', "a refusal explains what to fix");
        Check(document.GraphJson() == graph && document.LayoutJson() == layout
                && document.CanUndo() == undo && document.CanRedo() == redo,
            "a rejected edit preserves wires, positions and history");
        return error.what();
    }
    throw std::runtime_error("invalid encoder accepted");
}

/** @brief The values from the public SDK go all the way through the graph the user will train. */
void Play(GraphDocument const& document, schema::TaskSchema const& task, Network network, float const* values)
{
    auto const graphs = schema::ParseBlockGraph(document.GraphJson(), "network.json", task);
    auto graph = schema::BuildGraph(network == Network::Actor ? graphs.actor : graphs.critic);
    std::mt19937 engine(17);
    graph.Initialize(engine);
    graph.Reserve(1);
    auto const output = graph.Forward({{values, nullptr}});
    Check(std::isfinite(output.values[0]), "finite output on the first step of the episode");
}

void Image(schema::TaskSchema const& task)
{
    auto document = GraphDocument::Open(Graph);
    std::string const original = document.GraphJson();
    std::string const layout = document.LayoutJson();
    MediaInput image;
    image.width = image.height = 4;
    image.channels = 3;
    image.filters = 5;
    image.pool = true;
    std::string const out = editor::InsertMediaInput(document, Network::Actor, "read", task, image);
    auto const validation = document.Validate(task);
    Check(validation.valid, validation.message);
    Check(validation.actorShapes.at(out).width == 5 * 2 * 2 && validation.actorShapes.at("join").width == 24,
        "pooling halves both dimensions of each filter");
    bool dense = false;
    bool skip = false;
    for (auto const& edge : document.At(Network::Actor).edges)
    {
        if (edge.source != out) continue;
        if (edge.target == "small") dense = true;
        if (edge.target == "join" && edge.port == "in2") skip = true;
    }
    Check(dense && skip, "both branches now read the same encoder, including the numbered port");
    std::string const saved = document.GraphJson();
    auto const reopened = GraphDocument::Open(saved, document.LayoutJson());
    Check(reopened.GraphJson() == saved && reopened.Validate(task).valid, "the encoded graph round trips");
    std::array<std::uint8_t, 48> pixels{};
    pixels[0] = 255;
    std::array<float, 48> row{};
    media::WriteImage({pixels.data(), pixels.size(), 4, 4, 3}, row.data(), row.size());
    Play(reopened, task, Network::Actor, row.data());
    Refused(document, task, image); // A second encoder would feed 20 values to a convolution expecting 48.
    document.Undo();
    Check(document.GraphJson() == original && document.LayoutJson() == layout && !document.CanUndo(),
        "one undo restores the entire drawing");
    image.width = 3;
    Refused(document, task, image);
    document.Redo();
    Check(document.GraphJson() == saved, "wrong dimensions did not lose redo");
}

/** @brief Both grids contain 48 values. Feeding one to a reader of the other scrambles its rows. */
void KeepsPixelLayout(schema::TaskSchema const& task)
{
    auto document = GraphDocument::Open(Graph);
    MediaInput image;
    image.channels = 3;
    image.height = image.width = 4;
    image.pool = false;
    auto const first = editor::InsertMediaInput(document, Network::Actor, "read", task, image);
    Check(document.Validate(task).valid, "the first convolution reads 3 x 4 x 4");
    image.filters = 12;
    image.pool = true;
    auto const reason = Refused(document, task, image);
    Check(reason.find(first) != std::string::npos && reason.find("pixel") != std::string::npos,
        "12 x 2 x 2 would change the pixel layout of " + first + ": " + reason);
}

/** @brief A Conv 1D would read 12 pooled maps of 2 x 2 as three lines of 16 positions. */
void KeepsLineLayout(schema::TaskSchema const& task)
{
    auto document = GraphDocument::Open(Graph);
    auto const scan = document.AddNode(Network::Actor, schema::BlockType::Conv1d, {});
    document.SetParameter(Network::Actor, scan, "channels", 3);
    document.Connect(Network::Actor, "read", scan, "");
    document.Connect(Network::Actor, scan, "small", "");
    Check(document.Validate(task).valid, "the convolution reads three lines of 16 positions");
    MediaInput image;
    image.channels = 3;
    image.height = image.width = 4;
    image.filters = 12;
    image.pool = true;
    auto const reason = Refused(document, task, image);
    Check(reason.find(scan) != std::string::npos && reason.find("line") != std::string::npos,
        "explain the existing line layout of " + scan + ": " + reason);
}

/** @brief Both dense layers still give four values. Only one would now read 20 instead of 48. */
void ExplainsSharedInputs(schema::TaskSchema const& task)
{
    auto document = GraphDocument::Open(Graph);
    auto const copy = document.AddNode(Network::Critic, schema::BlockType::Dense, {});
    document.SetParameters(Network::Critic, copy, {{"width", 4}, {"activation", "relu"}, {"share", "small"}});
    document.Connect(Network::Critic, "read", copy, "");
    document.Connect(Network::Critic, copy, "score", "");
    Check(document.Validate(task).valid, "the critic shares the actor's small layer");
    MediaInput image;
    image.channels = 3;
    image.height = image.width = 4;
    image.filters = 5;
    auto const reason = Refused(document, task, image);
    Check(reason.find(copy) != std::string::npos && reason.find("shared") != std::string::npos
            && reason.find("input size") != std::string::npos,
        "explain the unequal inputs of the shared layer: " + reason);
    image.pool = false;
    image.filters = 3;
    editor::InsertMediaInput(document, Network::Actor, "read", task, image);
    Check(document.Validate(task).valid, "a shared layer can keep its input size");
}

void Video(schema::TaskSchema const& task)
{
    MediaInput video;
    video.kind = MediaInput::Kind::Video;
    video.width = 6;
    video.height = 4;
    video.frames = 2;
    video.pool = false;
    auto stacked = GraphDocument::Open(Graph);
    std::string const out = editor::InsertMediaInput(stacked, Network::Critic, "read", task, video);
    auto const validation = stacked.Validate(task);
    Check(validation.valid, validation.message);
    auto const node = nlohmann::ordered_json::parse(stacked.GraphJson()).at("critic").at("nodes").at(out);
    Check(node.at("type") == "conv2d" && node.at("channels") == 2, "two grayscale frames share one convolution");

    std::array<std::uint8_t, 24> pixels{};
    media::FrameStack<float> stack(2, 6, 4);
    stack.Reset({pixels.data(), pixels.size(), 6, 4});
    pixels[2] = 255;
    stack.Push({pixels.data(), pixels.size(), 6, 4});
    Play(stacked, task, Network::Critic, stack.Values().data());

    video.frames = 1;
    video.height = 8;
    video.memoryWidth = 7;
    for (auto memory : {MediaInput::Memory::Gru, MediaInput::Memory::Lstm})
    {
        auto document = GraphDocument::Open(Graph);
        video.memory = memory;
        std::string const last = editor::InsertMediaInput(document, Network::Critic, "read", task, video);
        auto const result = document.Validate(task);
        Check(result.valid && result.criticShapes.at(last).width == 7, "the memory feeds the critic");
        Play(document, task, Network::Critic, stack.Values().data());
        auto const nodes = nlohmann::ordered_json::parse(document.GraphJson()).at("critic").at("nodes");
        Check(nodes.at(last).at("type") == (memory == MediaInput::Memory::Gru ? "gru" : "lstm"),
            "the selected recurrent block follows a single frame");
    }
}

void Text(schema::TaskSchema const& task)
{
    MediaInput text;
    text.kind = MediaInput::Kind::Text;
    text.embeddingWidth = 3;
    auto document = GraphDocument::Open(Graph);
    document.OpenObservation(Task, task, {});
    std::string const last = editor::InsertMediaInput(document, Network::Actor, "read", task, text);
    auto const result = document.Validate(task);
    Check(result.valid && result.actorShapes.at(last).width == 48 * 3, "one learned vector per token");
    std::array<float, 48> row{};
    media::WriteText("Flap 5\xC2\xB0", row.data(), row.size());
    Play(document, task, Network::Actor, row.data());
    auto normalized = nlohmann::ordered_json::parse(Task);
    normalized["observation"]["sensor"]["normalize"] = "running";
    auto other = GraphDocument::Open(Graph);
    Refused(other, schema::ParseTaskSchema(normalized.dump(), "task.json"), text);
}

void FromSignals()
{
    auto game = nlohmann::ordered_json::parse(Task);
    game["observation"] = nlohmann::ordered_json::object();
    auto const task = schema::ParseTaskSchema(game.dump(), "task.json");
    auto document = GraphDocument::Open(Graph);
    document.OpenObservation(game.dump(), task, {});
    document.SetSignals(R"({"schema":"ppokit.signals/1","signals":[{"name":"camera","kind":"vector","size":48}]})");
    auto const source = document.AddSignal("camera", {});
    auto const group = document.AddGroup({});
    document.Connect(Network::Observation, source, group, editor::MorePort);
    document.RenameNode(Network::Observation, group, "sensor");
    auto const written = document.ObservationJson();
    MediaInput image;
    image.channels = 3;
    image.height = image.width = 4;
    editor::InsertMediaInput(document, Network::Actor, "read", task, image);
    auto const result = document.Validate(task);
    Check(result.valid && result.computedTask && document.ObservationJson() == written,
        "an input can read the group drawn in Observation without changing it: " + result.message);
}

void Budgets(schema::TaskSchema const& task)
{
    auto document = GraphDocument::Open(Graph);
    MediaInput text;
    text.kind = MediaInput::Kind::Text;
    text.categories = 1 << 24;
    Refused(document, task, text);
    text.categories = 2;
    text.embeddingWidth = 128;
    document.SetParameter(Network::Actor, "small", "width", 3000);
    // 48 x 128 outputs would require 18,432,000 weights in the next dense layer alone.
    Refused(document, task, text);
    // The same expansion also reaches a layer through the second port of a Concat.
    document.SetParameter(Network::Actor, "small", "width", 4);
    auto const layer = document.AddNode(Network::Actor, schema::BlockType::Dense, {});
    document.SetParameter(Network::Actor, layer, "width", 3000);
    document.Connect(Network::Actor, "join", layer, "");
    document.Connect(Network::Actor, layer, "move", "");
    Refused(document, task, text);
}

} // namespace

int main()
{
    try
    {
        auto const task = ppokit::schema::ParseTaskSchema(Task, "task.json");
        Image(task);
        KeepsPixelLayout(task);
        KeepsLineLayout(task);
        ExplainsSharedInputs(task);
        Video(task);
        Text(task);
        Budgets(task);
        FromSignals();
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    std::cout << "PPOKit media input tests passed\n";
    return 0;
}
