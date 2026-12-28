// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Studio/editor/documents/media_input.cpp
 * @brief Image, video and text settings of an Input, applied with the gestures of the editor.
 */
#include "ppokit/editor/media_input.hpp"

#include <algorithm>
#include <cstdint>
#include <map>
#include <stdexcept>

namespace ppokit::editor {
namespace {

using Kind = MediaInput::Kind;
using Memory = MediaInput::Memory;
using schema::BlockType;
using Json = nlohmann::ordered_json;

// Validation constructs the blocks, including the weights of every position of an embedding.
// Limit the shortcut itself, before allocating. The limits of hand-drawn graphs are unchanged.
constexpr std::int64_t LargestSize = 1 << 20;
constexpr std::int64_t LargestTable = 1 << 24;

bool Size(int value)
{
    return value > 0 && value <= LargestSize;
}

int Kernel(MediaInput const& settings)
{
    return settings.width < 3 || settings.height < 3 ? 1 : 3;
}

/**
 * @brief A small encoder can still make its next dense layer enormous. Count the new columns
 * before validation allocates them. A concatenation may carry several copies to the same reader.
 */
void CheckReaders(NetworkDocument const& drawing, std::map<std::string, graph::Shape> const& shapes,
    std::string const& input, std::size_t values)
{
    struct Reader final
    {
        std::size_t waiting = 0;
        std::int64_t columns = 0;
        bool readsLayout = false;
        std::vector<EditorNode const*> next;
    };
    std::map<std::string, Reader> readers;
    std::map<std::string, EditorNode const*> nodes;
    for (auto const& node : drawing.nodes) nodes.emplace(node.name, &node);
    for (auto const& edge : drawing.edges)
    {
        auto const target = nodes.find(edge.target);
        if (target == nodes.end() || nodes.count(edge.source) == 0) continue;
        readers[edge.source].next.push_back(target->second);
        ++readers[edge.target].waiting;
    }
    std::vector<EditorNode const*> ready;
    for (auto const& node : drawing.nodes)
        if (readers[node.name].waiting == 0) ready.push_back(&node);
    readers[input].columns = static_cast<std::int64_t>(values);
    readers[input].readsLayout = true;
    std::int64_t left = LargestTable;
    while (!ready.empty())
    {
        EditorNode const& node = *ready.back();
        ready.pop_back();
        Reader const& here = readers.at(node.name);
        bool const passes = node.name == input || node.type == "concat" || node.type == "add" || node.type == "layer_norm";
        // A 12 x 2 x 2 output fits both 3 x 16 and 3 x 4 x 4 by count alone.
        if (here.readsLayout && (node.type == "conv1d" || node.type == "conv2d" || node.type == "pool2d"))
        {
            auto const layout = node.type == "conv1d" ? "one line per channel" : "the pixel grid";
            throw std::invalid_argument("No blocks added. '" + node.name + "' already reads " + layout
                + ". Edit that block instead to preserve the layout.");
        }
        if (!passes && here.columns != 0)
        {
            if (node.type == "embedding")
                throw std::invalid_argument("An embedding already reads this input. Edit its settings instead.");
            auto const shape = shapes.find(node.name);
            auto const width = node.parameters.find("width");
            std::int64_t const units = shape != shapes.end() ? static_cast<std::int64_t>(shape->second.width)
                : width != node.parameters.end() && width->is_number_integer() ? width->get<std::int64_t>() : 0;
            int const gates = node.type == "lstm" ? 4 : node.type == "gru" ? 3 : node.type == "gaussian_head" ? 2 : 1;
            if (node.type == "dense" || node.type == "mlp" || node.type == "gru" || node.type == "lstm"
                || node.type == "gaussian_head" || node.type == "categorical_head" || node.type == "bernoulli_head")
            {
                if (units < 0 || units > left / gates / here.columns)
                    throw std::invalid_argument("Too many weights feeding '" + node.name + "'. Reduce the encoder output.");
                left -= units * gates * here.columns;
            }
        }
        for (auto const* next : here.next)
        {
            Reader& target = readers.at(next->name);
            // Select fixes the width, but the selected positions still refer to the original input.
            if (here.readsLayout && (passes || node.type == "select")) target.readsLayout = true;
            if (passes)
            {
                if (next->type == "add") target.columns = std::max(target.columns, here.columns);
                else target.columns = std::min(LargestTable + 1, target.columns + here.columns);
            }
            if (--target.waiting == 0) ready.push_back(next);
        }
    }
}

} // namespace

schema::ObservationGroup const* MediaGroup(schema::TaskSchema const& task, Network network, EditorNode const& input)
{
    if ((network != Network::Actor && network != Network::Critic) || input.type != "input") return nullptr;
    auto const from = input.parameters.find("from");
    if (from == input.parameters.end() || !from->is_string()) return nullptr;
    for (schema::ObservationGroup const& group : task.observation.groups)
        if (!group.isSet && *from == "observation." + group.name) return &group;
    return nullptr;
}

MediaPreview PreviewMediaInput(schema::ObservationGroup const& group, MediaInput const& settings)
{
    if (group.isSet || group.Size() == 0 || group.Size() > LargestSize)
        return {"Choose a plain group of 1 to 1048576 values."};
    std::int64_t const count = static_cast<std::int64_t>(group.Size());
    std::int64_t outputs = 0;
    std::int64_t weights = 0;
    if (settings.kind == Kind::Text)
    {
        if (group.normalization.mode != core::ObservationNormalization::None)
            return {"Text needs the original IDs. Choose a group without normalization."};
        if (settings.categories < 2 || settings.categories > LargestTable || !Size(settings.embeddingWidth))
            return {"Use at least two categories and a positive embedding width."};
        outputs = count * settings.embeddingWidth;
        if (outputs > LargestTable / settings.categories)
            return {"Embedding too large. Reduce the length, categories or width."};
        weights = outputs * settings.categories;
    }
    else
    {
        if (!Size(settings.width) || !Size(settings.height) || !Size(settings.frames) || !Size(settings.filters)
            || (settings.channels != 1 && settings.channels != 3))
            return {"Use positive sizes, with one grey plane or three RGB planes."};
        if (settings.kind == Kind::Image && settings.frames != 1) return {"Choose Video for more than one frame."};
        if (settings.kind == Kind::Video && settings.frames == 1 && settings.memory == Memory::None)
            return {"With one frame per step, choose GRU or LSTM. For a stack, give its frame count."};
        std::int64_t const planes = settings.channels * settings.frames;
        std::int64_t const pixels = static_cast<std::int64_t>(settings.width) * settings.height;
        if (pixels * planes != count)
            return {"The shape needs " + std::to_string(pixels * planes) + " values. This group has " + std::to_string(count) + "."};
        if (pixels * settings.filters > LargestTable) return {"Too many filter outputs. Reduce Filters."};
        if (settings.pool && (settings.width < 2 || settings.height < 2))
            return {"Pool 2D needs at least two rows and two columns."};
        int const step = settings.pool ? 2 : 1;
        outputs = static_cast<std::int64_t>(settings.filters) * (settings.width / step) * (settings.height / step);
        weights = (planes * Kernel(settings) * Kernel(settings) + 1) * settings.filters;
        if (settings.kind == Kind::Video && settings.memory != Memory::None)
        {
            if (!Size(settings.memoryWidth)) return {"Choose a positive memory width."};
            std::int64_t const gates = settings.memory == Memory::Gru ? 3 : 4;
            weights += gates * settings.memoryWidth * (outputs + settings.memoryWidth + 2);
            outputs = settings.memoryWidth;
        }
        if (weights > LargestTable) return {"Too many weights. Reduce Filters or memory width."};
    }
    if (outputs > 65536) return {"More than 65536 outputs. Reduce the width or use pooling."};
    return {{}, static_cast<std::size_t>(outputs), static_cast<std::size_t>(weights)};
}

std::string InsertMediaInput(GraphDocument& document, Network network, std::string input, schema::TaskSchema const& game,
    MediaInput const& settings, float column)
{
    NetworkDocument const& drawing = document.At(network);
    auto const source = std::find_if(drawing.nodes.begin(), drawing.nodes.end(),
        [&](EditorNode const& node) { return node.name == input; });
    Validation const before = document.Validate(game);
    auto const* group = source == drawing.nodes.end() ? nullptr
        : MediaGroup(before.computedTask ? *before.computedTask : game, network, *source);
    if (!group) throw std::invalid_argument("Choose an input that reads a plain observation group.");
    MediaPreview const preview = PreviewMediaInput(*group, settings);
    if (!preview.problem.empty()) throw std::invalid_argument(preview.problem);

    CheckReaders(drawing, network == Network::Actor ? before.actorShapes : before.criticShapes, input, preview.outputs);
    Position next = source->position;
    std::vector<EditorEdge> readers;
    for (EditorEdge const& edge : drawing.edges)
        if (edge.source == input) readers.push_back(edge);
    std::string last = input;
    document.Grouped([&] {
        bool const text = settings.kind == Kind::Text;
        bool const memory = settings.kind == Kind::Video && settings.memory != Memory::None;
        float room = column * (1.F + (!text && settings.pool ? 1.F : 0.F) + (memory ? 1.F : 0.F));
        float gap = column;
        for (EditorNode const& node : drawing.nodes)
            if (node.position.x > next.x) gap = std::min(gap, node.position.x - next.x);
        // The memory block shows a longer line explaining its state and reset.
        if (memory) room += column;
        room += column - gap;
        for (EditorNode const& node : drawing.nodes)
            if (node.position.x > next.x) document.MoveNode(network, node.name, {node.position.x + room, node.position.y});
        auto const append = [&](BlockType type, Json const& parameters) {
            next.x += column;
            std::string const node = document.AddNode(network, type, next);
            document.SetParameters(network, node, parameters);
            document.Connect(network, last, node, "");
            last = node;
        };
        if (text)
            append(BlockType::Embedding, {{"categories", settings.categories}, {"width", settings.embeddingWidth}});
        else
        {
            append(BlockType::Conv2d, {{"height", settings.height}, {"width", settings.width},
                {"channels", settings.channels * settings.frames}, {"filters", settings.filters},
                {"kernel", Kernel(settings)}, {"stride", 1}, {"padding", "zero"}, {"activation", "relu"}});
            if (settings.pool)
                append(BlockType::Pool2d, {{"channels", settings.filters}, {"height", settings.height},
                    {"width", settings.width}, {"mode", "max"}, {"kernel", 2}, {"stride", 2}});
            if (memory)
                append(settings.memory == Memory::Gru ? BlockType::Gru : BlockType::Lstm, {{"width", settings.memoryWidth}});
        }
        for (EditorEdge const& edge : readers) document.Connect(network, last, edge.target, edge.port);
        if (before.valid)
        {
            Validation const after = document.Validate(game);
            // The edit leaves both shared blocks intact. Only the width reaching one of them changed.
            if (!after.valid && after.network == Network::Critic && after.field == "share")
                throw std::invalid_argument("No blocks added. The shared layer '" + after.node
                    + "' in the critic needs the same input size as its actor layer. This edit changes only the "
                    + NetworkName(network) + ".");
            if (!after.valid) throw std::invalid_argument("No blocks added. " + after.message);
        }
    });
    return last;
}

} // namespace ppokit::editor
