// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Editable block graph: lenient reading, operations with undo, live validation.
 */
#include "ppokit/editor/graph_document.hpp"

#include <algorithm>
#include <cctype>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace ppokit::editor {
namespace {

using Json = nlohmann::ordered_json;

constexpr char const* GraphSchemaVersion = "ppokit.graph/2";
constexpr char const* LayoutSchemaVersion = "ppokit.graph-layout/1";
/** @brief Undo steps kept; older ones are dropped. */
constexpr std::size_t UndoDepth = 200;
/** @brief Spacing of automatically placed nodes, in canvas units. */
constexpr float ColumnSpacing = 240.F;
/** @brief Height of a node without ports (title, type and output), at 100 % zoom. */
constexpr float NodeBaseHeight = 90.F;
/** @brief Height of one input port row, at 100 % zoom. */
constexpr float PortHeight = 28.F;
/** @brief Free space between two nodes of one column. */
constexpr float RowGap = 36.F;

bool IsIdentifier(std::string const& text) noexcept
{
    if (text.empty() || std::isdigit(static_cast<unsigned char>(text.front())) != 0)
    {
        return false;
    }
    return std::all_of(text.begin(), text.end(),
        [](char const character) { return std::isalnum(static_cast<unsigned char>(character)) != 0 || character == '_'; });
}

bool HasNode(NetworkDocument const& network, std::string const& name)
{
    return std::any_of(network.nodes.begin(), network.nodes.end(),
        [&name](EditorNode const& node) { return node.name == name; });
}

/** @brief First unused name "<base>_<n>", n counting from 1. */
std::string FreeName(NetworkDocument const& network, std::string const& base)
{
    std::size_t index = 1;
    while (HasNode(network, base + "_" + std::to_string(index)))
    {
        ++index;
    }
    return base + "_" + std::to_string(index);
}

std::vector<BlockInfo> MakeCatalog()
{
    using schema::BlockType;
    return {
        {BlockType::Input, "Inputs", "Input", "Reads one group of task.json: a vector, or a masked set of entities.",
            Json{{"from", ""}}},
        {BlockType::Dense, "Dense", "Dense", "Fully connected layer: width outputs, then the activation.",
            Json{{"width", 64}, {"activation", "tanh"}}},
        {BlockType::Mlp, "Dense", "MLP", "Stack of dense layers of the same width and activation.",
            Json{{"layers", 2}, {"width", 64}, {"activation", "tanh"}}},
        {BlockType::LayerNorm, "Dense", "Layer norm",
            "Normalizes a vector: subtracts its mean, divides by its standard deviation, then applies a learned "
            "gain and bias per value. Use it between the layers of a deep network (three layers or more), or "
            "after an Add, when training is unstable or sensitive to the scale of the inputs. Each row is "
            "normalized alone, so the block behaves the same in training and when the policy plays. A shallow "
            "network (one or two layers) rarely needs it.",
            Json::object()},
        {BlockType::Embedding, "Dense", "Embedding",
            "Learned vector for each category number of its input. Use it when features of the observation are "
            "the number of a kind, a mode or a phase (0, 1, 2...) and not a quantity: a dense layer would read 2 "
            "as twice 1, the embedding learns what each category means. Categories is how many values a feature "
            "can take (numbered from 0); Width is the size of the vector of a category. The output holds one "
            "vector per feature, one after the other. Wire it to an input of task.json (through Select to keep "
            "the category features only) that is not normalized; a value that is not a category number stops "
            "the run with a message.",
            Json{{"categories", 4}, {"width", 8}}},
        {BlockType::Concat, "Combine", "Concat", "Joins vectors end to end, in port order in1, in2...", Json::object()},
        {BlockType::Select, "Combine", "Select",
            "Keeps some values of its input, in the order you choose. On a set, keeps the same values of every entity.",
            Json{{"indices", Json::array({0})}}},
        {BlockType::Add, "Combine", "Add",
            "Sums vectors of the same width, value by value (ports in1, in2...). Use it for a residual "
            "connection: wire a signal to in1 and, to in2, the output of one or two layers that read the same "
            "signal and end with the same width. The layers then learn a correction to the signal, which makes "
            "deep networks easier to train. To join vectors of different widths, use Concat.",
            Json::object()},
        {BlockType::DynamicRange, "Combine", "Dynamic range",
            "Places a value between a minimum and a maximum that change at every decision. Value 250, minimum 200, "
            "maximum 300: Relative gives 0.5, Centered 0, Margins 50 and 50 with a scale of 1. The value and the "
            "limits must be in the same unit. Wire each port to a Select that keeps one field of the observation; "
            "when a field does not exist there, the simulator must write it.",
            Json{{"mode", "relative"}}},
        {BlockType::ConcatSets, "Sets", "Concat sets",
            "Stacks sets of the same width into one set (e.g. friendly tracks then the objective). Masks follow.",
            Json::object()},
        {BlockType::EntityEncoder, "Sets", "Entity encoder",
            "Same dense layer applied to every present entity of a set; absent entities stay zero.",
            Json{{"width", 8}, {"activation", "tanh"}}},
        {BlockType::MaskedAttention, "Sets", "Masked attention",
            "One query attends over the present entities (score q.e/sqrt(d), softmax). Zero for an empty set. "
            "With keys, the scores use a separate keys set and the output averages the set.",
            Json::object()},
        {BlockType::SetAttention, "Sets", "Set attention",
            "Self-attention: every present entity of a set looks at all the present entities and takes from them "
            "what matters to it; the output is a set of the same shape, with the same mask. Use it after an "
            "Entity encoder when what an entity means depends on the others (which threat is the closest, who "
            "already covers a target), before a Masked attention or a Masked pool that summarizes the set. "
            "Residual adds each entity to its output, so the block starts close to doing nothing and learns a "
            "correction: keep it on unless you have a reason. If each entity can be judged alone, an Entity "
            "encoder is enough and cheaper: the cost grows with the square of the number of entities.",
            Json{{"residual", true}}},
        {BlockType::MaskedPool, "Sets", "Masked pool",
            "Mean or maximum over the present entities, so the output ignores their order and number.",
            Json{{"mode", "mean"}}},
        {BlockType::Conv1d, "Convolution", "Conv 1D",
            "Convolution along a line: every filter slides a small kernel over the input and detects one local "
            "pattern wherever it is (e.g. an obstacle in the ranges of a lidar). The input vector holds its "
            "channels one after the other; the output holds its filters one after the other, so a second Conv 1D "
            "takes as many channels as this one has filters. Circular padding joins the two ends (a lidar in "
            "azimuth).",
            Json{{"channels", 1}, {"filters", 8}, {"kernel", 3}, {"stride", 1}, {"padding", "zero"},
                {"activation", "tanh"}}},
        {BlockType::Conv2d, "Convolution", "Conv 2D",
            "Convolution over a grid: every filter slides a small square kernel over rows and columns and detects "
            "one local pattern wherever it is (e.g. the ranges of a lidar by elevation layer and azimuth, or a "
            "local map). The input vector holds its channels one after the other, each one row after row: set "
            "Height and Width to that grid. The output holds its filters the same way, so a second Conv 2D takes "
            "as many channels as this one has filters. circular_width joins the first and last columns (a lidar "
            "in azimuth).",
            Json{{"channels", 1}, {"height", 3}, {"width", 3}, {"filters", 8}, {"kernel", 3}, {"stride", 1},
                {"padding", "zero"}, {"activation", "tanh"}}},
        {BlockType::Pool2d, "Convolution", "Pool 2D",
            "Shrinks the grids a Conv 2D gives: each output is the maximum (or the mean) of a small square of "
            "values, channel by channel. Use it after a Conv 2D to keep whether a pattern is there while "
            "forgetting exactly where, and to divide the number of values the next layers read (a kernel and a "
            "stride of 2 keep one value out of four). Set Channels to the Filters of the Conv 2D before it, and "
            "Height and Width to the rows and columns of its output. max keeps the strongest detection; mean "
            "smooths. On a small grid (a few rows), a Conv 2D with a stride does the same with fewer blocks.",
            Json{{"mode", "max"}, {"channels", 1}, {"height", 3}, {"width", 3}, {"kernel", 2}, {"stride", 2}}},
        {BlockType::Gru, "Memory", "GRU (memory)",
            "Recurrent memory: its output depends on the earlier steps of the episode, not only on the current "
            "input. Use it when one observation does not tell the whole state (a target that leaves the sensors, "
            "a speed to infer from positions); with complete observations a Dense is cheaper and learns faster. "
            "Width is the size of the memory. The memory is cleared at the start of every episode; the training "
            "setting sequence_length is how many consecutive steps it learns through.",
            Json{{"width", 32}}},
        {BlockType::Lstm, "Memory", "LSTM (memory)",
            "Recurrent memory with a cell: besides its output, it carries from step to step a cell that it "
            "writes, keeps or forgets through three gates. Use it instead of a GRU when the policy must remember "
            "something for many steps (an event seen long ago, a count), or when a GRU of the same width does "
            "not learn the task; a GRU has fewer weights and is the one to try first. With complete "
            "observations, neither is needed. Width is the size of the output and of the cell. The memory is "
            "cleared at the start of every episode; the training setting sequence_length is how many "
            "consecutive steps it learns through.",
            Json{{"width", 32}}},
        {BlockType::GaussianHead, "Outputs", "Gaussian head",
            "Means of the Gaussian actions of task.json; the log-std is a learned parameter, or a clamped "
            "dense layer of the same input (state).",
            Json::object()},
        {BlockType::BernoulliHead, "Outputs", "Bernoulli head", "Logits of the Bernoulli (on/off) actions of task.json.",
            Json::object()},
        {BlockType::CategoricalHead, "Outputs", "Categorical head",
            "Logits of the categorical (one choice among several) actions of task.json: one output per "
            "category of each action.",
            Json::object()},
        {BlockType::Value, "Outputs", "Value", "State value estimated by the critic.", Json::object()},
    };
}

Json ReadJson(std::string_view text, char const* source)
{
    try
    {
        return Json::parse(text.begin(), text.end());
    }
    catch (nlohmann::json::exception const& error)
    {
        throw schema::SchemaError(source, "", std::string("invalid JSON: ") + error.what());
    }
}

/** @brief Reads a network as drawn; malformed entries are kept as far as possible. */
NetworkDocument ReadNetwork(Json const& root, char const* name)
{
    NetworkDocument network;
    if (!root.contains(name) || !root.at(name).is_object())
    {
        return network;
    }
    Json const& source = root.at(name);
    if (source.contains("nodes") && source.at("nodes").is_object())
    {
        for (auto const& [nodeName, node] : source.at("nodes").items())
        {
            EditorNode entry;
            entry.name = nodeName;
            if (node.is_object())
            {
                for (auto const& [key, value] : node.items())
                {
                    if (key == "type" && value.is_string())
                    {
                        entry.type = value.get<std::string>();
                    }
                    else if (key != "type")
                    {
                        entry.parameters[key] = value;
                    }
                }
            }
            network.nodes.push_back(std::move(entry));
        }
    }
    if (source.contains("edges") && source.at("edges").is_array())
    {
        for (Json const& edge : source.at("edges"))
        {
            if (!edge.is_array() || edge.size() != 2 || !edge[0].is_string() || !edge[1].is_string())
            {
                continue;
            }
            std::string const target = edge[1].get<std::string>();
            std::size_t const dot = target.find('.');
            network.edges.push_back({edge[0].get<std::string>(), target.substr(0, dot),
                dot == std::string::npos ? std::string() : target.substr(dot + 1)});
        }
    }
    return network;
}

Json WriteNetwork(NetworkDocument const& network)
{
    Json nodes = Json::object();
    for (EditorNode const& node : network.nodes)
    {
        Json entry = Json::object();
        entry["type"] = node.type;
        for (auto const& [key, value] : node.parameters.items())
        {
            entry[key] = value;
        }
        nodes[node.name] = std::move(entry);
    }
    Json edges = Json::array();
    for (EditorEdge const& edge : network.edges)
    {
        edges.push_back(Json::array({edge.source, edge.port.empty() ? edge.target : edge.target + "." + edge.port}));
    }
    return Json{{"nodes", std::move(nodes)}, {"edges", std::move(edges)}};
}

/** @brief Splits "actor.nodes.attend.query" or "actor.edges[3]" into its parts. */
void Locate(std::string const& path, Validation& validation)
{
    std::size_t const dot = path.find('.');
    std::string const head = path.substr(0, std::min(dot, path.find('[')));
    if (head == "team_critic")
    {
        validation.teamCritic = true;
        validation.field = dot == std::string::npos ? std::string() : path.substr(dot + 1);
        return;
    }
    for (Network const network : AllNetworks)
    {
        if (head == NetworkName(network))
        {
            validation.network = network;
        }
    }
    if (!validation.network || dot == std::string::npos)
    {
        return;
    }
    std::string const rest = path.substr(dot + 1);
    if (rest.rfind("edges[", 0) == 0)
    {
        validation.edge = static_cast<std::size_t>(std::stoul(rest.substr(6)));
        return;
    }
    if (rest.rfind("nodes.", 0) != 0)
    {
        return;
    }
    std::string const node = rest.substr(6);
    std::size_t const fieldDot = node.find('.');
    validation.node = node.substr(0, fieldDot);
    if (fieldDot != std::string::npos)
    {
        validation.field = node.substr(fieldDot + 1);
        validation.field = validation.field.substr(0, validation.field.find_first_of(".["));
    }
}

std::map<std::string, graph::Shape> Shapes(schema::BlockNetworkSpec const& network)
{
    std::map<std::string, graph::Shape> shapes;
    for (schema::BlockSpec const& block : network.blocks)
    {
        shapes[block.name] = block.output;
    }
    return shapes;
}

/**
 * @brief The outputs that have a layout, in words: "8 filters x 36 positions" for a conv1d
 *        block, "8 filters x 4 rows x 36 columns" for a conv2d block, "memory of 32 values,
 *        cleared at each episode" for a gru block.
 */
std::map<std::string, std::string> Layouts(schema::BlockNetworkSpec const& network)
{
    std::map<std::string, std::string> layouts;
    for (schema::BlockSpec const& block : network.blocks)
    {
        schema::ConvolutionSpec const& convolution = block.convolution;
        if (block.type == schema::BlockType::Conv1d)
        {
            layouts[block.name] = std::to_string(convolution.filters) + " filters x "
                + std::to_string(block.output.width / convolution.filters) + " positions";
        }
        if (block.type == schema::BlockType::Conv2d)
        {
            std::size_t const rows = graph::ConvOutputLength(convolution.height, convolution.kernel,
                convolution.stride, graph::VerticalPadding(convolution.gridPadding));
            layouts[block.name] = std::to_string(convolution.filters) + " filters x " + std::to_string(rows)
                + " rows x " + std::to_string(block.output.width / convolution.filters / rows) + " columns";
        }
        if (block.type == schema::BlockType::Pool2d) // block of blocks_extra.hpp
        {
            std::size_t const rows =
                graph::ConvOutputLength(convolution.height, convolution.kernel, convolution.stride, graph::ConvPadding::None);
            layouts[block.name] = std::to_string(convolution.channels) + " channels x " + std::to_string(rows)
                + " rows x " + std::to_string(block.output.width / convolution.channels / rows) + " columns";
        }
        if (block.type == schema::BlockType::Lstm) // block of blocks_extra.hpp
        {
            layouts[block.name] = "memory of " + std::to_string(2 * block.width) + " values (output and cell of "
                + std::to_string(block.width) + "), cleared at each episode";
        }
        if (block.type == schema::BlockType::Gru)
        {
            layouts[block.name] = "memory of " + std::to_string(block.width) + " values, cleared at each episode";
        }
    }
    return layouts;
}

/** @brief Longest chain of wires leading to each node (0 for nodes fed by nothing). */
std::map<std::string, std::size_t> Depths(NetworkDocument const& network)
{
    std::map<std::string, std::size_t> depth;
    for (EditorNode const& node : network.nodes)
    {
        depth[node.name] = 0;
    }
    // Bellman-Ford style relaxation, bounded by the node count so that a cycle cannot loop.
    for (std::size_t pass = 0; pass < network.nodes.size(); ++pass)
    {
        bool changed = false;
        for (EditorEdge const& edge : network.edges)
        {
            if (depth.count(edge.source) == 0 || depth.count(edge.target) == 0)
            {
                continue;
            }
            if (depth[edge.target] < depth[edge.source] + 1)
            {
                depth[edge.target] = depth[edge.source] + 1;
                changed = true;
            }
        }
        if (!changed)
        {
            break;
        }
    }
    return depth;
}

/** @brief True for the wire on `target.port`. */
bool IsWireTo(EditorEdge const& edge, std::string const& target, std::string const& port)
{
    return edge.target == target && edge.port == port;
}

/** @brief Removes the wire on `target.port`, if any. */
void DropWire(NetworkDocument& document, std::string const& target, std::string const& port)
{
    auto const end = std::remove_if(document.edges.begin(), document.edges.end(),
        [&](EditorEdge const& edge) { return IsWireTo(edge, target, port); });
    document.edges.erase(end, document.edges.end());
}

} // namespace

char const* NetworkName(Network network) noexcept
{
    switch (network)
    {
    case Network::Actor:
        return "actor";
    case Network::Critic:
        return "critic";
    case Network::Observers:
        return "observers";
    }
    return "actor";
}

std::vector<BlockInfo> const& BlockCatalog()
{
    static std::vector<BlockInfo> const catalog = MakeCatalog();
    return catalog;
}

BlockInfo const* FindBlock(std::string_view typeName)
{
    std::optional<schema::BlockType> const type = schema::BlockTypeFromName(typeName);
    if (!type)
    {
        return nullptr;
    }
    for (BlockInfo const& info : BlockCatalog())
    {
        if (info.type == *type)
        {
            return &info;
        }
    }
    return nullptr;
}

std::string DescribeActionGroup(schema::ActionGroup const& group)
{
    std::string components;
    for (std::string const& name : group.componentNames)
    {
        components += (components.empty() ? "" : ", ") + name;
    }
    std::ostringstream line;
    line << group.name << ": ";
    switch (group.head)
    {
    case schema::ActionHead::Gaussian:
        line << "continuous (" << components << "), from " << group.lowerBound << " to " << group.upperBound;
        break;
    case schema::ActionHead::Bernoulli:
        line << "on/off (" << components << ")";
        break;
    case schema::ActionHead::Categorical:
        line << "one choice among " << group.categories << " (" << components << ")";
        if (group.maskOffset)
        {
            line << ", allowed choices given by the observation";
        }
        break;
    }
    return line.str();
}

std::vector<std::string> HeadActionLines(schema::TaskSchema const& task, schema::BlockType head)
{
    schema::ActionHead family = schema::ActionHead::Gaussian;
    switch (head)
    {
    case schema::BlockType::GaussianHead:
        break;
    case schema::BlockType::BernoulliHead:
        family = schema::ActionHead::Bernoulli;
        break;
    case schema::BlockType::CategoricalHead:
        family = schema::ActionHead::Categorical;
        break;
    default:
        return {};
    }
    std::vector<std::string> lines;
    for (schema::ActionGroup const& group : task.actions)
    {
        if (group.head == family)
        {
            lines.push_back(DescribeActionGroup(group));
        }
    }
    return lines;
}

namespace {

/** @brief The keys of a "team_critic" section in the order the parser reads them; null for an empty one. */
Json InReadingOrder(Json const& section)
{
    std::vector<std::string> keys{"features", "pad_features"};
    for (schema::TeamCriticPart const& part : schema::TeamCriticParts())
    {
        keys.emplace_back(part.key);
    }
    for (auto const& [key, value] : section.items())
    {
        // A key the parser does not know stays, to be reported.
        if (std::find(keys.begin(), keys.end(), key) == keys.end()) keys.push_back(key);
    }
    Json ordered;
    for (std::string const& key : keys)
    {
        if (section.contains(key)) ordered[key] = section.at(key);
    }
    return ordered;
}

} // namespace

std::vector<std::string> InputChoices(schema::TaskSchema const& task, Network network)
{
    std::vector<std::string> choices;
    for (schema::ObservationGroup const& group : task.observation.groups)
    {
        choices.push_back("observation." + group.name);
    }
    if (network == Network::Critic && task.critic)
    {
        for (schema::ObservationGroup const& group : task.critic->groups)
        {
            choices.push_back("critic." + group.name);
        }
    }
    // The critic of SAC judges an action: the whole vector, or one of its continuous groups.
    if (network == Network::Critic)
    {
        std::vector<std::string> continuous;
        for (schema::ActionGroup const& group : task.actions)
        {
            if (group.head == schema::ActionHead::Gaussian) continuous.push_back("action." + group.name);
        }
        if (continuous.size() == task.actions.size() && !continuous.empty()) choices.push_back("action");
        choices.insert(choices.end(), continuous.begin(), continuous.end());
    }
    if (network == Network::Observers)
    {
        if (task.world)
        {
            for (schema::ObservationGroup const& group : task.world->groups)
            {
                choices.push_back("world." + group.name);
            }
        }
        choices.push_back("action");
        for (schema::ActionGroup const& group : task.actions)
        {
            choices.push_back("action." + group.name);
        }
        choices.push_back("reward");
    }
    return choices;
}

GraphDocument GraphDocument::Open(std::string_view graphText, std::string_view layoutText)
{
    Json const root = ReadJson(graphText, "network.json");
    if (!root.is_object() || !root.contains("schema") || root.at("schema") != GraphSchemaVersion)
    {
        throw schema::SchemaError("network.json", "schema",
            std::string("the editor opens \"") + GraphSchemaVersion + "\" files");
    }
    GraphDocument document;
    document.actor_ = ReadNetwork(root, "actor");
    document.critic_ = ReadNetwork(root, "critic");
    document.observers_ = ReadNetwork(root, "observers");
    if (root.contains("team_critic"))
    {
        document.teamCritic_ = root.at("team_critic");
    }
    if (root.contains("initialization"))
    {
        document.initialization_ = root.at("initialization");
    }
    if (root.contains("components") && root.at("components").is_array())
    {
        for (Json const& reference : root.at("components"))
        {
            if (reference.is_string())
            {
                document.components_.push_back(reference.get<std::string>());
            }
        }
    }

    // The layout only holds the places of the blocks: one that cannot be read counts as absent, and they are placed again.
    Json const layout = Json::parse(layoutText, nullptr, false);
    for (Network const network : AllNetworks)
    {
        NetworkDocument& target = document.Mutable(network);
        std::vector<bool> positioned(target.nodes.size(), false);
        char const* const name = NetworkName(network);
        for (std::size_t index = 0; index < target.nodes.size(); ++index)
        {
            if (!layout.contains(name) || !layout.at(name).contains(target.nodes[index].name))
            {
                continue;
            }
            Json const& position = layout.at(name).at(target.nodes[index].name);
            if (position.is_array() && position.size() == 2 && position[0].is_number() && position[1].is_number())
            {
                target.nodes[index].position = {position[0].get<float>(), position[1].get<float>()};
                positioned[index] = true;
            }
        }
        document.PlaceUnpositioned(network, positioned);
    }
    return document;
}

std::string GraphDocument::GraphJson() const
{
    Json root = Json::object();
    root["schema"] = GraphSchemaVersion;
    if (!components_.empty())
    {
        root["components"] = components_;
    }
    root["actor"] = WriteNetwork(actor_);
    root["critic"] = WriteNetwork(critic_);
    if (!observers_.nodes.empty())
    {
        root["observers"] = WriteNetwork(observers_);
    }
    if (!teamCritic_.is_null())
    {
        root["team_critic"] = teamCritic_;
    }
    if (!initialization_.is_null())
    {
        root["initialization"] = initialization_;
    }
    return root.dump(2) + "\n";
}

std::string GraphDocument::LayoutJson() const
{
    Json root = Json::object();
    root["schema"] = LayoutSchemaVersion;
    for (Network const network : AllNetworks)
    {
        Json positions = Json::object();
        for (EditorNode const& node : At(network).nodes)
        {
            positions[node.name] = Json::array({node.position.x, node.position.y});
        }
        root[NetworkName(network)] = std::move(positions);
    }
    return root.dump(2) + "\n";
}

NetworkDocument const& GraphDocument::At(Network network) const noexcept
{
    switch (network)
    {
    case Network::Critic:
        return critic_;
    case Network::Observers:
        return observers_;
    case Network::Actor:
        break;
    }
    return actor_;
}

NetworkDocument& GraphDocument::Mutable(Network network) noexcept
{
    switch (network)
    {
    case Network::Critic:
        return critic_;
    case Network::Observers:
        return observers_;
    case Network::Actor:
        break;
    }
    return actor_;
}

EditorNode& GraphDocument::RequireNode(Network network, std::string const& name)
{
    for (EditorNode& node : Mutable(network).nodes)
    {
        if (node.name == name)
        {
            return node;
        }
    }
    throw std::invalid_argument(std::string("PPOKit editor: no node '") + name + "' in the " + NetworkName(network));
}

std::string GraphDocument::AddNode(Network network, schema::BlockType type, Position position)
{
    Record();
    NetworkDocument& target = Mutable(network);
    std::string const base = schema::BlockTypeName(type);
    std::string const name = FreeName(target, base);
    EditorNode node;
    node.name = name;
    node.type = base;
    BlockInfo const* const info = FindBlock(base);
    node.parameters = info != nullptr ? info->defaults : Json::object();
    node.position = position;
    target.nodes.push_back(std::move(node));
    return name;
}

void GraphDocument::RemoveNode(Network network, std::string const& name)
{
    RequireNode(network, name);
    Record();
    NetworkDocument& target = Mutable(network);
    target.nodes.erase(std::remove_if(target.nodes.begin(), target.nodes.end(),
                           [&name](EditorNode const& node) { return node.name == name; }),
        target.nodes.end());
    target.edges.erase(std::remove_if(target.edges.begin(), target.edges.end(),
                           [&name](EditorEdge const& edge) { return edge.source == name || edge.target == name; }),
        target.edges.end());
}

void GraphDocument::RenameNode(Network network, std::string const& name, std::string const& newName)
{
    RequireNode(network, name);
    if (!IsIdentifier(newName))
    {
        throw std::invalid_argument("Use letters, numbers and underscores. Start with a letter or underscore.");
    }
    if (newName != name && HasNode(At(network), newName))
    {
        throw std::invalid_argument("This name is already used. Choose another name.");
    }
    Record();
    NetworkDocument& target = Mutable(network);
    RequireNode(network, name).name = newName;
    for (EditorEdge& edge : target.edges)
    {
        edge.source = edge.source == name ? newName : edge.source;
        edge.target = edge.target == name ? newName : edge.target;
    }
    if (network == Network::Actor)
    {
        // A critic block shares the parameters of an actor block by name.
        for (EditorNode& critic : critic_.nodes)
        {
            auto const share = critic.parameters.find("share");
            if (share != critic.parameters.end() && *share == name) *share = newName;
        }
    }
    // The team critic reads an actor block by name.
    bool const teamFeatures = network == Network::Actor && teamCritic_.is_object()
        && teamCritic_.contains("features") && teamCritic_.at("features") == name;
    if (teamFeatures)
    {
        teamCritic_["features"] = newName;
    }
}

void GraphDocument::SetParameter(Network network, std::string const& name, std::string const& key,
    nlohmann::ordered_json const& value)
{
    SetParameters(network, name, Json{{key, value}});
}

void GraphDocument::SetParameters(Network network, std::string const& name, nlohmann::ordered_json const& changes)
{
    EditorNode const& selected = RequireNode(network, name);
    if (!changes.is_object())
    {
        throw std::invalid_argument("PPOKit editor: parameter changes must be an object");
    }
    if (changes.contains("type"))
    {
        throw std::invalid_argument("PPOKit editor: the type of a node is fixed, add another node instead");
    }
    Network ownerNetwork = network;
    std::string ownerName = name;
    if (network == Network::Critic && !changes.contains("share"))
    {
        auto const share = selected.parameters.find("share");
        if (share != selected.parameters.end() && share->is_string())
        {
            ownerNetwork = Network::Actor;
            ownerName = share->get<std::string>();
            RequireNode(ownerNetwork, ownerName);
        }
    }
    Record();
    auto const apply = [&changes](EditorNode& node) {
        for (auto const& [key, value] : changes.items())
        {
            if (value.is_null()) node.parameters.erase(key);
            else node.parameters[key] = value;
        }
    };
    EditorNode& node = RequireNode(ownerNetwork, ownerName);
    apply(node);
    if (ownerNetwork == Network::Actor && !changes.contains("share"))
    {
        for (EditorNode& critic : critic_.nodes)
        {
            auto const share = critic.parameters.find("share");
            if (share != critic.parameters.end() && share->is_string() && share->get<std::string>() == ownerName)
                apply(critic);
        }
    }
    auto const keys = node.parameters.find("keys");
    bool const keysPort = keys != node.parameters.end() && keys->is_boolean() && keys->get<bool>();
    if (node.type == schema::BlockTypeName(schema::BlockType::MaskedAttention) && !keysPort)
    {
        DropWire(Mutable(ownerNetwork), ownerName, "keys");
    }
}

void GraphDocument::SetTeamCritic(nlohmann::ordered_json const& changes)
{
    if (!changes.is_null() && !changes.is_object())
    {
        throw std::invalid_argument("PPOKit editor: the changes of the team critic must be an object");
    }
    Json section = teamCritic_.is_object() && !changes.is_null() ? teamCritic_ : Json();
    for (auto const& [key, value] : changes.items())
    {
        if (!value.is_null()) section[key] = value;
        else if (section.is_object()) section.erase(key);
    }
    section = InReadingOrder(section);
    if (section == teamCritic_)
    {
        return;
    }
    Record();
    teamCritic_ = std::move(section);
}

std::vector<schema::TeamCriticBlock> GraphDocument::TeamCriticBlocks(schema::TaskSchema const& task) const
{
    return schema::TeamCriticBlocks(GraphJson(), "network.json", task,
        directory_.empty() ? std::filesystem::current_path() : directory_);
}

void GraphDocument::Connect(Network network, std::string const& source, std::string const& target,
    std::string const& port)
{
    RequireNode(network, source);
    RequireNode(network, target);
    Record();
    NetworkDocument& document = Mutable(network);
    DropWire(document, target, port);
    document.edges.push_back({source, target, port});
}

void GraphDocument::Disconnect(Network network, std::string const& target, std::string const& port)
{
    NetworkDocument const& current = At(network);
    bool const wired = std::any_of(current.edges.begin(), current.edges.end(),
        [&](EditorEdge const& edge) { return IsWireTo(edge, target, port); });
    if (!wired)
    {
        return;
    }
    Record();
    DropWire(Mutable(network), target, port);
}

std::string GraphDocument::NextNumberedPort(Network network, std::string const& target) const
{
    NetworkDocument const& document = At(network);
    for (std::size_t index = 1;; ++index)
    {
        std::string const port = "in" + std::to_string(index);
        bool const used = std::any_of(document.edges.begin(), document.edges.end(),
            [&](EditorEdge const& edge) { return IsWireTo(edge, target, port); });
        if (!used)
        {
            return port;
        }
    }
}

void GraphDocument::MoveNode(Network network, std::string const& name, Position position)
{
    RequireNode(network, name).position = position;
}

void GraphDocument::BeginMove()
{
    moveStart_ = Current();
}

void GraphDocument::EndMove()
{
    if (!moveStart_)
    {
        return;
    }
    Snapshot start = std::move(*moveStart_);
    moveStart_.reset();
    GraphDocument before;
    before.Restore(start);
    if (before.LayoutJson() != LayoutJson())
    {
        PushUndo(std::move(start));
    }
}

void GraphDocument::Undo()
{
    if (undo_.empty())
    {
        return;
    }
    redo_.push_back(Current());
    Restore(undo_.back());
    undo_.pop_back();
}

void GraphDocument::Redo()
{
    if (redo_.empty())
    {
        return;
    }
    undo_.push_back(Current());
    Restore(redo_.back());
    redo_.pop_back();
}

void RequireTeamCritic(schema::BlockGraphSchema const& graphs, schema::TaskSchema const& task)
{
    if (task.maximumAgents > 1 && !graphs.teamCritic)
    {
        if (!task.critic)
        {
            throw schema::SchemaError("task.json", "critic",
                "missing: the critic of a team needs an input of its own, a \"critic\" in this file");
        }
        throw schema::SchemaError("network.json", "team_critic",
            "missing: choose what the critic of a team sees (Critic, then Team critic)");
    }
}

Validation GraphDocument::Validate(schema::TaskSchema const& task) const
{
    Validation validation;
    try
    {
        std::filesystem::path const directory = directory_.empty() ? std::filesystem::current_path() : directory_;
        schema::BlockGraphSchema const graphs = schema::ParseBlockGraph(GraphJson(), "network.json", task, directory);
        if (teamCriticRequired_) RequireTeamCritic(graphs, task);
        validation.valid = true;
        validation.actorShapes = Shapes(graphs.actor);
        validation.criticShapes = Shapes(graphs.critic);
        validation.actorLayouts = Layouts(graphs.actor);
        validation.criticLayouts = Layouts(graphs.critic);
    }
    catch (schema::SchemaError const& error)
    {
        validation.message = error.what();
        validation.detail = error.Detail().empty() ? error.what() : error.Detail();
        Locate(error.Path(), validation);
    }
    return validation;
}

void GraphDocument::Record()
{
    if (groupStart_)
    {
        return;
    }
    PushUndo(Current());
}

void GraphDocument::BeginGroup()
{
    if (groupStart_)
    {
        throw std::logic_error("PPOKit editor: groups of operations do not nest");
    }
    groupStart_ = Current();
}

void GraphDocument::EndGroup()
{
    Snapshot start = std::move(*groupStart_);
    groupStart_.reset();
    GraphDocument before;
    before.Restore(start);
    if (before.GraphJson() != GraphJson() || before.LayoutJson() != LayoutJson())
    {
        PushUndo(std::move(start));
    }
}

void GraphDocument::CancelGroup()
{
    Snapshot const start = std::move(*groupStart_);
    groupStart_.reset();
    Restore(start);
}

void GraphDocument::PushUndo(Snapshot snapshot)
{
    undo_.push_back(std::move(snapshot));
    if (undo_.size() > UndoDepth)
    {
        undo_.erase(undo_.begin());
    }
    redo_.clear();
}

GraphDocument::Snapshot GraphDocument::Current() const
{
    return {actor_, critic_, observers_, components_, teamCritic_};
}

void GraphDocument::Restore(Snapshot const& snapshot)
{
    actor_ = snapshot.actor;
    critic_ = snapshot.critic;
    observers_ = snapshot.observers;
    components_ = snapshot.components;
    teamCritic_ = snapshot.teamCritic;
}

std::string ComponentType(component::ComponentRef const& component)
{
    return "component:" + component.Id();
}

std::vector<ComponentLibrary> GraphDocument::ComponentLibraries() const
{
    std::filesystem::path const directory = directory_.empty() ? std::filesystem::current_path() : directory_;
    std::vector<ComponentLibrary> libraries;
    for (std::string const& reference : components_)
    {
        ComponentLibrary entry;
        entry.reference = reference;
        try
        {
            auto const library = component::Library::Open(reference, directory);
            for (std::size_t index = 0; index < library->Count(); ++index)
            {
                entry.components.push_back(library->At(index));
            }
        }
        catch (std::exception const& error)
        {
            entry.error = error.what();
        }
        libraries.push_back(std::move(entry));
    }
    return libraries;
}

void GraphDocument::AddComponentLibrary(std::string const& reference)
{
    if (reference.empty() || std::find(components_.begin(), components_.end(), reference) != components_.end())
    {
        return;
    }
    Record();
    components_.push_back(reference);
}

void GraphDocument::RemoveComponentLibrary(std::string const& reference)
{
    auto const found = std::find(components_.begin(), components_.end(), reference);
    if (found == components_.end())
    {
        return;
    }
    Record();
    components_.erase(found);
}

std::string GraphDocument::AddComponentNode(Network network, component::ComponentRef const& component,
    Position position)
{
    Record();
    NetworkDocument& target = Mutable(network);
    EditorNode node;
    node.name = FreeName(target, component.manifest->name);
    node.type = ComponentType(component);
    node.parameters = Json::object();
    node.position = position;
    target.nodes.push_back(node);
    return node.name;
}

namespace
{

/**
 * @brief Estimates the drawn height of a node from its wired inputs.
 * @param network Network holding the node.
 * @param name Node name.
 * @return Height in canvas units at 100 % zoom, with one free input row as the editor draws it.
 */
float EstimatedNodeHeight(NetworkDocument const& network, std::string const& name)
{
    std::size_t inputs = 0;
    for (EditorEdge const& edge : network.edges)
    {
        if (edge.target == name)
        {
            ++inputs;
        }
    }
    return NodeBaseHeight + PortHeight * static_cast<float>(inputs + 1);
}

} // namespace

/** @brief Places nodes without a saved position: one column per depth, stacked in file order without overlap. */
void GraphDocument::PlaceUnpositioned(Network network, std::vector<bool> const& positioned)
{
    NetworkDocument& target = Mutable(network);
    std::map<std::string, std::size_t> const depth = Depths(target);
    std::map<std::size_t, float> columnBottom;
    for (std::size_t index = 0; index < target.nodes.size(); ++index)
    {
        if (positioned[index])
        {
            continue;
        }
        EditorNode& node = target.nodes[index];
        std::size_t const column = depth.at(node.name);
        float& bottom = columnBottom[column];
        node.position = {ColumnSpacing * static_cast<float>(column), bottom};
        bottom += EstimatedNodeHeight(target, node.name) + RowGap;
    }
}

} // namespace ppokit::editor
