// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/editor/graph_document.cpp
 * @brief Editable block graph: lenient reading, operations with undo, live validation.
 */
#include "ppokit/editor/graph_document.hpp"

#include "ppokit/compute/frozen_policy.hpp"
#include "ppokit/compute/project_task.hpp"
#include "ppokit/editor/observation_graph.hpp"

#include <algorithm>
#include <cctype>
#include <set>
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
/** @brief The same in the observation, whose blocks show their constants. */
constexpr float ObservationColumn = 270.F;
constexpr float ObservationBase = 110.F;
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

/** @brief `base` when no node has this name yet, otherwise "<base>_2", "<base>_3"... */
std::string OwnName(NetworkDocument const& network, std::string const& base)
{
    std::string name = base;
    for (std::size_t index = 2; HasNode(network, name); ++index) name = base + "_" + std::to_string(index);
    return name;
}

/** @brief The names of the values the game writes, by group; the features of a set are not values of their own. */
std::map<std::string, std::vector<std::string>> ValuesOf(schema::TaskSchema const& game)
{
    std::map<std::string, std::vector<std::string>> values;
    for (schema::ObservationGroup const& group : game.observation.groups)
        if (!group.isSet) values.emplace(group.name, group.featureNames);
    return values;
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

/**
 * @brief The same for compute.json, where "observation.groups.flight.fields.speed" is a port of the node of a group,
 *        "rewards.channels.near.from" the port of a reward and "actions.commands.push" the one of an action.
 */
void LocateInCompute(std::string const& path, GraphDocument const& document, Validation& validation)
{
    std::vector<std::string> parts;
    std::stringstream stream(path);
    for (std::string part; std::getline(stream, part, '.');) parts.push_back(part);
    std::string const zone = parts.empty() ? std::string() : parts.front();
    Network const network = zone == "rewards" ? Network::Rewards : zone == "actions" ? Network::Actions : Network::Observation;
    validation.network = network;
    NetworkDocument const& drawing = document.At(network);
    if (parts.size() < 2 || zone != NetworkName(network)) return;
    if (parts[1].rfind("edges[", 0) == 0)
    {
        // The wires of the groups, of the rewards and of the actions are written with them, not among the edges.
        std::size_t left = std::stoul(parts[1].substr(6));
        for (std::size_t edge = 0; edge < drawing.edges.size(); ++edge)
        {
            if (drawing.edges[edge].target.find('.') != std::string::npos || left-- != 0) continue;
            validation.edge = edge;
            return;
        }
        return;
    }
    if (parts.size() < 3) return;
    bool const group = parts[1] == "groups";
    bool const channel = parts[1] == "channels";
    bool const command = parts[1] == "commands";
    validation.node = group ? GroupNode(parts[2]) : channel ? RewardNode(parts[2]) : command ? CommandNode(parts[2]) : parts[2];
    std::size_t const field = group ? 4 : 3;
    if (parts.size() > field) validation.field = parts[field].substr(0, parts[field].find('['));
    if (channel && validation.field == "from") validation.field = PointsPort;
    if (command) validation.field = CommandPort;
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
    case Network::Observation:
        return "observation";
    case Network::Rewards:
        return "rewards";
    case Network::Actions:
        return "actions";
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

    Json const layout = layoutText.empty() ? Json::object() : ReadJson(layoutText, "graph layout");
    for (Network const network : AllNetworks) document.Place(network, layout);
    return document;
}

void GraphDocument::Place(Network network, nlohmann::ordered_json const& layout)
{
    NetworkDocument& target = Mutable(network);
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
    PlaceUnpositioned(network, positioned);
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
    // The layout file of a project that computes nothing stays as it was.
    auto const place = [&root, this](Network network) {
        Json positions = Json::object();
        for (EditorNode const& node : At(network).nodes) positions[node.name] = Json::array({node.position.x, node.position.y});
        root[NetworkName(network)] = std::move(positions);
    };
    if (!ObservationJson(false).empty()) place(Network::Observation);
    if (ChangesRewards(rewards_)) place(Network::Rewards);
    if (ChangesActions(actions_)) place(Network::Actions);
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
    case Network::Observation:
        return observation_;
    case Network::Rewards:
        return rewards_;
    case Network::Actions:
        return actions_;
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
    case Network::Observation:
        return observation_;
    case Network::Rewards:
        return rewards_;
    case Network::Actions:
        return actions_;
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
    EditorNode const& removed = RequireNode(network, name);
    if (removed.type == GameGroupType && network == Network::Observation)
        throw std::invalid_argument("The game writes " + GroupName(name) + ": leave it out of the inputs of the networks instead");
    if (network == Network::Observation && OwnedByGame(removed))
        throw std::invalid_argument("The game writes " + GroupName(name) + " too: its settings give it back to the game");
    if (network == Network::Rewards && removed.type == GameRewardType)
        throw std::invalid_argument("The game gives the reward " + GroupName(name) + ": a weight of 0 silences it");
    if (network == Network::Rewards && OwnedByGame(removed))
        throw std::invalid_argument("The game gives the reward " + GroupName(name) + " too: its settings leave it to the game");
    if (IsCommand(removed))
        throw std::invalid_argument("The game receives " + GroupName(name) + ": its settings send it as the policy decides it");
    bool const reward = IsReward(removed);
    Record();
    NetworkDocument& target = Mutable(network);
    target.nodes.erase(std::remove_if(target.nodes.begin(), target.nodes.end(),
                           [&name](EditorNode const& node) { return node.name == name; }),
        target.nodes.end());
    target.edges.erase(std::remove_if(target.edges.begin(), target.edges.end(),
                           [&name](EditorEdge const& edge) { return edge.source == name || edge.target == name; }),
        target.edges.end());
    // The game may give a reward of this name.
    if (reward) FollowRewardsAndActions();
}

void GraphDocument::RenameNode(Network network, std::string const& name, std::string const& written)
{
    EditorNode const& renamed = RequireNode(network, name);
    bool const group = network == Network::Observation && IsGroup(renamed);
    bool const reward = network == Network::Rewards && IsReward(renamed);
    if (IsCommand(renamed)) throw std::invalid_argument("The game names the action " + GroupName(name) + " in task.json");
    if ((group || reward) && OwnedByGame(renamed))
        throw std::invalid_argument("The game names the " + std::string(group ? "group " : "reward ") + GroupName(name) + " in task.json");
    std::string const newName = NodeCalled(renamed, written);
    if (!IsIdentifier(written))
    {
        throw std::invalid_argument("PPOKit editor: '" + written + "' is not an identifier (letters, digits, '_')");
    }
    if (reward && newName != name && HasNode(rewards_, newName))
        throw std::invalid_argument("A reward is already named '" + written + "'");
    if (newName != name && HasNode(At(network), newName))
    {
        throw std::invalid_argument("PPOKit editor: a node is already named '" + newName + "'");
    }
    Record();
    NetworkDocument& target = Mutable(network);
    RequireNode(network, name).name = newName;
    // The game wrote this group once and does not any more: under its new name it replaces nothing.
    if (group) RequireNode(network, newName).parameters["replaces"] = false;
    if (reward) RequireNode(network, newName).parameters.erase("replaces");
    for (EditorEdge& edge : target.edges)
    {
        edge.source = edge.source == name ? newName : edge.source;
        edge.target = edge.target == name ? newName : edge.target;
    }
    if (reward) FollowRewardsAndActions();
    if (group)
    {
        // The networks read the group by the name of its node.
        for (Network const reader : AllNetworks)
            for (EditorNode& node : Mutable(reader).nodes)
                if (node.parameters.contains("from") && node.parameters.at("from") == name) node.parameters["from"] = newName;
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
    EditorNode const& reader = RequireNode(network, target);
    if (network == Network::Observation && IsGroup(reader))
    {
        // Said before anything changes.
        auto const values = ObservationValues(observation_, observationInputs_);
        std::vector<std::string> const fields = FieldsOf(reader);
        auto const place = std::find(fields.begin(), fields.end(), port);
        std::size_t given = values.count(source) != 0 ? values.at(source).size() : 1;
        std::size_t left = static_cast<std::size_t>(fields.end() - place);
        if (std::optional<std::string> const presence = PresenceOf(target); presence && place != fields.end())
        {
            // The presence takes no column of a set, and is no place for one.
            if (port == *presence) given = 1;
            else if (std::find(place, fields.end(), *presence) != fields.end()) --left;
        }
        if (place != fields.end() && given > left)
            throw std::invalid_argument("'" + source + "' gives " + std::to_string(given) + " values and "
                + std::to_string(left) + (left == 1 ? " is" : " are") + " left from '" + port + "' on: choose them with a Select");
    }
    if (IsReward(reader) || IsCommand(reader))
    {
        auto const values = ObservationValues(At(network), InputsOf(network));
        std::size_t const given = values.count(source) != 0 ? values.at(source).size() : 1;
        if (ObservationSets(At(network), InputsOf(network)).count(source) != 0)
            throw std::invalid_argument("'" + source + "' gives a value for each entity and " + (IsReward(reader) ? "a reward" : "an action")
                + " is one number: gather them first, with a block of the family Sets");
        if (given > 1)
            throw std::invalid_argument("'" + source + "' gives " + std::to_string(given) + " values and " + (IsReward(reader) ? "a reward" : "an action") + " is one number: choose it with a Select");
    }
    Record();
    if (network == Network::Observation)
    {
        ConnectObservation(source, target, port);
        return;
    }
    // A wire takes the place of a constant.
    if (IsComputation(network) && !IsGroup(reader)) RequireNode(network, target).parameters.erase(port);
    NetworkDocument& document = Mutable(network);
    DropWire(document, target, port);
    document.edges.push_back({source, target, port});
}

void GraphDocument::ConnectObservation(std::string const& source, std::string const& target, std::string const& port)
{
    EditorNode& node = RequireNode(Network::Observation, target);
    if (!IsGroup(node))
    {
        // A policy may have an input group named "model", "inputs", "every", etc.
        if (node.type != schema::ComputeTypeName(schema::ComputeType::Policy)) node.parameters.erase(port);
        DropWire(observation_, target, port);
        observation_.edges.push_back({source, target, port});
        return;
    }
    auto const values = ObservationValues(observation_, observationInputs_);
    auto const given = values.find(source);
    std::vector<std::string> const names = given != values.end() ? given->second : std::vector<std::string>{source};
    std::vector<std::string> fields = FieldsOf(node);
    if (ObservationSets(observation_, observationInputs_).count(source) != 0)
    {
        ConnectSet(source, node, port, names);
        return;
    }
    std::size_t first = static_cast<std::size_t>(std::find(fields.begin(), fields.end(), port) - fields.begin());
    if (first == fields.size())
    {
        std::set<std::string> taken = ValuesBeside(target);
        taken.insert(fields.begin(), fields.end());
        for (std::size_t value = 0; value < names.size(); ++value)
        {
            std::string base = !names[value].empty() ? names[value] : names.size() == 1 ? source : source + "_" + std::to_string(value);
            // A value is known by its name alone: x of the group "star" is star_x when another group has an x.
            if (taken.count(base) != 0 && std::find(fields.begin(), fields.end(), base) == fields.end()) base = GroupName(target) + "_" + base;
            std::string name = base;
            for (std::size_t index = 2; !taken.insert(name).second; ++index) name = base + "_" + std::to_string(index);
            fields.push_back(std::move(name));
        }
        node.parameters["fields"] = fields;
    }
    for (std::size_t value = 0; value < names.size(); ++value)
    {
        std::string const& field = fields[first + value];
        DropWire(observation_, target, field);
        EditorEdge edge{source, target, field, std::nullopt};
        if (names.size() > 1) edge.value = value;
        observation_.edges.push_back(std::move(edge));
    }
}

std::optional<std::string> GraphDocument::PresenceOf(std::string const& group) const
{
    // Where the game writes the set, task.json says it; in a new group, a wire does.
    auto const& groups = game_.observation.groups;
    auto const written = std::find_if(groups.begin(), groups.end(),
        [&group](schema::ObservationGroup const& candidate) { return GroupNode(candidate.name) == group; });
    if (written != groups.end())
        return written->maskFeature && *written->maskFeature < written->featureNames.size()
            ? std::optional(written->featureNames[*written->maskFeature]) : std::nullopt;
    for (EditorEdge const& edge : observation_.edges)
        if (edge.target == group && edge.column == PresentColumn) return edge.port;
    return std::nullopt;
}

void GraphDocument::ConnectSet(std::string const& source, EditorNode& group, std::string const& port, std::vector<std::string> const& columns)
{
    std::vector<std::string> fields = FieldsOf(group);
    std::optional<std::string> const presence = PresenceOf(group.name);
    auto const wire = [&](std::string const& field, std::string const& column) {
        DropWire(observation_, group.name, field);
        observation_.edges.push_back({source, group.name, field, std::nullopt, column});
    };
    // A value alone is read by the name of its block.
    auto const columnOf = [&columns](std::size_t value) { return columns.size() == 1 ? std::string() : columns[value]; };
    if (presence && port == *presence) return wire(port, PresentColumn);
    auto place = std::find(fields.begin(), fields.end(), port);
    if (place != fields.end())
    {
        for (std::size_t value = 0; value < columns.size() && place != fields.end(); ++place)
            if (!presence || *place != *presence) wire(*place, columnOf(value++));
        return;
    }
    auto const add = [&fields](std::string const& base) {
        std::string name = base;
        for (std::size_t index = 2; std::find(fields.begin(), fields.end(), name) != fields.end(); ++index) name = base + "_" + std::to_string(index);
        fields.push_back(name);
        return name;
    };
    // A block that says who is there gives the presence, and nothing else.
    bool const says = RequireNode(Network::Observation, source).type == schema::ComputeTypeName(schema::ComputeType::SetPresent);
    if (says && presence) return wire(*presence, PresentColumn);
    for (std::size_t value = 0; !says && value < columns.size(); ++value) wire(add(columns[value]), columnOf(value));
    // The networks must know which places are empty.
    if (!presence) wire(add(PresentColumn), PresentColumn);
    group.parameters["fields"] = fields;
}

void GraphDocument::ChooseColumn(std::string const& name, std::string const& field, std::string const& column)
{
    auto const wire = std::find_if(observation_.edges.begin(), observation_.edges.end(),
        [&](EditorEdge const& edge) { return IsWireTo(edge, name, field); });
    if (wire == observation_.edges.end()) throw std::invalid_argument("'" + field + "' reads nothing");
    Record();
    wire->value.reset();
    wire->column = column;
}

std::set<std::string> GraphDocument::ValuesBeside(std::string const& group) const
{
    std::set<std::string> values;
    for (EditorNode const& node : observation_.nodes)
    {
        if (!IsGroup(node) || node.name == group) continue;
        auto const written = gameValues_.find(GroupName(node.name));
        if (node.type == ComputedGroupType)
            for (std::string const& field : FieldsOf(node)) values.insert(field);
        else if (written != gameValues_.end())
            values.insert(written->second.begin(), written->second.end());
    }
    return values;
}

void GraphDocument::InsertOnWire(Network network, std::size_t edge, std::string const& node, std::string const& port)
{
    EditorEdge const joined = At(network).edges.at(edge);
    if ((network == Network::Rewards || network == Network::Actions) && joined.value)
    {
        // The reward, or the action, goes on reading the same value of the vector, unless the block gives one number out of it.
        Connect(network, joined.source, node, port);
        auto const values = ObservationValues(At(network), InputsOf(network));
        auto const given = values.find(node);
        for (EditorEdge& wire : Mutable(network).edges)
        {
            if (!IsWireTo(wire, joined.target, joined.port)) continue;
            wire.source = node;
            if (given != values.end() && given->second.size() == 1) wire.value.reset();
        }
        return;
    }
    if (network != Network::Observation || !IsGroup(RequireNode(network, joined.target)))
    {
        Connect(network, joined.source, node, port);
        Connect(network, node, joined.target, joined.port);
        return;
    }
    Connect(network, joined.source, node, port);
    for (EditorEdge& wire : observation_.edges)
    {
        // The values of one vector pass together; two wires of a single value are two gestures.
        bool const several = (joined.value && wire.value) || (!joined.column.empty() && !wire.column.empty());
        bool const together = several && wire.source == joined.source && wire.target == joined.target;
        if (together || (wire.target == joined.target && wire.port == joined.port)) wire.source = node;
    }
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
    if (Holding(start).LayoutJson() != LayoutJson())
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

Validation GraphDocument::Validate(schema::TaskSchema const& game) const
{
    Validation validation;
    if (HasObservation())
    {
        validation.observationValues = ObservationValues(observation_, observationInputs_);
        validation.rewardValues = ObservationValues(rewards_, rewardInputs_);
        validation.actionValues = ObservationValues(actions_, actionInputs_);
        validation.observationSets = ObservationSets(observation_, observationInputs_);
        validation.rewardSets = ObservationSets(rewards_, rewardInputs_);
        validation.actionSets = ObservationSets(actions_, actionInputs_);
        std::string const computed = ObservationJson();
        try
        {
            if (!computed.empty())
            {
                auto const parsed = schema::ParseCompute(computed, "compute.json", game);
                compute::VerifyPolicies(directory_, parsed);
                validation.computedTask = compute::EffectiveTask(taskText_, "compute.json", parsed);
            }
        }
        catch (schema::SchemaError const& error)
        {
            // The networks read what is computed: they are judged once it is.
            validation.message = error.what();
            validation.detail = error.Detail().empty() ? error.what() : error.Detail();
            LocateInCompute(error.Path(), *this, validation);
            return validation;
        }
        if (computed.empty() && game.rewards.empty())
        {
            validation.message = "The game gives no reward: compute one in Rewards.";
            validation.network = Network::Rewards;
            return validation;
        }
    }
    schema::TaskSchema const& task = validation.computedTask ? *validation.computedTask : game;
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

namespace {

std::vector<std::string> GroupsOf(schema::TaskSchema const& game)
{
    std::vector<std::string> groups;
    for (schema::ObservationGroup const& group : game.observation.groups) groups.push_back(group.name);
    return groups;
}

std::vector<std::string> RewardsOf(schema::TaskSchema const& game)
{
    std::vector<std::string> rewards;
    for (schema::RewardChannel const& reward : game.rewards) rewards.push_back(reward.name);
    return rewards;
}

/** @brief The actions that can be computed: a choice cannot. */
std::vector<std::string> ContinuousActionsOf(schema::TaskSchema const& game)
{
    std::vector<std::string> actions;
    for (schema::ActionGroup const& group : game.actions)
        if (group.head == schema::ActionHead::Gaussian) actions.insert(actions.end(), group.componentNames.begin(), group.componentNames.end());
    return actions;
}

/** @brief Signals under their own name: one that says no moment is read at the present state. */
schema::SignalCatalog WithoutSignalPrefix(schema::SignalCatalog catalog)
{
    constexpr std::string_view Prefix = "signal.";
    for (schema::SignalSpec& signal : catalog.signals)
        if (signal.name.rfind(Prefix, 0) == 0) signal.name.erase(0, Prefix.size());
    return catalog;
}

} // namespace

void GraphDocument::OpenObservation(std::string taskText, schema::TaskSchema const& game, std::string_view computeText,
    std::string_view layoutText)
{
    gameGroups_ = GroupsOf(game);
    gameValues_ = ValuesOf(game);
    gameRewards_ = RewardsOf(game);
    gameActions_ = ContinuousActionsOf(game);
    game_ = game;
    observation_ = ReadObservation(computeText, gameGroups_);
    rewards_ = ReadRewards(computeText, gameRewards_);
    actions_ = ReadActions(computeText, gameActions_);
    taskText_ = std::move(taskText);
    computeFile_ = !computeText.empty();
    if (computeFile_)
    {
        Json const root = ReadJson(computeText, "compute.json");
        if (root.contains("signals")) SetSignals(root.at("signals").dump());
        writtenSignals_ = signals_;
    }
    FindInputs();
    Json const layout = layoutText.empty() ? Json::object() : ReadJson(layoutText, "graph layout");
    Place(Network::Observation, layout);
    Place(Network::Rewards, layout);
    Place(Network::Actions, layout);
}

void GraphDocument::FollowTask(std::string taskText, schema::TaskSchema const& game)
{
    taskText_ = std::move(taskText);
    std::vector<std::string> const former = std::exchange(gameGroups_, GroupsOf(game));
    gameValues_ = ValuesOf(game);
    gameRewards_ = RewardsOf(game);
    gameActions_ = ContinuousActionsOf(game);
    game_ = game;
    FindInputs();
    FollowGroups(former);
    FollowRewardsAndActions();
}

void GraphDocument::FindInputs()
{
    observationInputs_ = WithoutSignalPrefix(schema::ObservationCatalog(signals_, game_));
    rewardInputs_ = schema::RewardCatalog(signals_, game_);
    actionInputs_ = WithoutSignalPrefix(schema::ActionCatalog(signals_, game_));
}

void GraphDocument::FollowRewardsAndActions()
{
    auto const follow = [this](Network network, auto const& change) {
        NetworkDocument& drawing = Mutable(network);
        std::set<std::string> names;
        for (EditorNode const& node : drawing.nodes) names.insert(node.name);
        change(drawing);
        std::vector<bool> positioned;
        for (EditorNode const& node : drawing.nodes) positioned.push_back(names.count(node.name) != 0);
        if (std::find(positioned.begin(), positioned.end(), false) != positioned.end()) PlaceUnpositioned(network, positioned);
    };
    follow(Network::Rewards, [this](NetworkDocument& drawing) { FollowRewards(drawing, gameRewards_); });
    follow(Network::Actions, [this](NetworkDocument& drawing) { FollowActions(drawing, gameActions_); });
}

void GraphDocument::FollowGroups(std::vector<std::string> const& former)
{
    if (former == gameGroups_) return;
    // Nothing was computed: the observation is the one of the game, in its new order too.
    if (!ChangesObservation(observation_, former)) observation_.nodes.clear();
    std::size_t const before = observation_.nodes.size();
    FollowGame(observation_, gameGroups_);
    if (observation_.nodes.size() != before)
    {
        std::vector<bool> positioned(observation_.nodes.size(), true);
        std::fill(positioned.begin() + static_cast<std::ptrdiff_t>(std::min(before, positioned.size())), positioned.end(), false);
        PlaceUnpositioned(Network::Observation, positioned);
    }
}

std::string GraphDocument::ObservationJson(bool withSignals) const
{
    bool const rewards = ChangesRewards(rewards_);
    bool const actions = ChangesActions(actions_);
    if (!HasObservation() || (!computeFile_ && !rewards && !actions && !ChangesObservation(observation_, gameGroups_))) return {};
    Json root = WriteObservation(observation_, withSignals ? signalText_ : Json());
    if (rewards) root["rewards"] = WriteRewards(rewards_);
    if (actions) root["actions"] = WriteActions(actions_);
    return root.dump(2) + "\n";
}

void GraphDocument::SetSignals(std::string const& description)
{
    signals_ = schema::ParseSignalCatalog(description, "the signals of the game");
    signalText_ = Json::parse(description);
    FindInputs();
}

bool GraphDocument::OffersRewards() const
{
    return HasObservation() && (!signals_.signals.empty() || ChangesRewards(rewards_));
}

bool GraphDocument::OffersActions() const
{
    return HasObservation() && (!gameActions_.empty() || ChangesActions(actions_));
}

std::string GraphDocument::ComputationRefusal() const
{
    return signals_.signals.empty() ? "The game describes no signals to compute from." : std::string();
}

void GraphDocument::KeepObservationFile()
{
    computeFile_ = true;
    writtenSignals_ = signals_;
}

bool GraphDocument::SignalsChanged() const
{
    if (!computeFile_) return false;
    auto const changed = [this](EditorNode const& node) {
        auto const read = node.parameters.find("from");
        std::string const from = read != node.parameters.end() && read->is_string() ? read->get<std::string>() : std::string();
        std::size_t const dot = from.find('.');
        std::string const kind = from.substr(0, dot);
        if (dot == std::string::npos || (kind != "signal" && kind != "before" && kind != "after")) return false;
        schema::SignalSpec const* const now = signals_.Find(from.substr(dot + 1));
        schema::SignalSpec const* const written = writtenSignals_.Find(from.substr(dot + 1));
        return now != nullptr && written != nullptr && !now->SameAs(*written);
    };
    return std::any_of(observation_.nodes.begin(), observation_.nodes.end(), changed)
        || std::any_of(rewards_.nodes.begin(), rewards_.nodes.end(), changed)
        || std::any_of(actions_.nodes.begin(), actions_.nodes.end(), changed);
}

bool GraphDocument::OwnedByGame(EditorNode const& node) const
{
    if (IsCommand(node)) return true;
    if (IsReward(node))
        return node.type == GameRewardType
            || (Replaces(node) && std::find(gameRewards_.begin(), gameRewards_.end(), GroupName(node.name)) != gameRewards_.end());
    return node.type == GameGroupType
        || (Replaces(node) && std::find(gameGroups_.begin(), gameGroups_.end(), GroupName(node.name)) != gameGroups_.end());
}

std::string GraphDocument::InputSource(std::string const& signal, Network network) const
{
    bool const said = network == Network::Rewards || (signals_.Find(signal) == nullptr && signal.find('.') != std::string::npos);
    return said ? signal : "signal." + signal;
}

std::string GraphDocument::AddSignal(std::string const& signal, Position position, Network network)
{
    Record();
    NetworkDocument& drawing = Mutable(network);
    // Outside the rewards, a signal of the game has its own name, which may hold dots: "flight.speed".
    bool const ofTheGame = network != Network::Rewards && signals_.Find(signal) != nullptr;
    std::size_t const dot = ofTheGame ? std::string::npos : signal.find('.');
    std::string const moment = dot == std::string::npos ? std::string() : signal.substr(0, dot);
    // The step before, beside the value of now, which has the name.
    bool const former = moment == "before" || moment == "previous";
    EditorNode node;
    std::string name = signal.substr(dot == std::string::npos ? 0 : dot + 1) + (former ? "_before" : "");
    std::replace(name.begin(), name.end(), '.', '_');
    node.name = OwnName(drawing, name);
    node.type = schema::ComputeTypeName(schema::ComputeType::Input);
    node.parameters["from"] = InputSource(signal, network);
    node.position = position;
    drawing.nodes.push_back(node);
    return node.name;
}

std::string GraphDocument::AddComputation(schema::ComputeType type, Position position, Network network)
{
    Record();
    NetworkDocument& drawing = Mutable(network);
    EditorNode node;
    node.type = schema::ComputeTypeName(type);
    node.name = FreeName(drawing, node.type);
    if (ComputeInfo const* const info = FindComputation(node.type)) node.parameters = info->defaults;
    node.position = position;
    drawing.nodes.push_back(node);
    return node.name;
}

std::string GraphDocument::AddReward(Position position)
{
    if (std::string const refusal = ComputationRefusal(); !refusal.empty()) throw std::invalid_argument(refusal);
    Record();
    EditorNode node;
    node.name = FreeName(rewards_, RewardNode("reward"));
    node.type = ComputedRewardType;
    node.parameters["weight"] = 1.0;
    node.position = position;
    rewards_.nodes.push_back(node);
    return node.name;
}

void GraphDocument::ComputeReward(std::string const& name, bool computed)
{
    EditorNode const& reward = RequireNode(Network::Rewards, name);
    if (!IsReward(reward) || std::find(gameRewards_.begin(), gameRewards_.end(), GroupName(name)) == gameRewards_.end())
        throw std::invalid_argument("The game gives no reward " + GroupName(name));
    if (computed == (reward.type == ComputedRewardType)) return;
    if (std::string const refusal = ComputationRefusal(); computed && !refusal.empty()) throw std::invalid_argument(refusal);
    Record();
    EditorNode& node = RequireNode(Network::Rewards, name);
    node.type = computed ? ComputedRewardType : GameRewardType;
    node.parameters = Json::object();
    if (computed) node.parameters["replaces"] = true;
    else DropWire(rewards_, name, PointsPort);
}

void GraphDocument::ComputeCommand(std::string const& name, bool computed)
{
    if (!IsCommand(RequireNode(Network::Actions, name))) throw std::invalid_argument("The game receives no action " + GroupName(name));
    if (computed == (RequireNode(Network::Actions, name).type == ComputedCommandType)) return;
    Record();
    RequireNode(Network::Actions, name).type = computed ? ComputedCommandType : GameCommandType;
    if (!computed) DropWire(actions_, name, CommandPort);
}

void GraphDocument::TakeRewardWeight(std::string const& reward, double weight)
{
    auto const take = [&](NetworkDocument& drawing) {
        for (EditorNode& node : drawing.nodes)
            if (node.type == ComputedRewardType && node.name == RewardNode(reward) && !Replaces(node)) node.parameters["weight"] = weight;
    };
    take(rewards_);
    for (Snapshot& snapshot : undo_) take(snapshot.rewards);
    for (Snapshot& snapshot : redo_) take(snapshot.rewards);
}

std::string GraphDocument::AddGroup(Position position)
{
    Record();
    EditorNode node;
    node.name = FreeName(observation_, GroupNode("group"));
    node.type = ComputedGroupType;
    node.parameters = Json{{"replaces", false}, {"fields", Json::array()}};
    node.position = position;
    observation_.nodes.push_back(node);
    return node.name;
}

void GraphDocument::ComputeGroup(std::string const& name, bool computed, schema::TaskSchema const& game)
{
    EditorNode const& group = RequireNode(Network::Observation, name);
    auto const& groups = game.observation.groups;
    auto const written = std::find_if(groups.begin(), groups.end(),
        [&name](schema::ObservationGroup const& candidate) { return GroupNode(candidate.name) == name; });
    if (!IsGroup(group) || written == groups.end()) throw std::invalid_argument("The game does not write " + GroupName(name));
    if (computed == (group.type == ComputedGroupType)) return;
    Record();
    EditorNode& node = RequireNode(Network::Observation, name);
    node.type = computed ? ComputedGroupType : GameGroupType;
    node.parameters = Json::object();
    if (computed)
    {
        Json fields = Json::array();
        for (std::size_t place = 0; place < written->features; ++place)
            fields.push_back(place < written->featureNames.size() ? written->featureNames[place] : "value_" + std::to_string(place));
        node.parameters = Json{{"replaces", true}, {"fields", std::move(fields)}};
        return;
    }
    auto& edges = observation_.edges;
    edges.erase(std::remove_if(edges.begin(), edges.end(), [&name](EditorEdge const& edge) { return edge.target == name; }), edges.end());
}

void GraphDocument::MoveGroup(std::string const& name, bool later)
{
    RequireNode(Network::Observation, name);
    auto& nodes = observation_.nodes;
    std::vector<std::size_t> groups;
    std::size_t place = 0;
    for (std::size_t index = 0; index < nodes.size(); ++index)
    {
        if (!IsGroup(nodes[index])) continue;
        if (nodes[index].name == name) place = groups.size();
        groups.push_back(index);
    }
    if (later ? place + 1 >= groups.size() : place == 0) return;
    Record();
    std::swap(nodes[groups[place]], nodes[groups[later ? place + 1 : place - 1]]);
}

EditorNode& GraphDocument::RequireComputed(std::string const& name)
{
    EditorNode& node = RequireNode(Network::Observation, name);
    if (node.type != ComputedGroupType || Replaces(node))
        throw std::invalid_argument("The game names the values of " + GroupName(name) + " in task.json");
    return node;
}

void GraphDocument::RenameField(std::string const& name, std::string const& field, std::string const& newName)
{
    std::vector<std::string> fields = FieldsOf(RequireComputed(name));
    auto const renamed = std::find(fields.begin(), fields.end(), field);
    if (renamed == fields.end() || newName == field) return;
    if (!IsIdentifier(newName))
        throw std::invalid_argument("'" + newName + "' is not a name: letters, digits and '_', not a digit first");
    if (std::find(fields.begin(), fields.end(), newName) != fields.end())
        throw std::invalid_argument("A value of this group is already named '" + newName + "'");
    if (ValuesBeside(name).count(newName) != 0)
        throw std::invalid_argument("A value of another group is already named '" + newName + "'");
    Record();
    *renamed = newName;
    RequireComputed(name).parameters["fields"] = fields;
    for (EditorEdge& edge : observation_.edges)
        if (edge.target == name && edge.port == field) edge.port = newName;
}

void GraphDocument::RemoveField(std::string const& name, std::string const& field)
{
    std::vector<std::string> fields = FieldsOf(RequireComputed(name));
    auto const removed = std::find(fields.begin(), fields.end(), field);
    if (removed == fields.end()) return;
    Record();
    fields.erase(removed);
    RequireComputed(name).parameters["fields"] = fields;
    DropWire(observation_, name, field);
}

void GraphDocument::MoveField(std::string const& name, std::size_t from, std::size_t to)
{
    std::vector<std::string> fields = FieldsOf(RequireComputed(name));
    if (from == to || from >= fields.size() || to >= fields.size()) return;
    Record();
    std::string const moved = fields[from];
    fields.erase(fields.begin() + static_cast<std::ptrdiff_t>(from));
    fields.insert(fields.begin() + static_cast<std::ptrdiff_t>(to), moved);
    RequireComputed(name).parameters["fields"] = fields;
}

GraphDocument GraphDocument::Holding(Snapshot const& snapshot) const
{
    GraphDocument document;
    document.initialization_ = initialization_;
    document.taskText_ = taskText_;
    document.gameGroups_ = gameGroups_;
    document.gameRewards_ = gameRewards_;
    document.gameActions_ = gameActions_;
    document.Restore(snapshot);
    document.computeFile_ = computeFile_;
    return document;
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
    GraphDocument const before = Holding(start);
    if (before.GraphJson() != GraphJson() || before.LayoutJson() != LayoutJson() || before.ObservationJson(false) != ObservationJson(false))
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
    return {actor_, critic_, observers_, components_, teamCritic_, observation_, gameGroups_, rewards_, actions_};
}

void GraphDocument::Restore(Snapshot const& snapshot)
{
    actor_ = snapshot.actor;
    critic_ = snapshot.critic;
    observers_ = snapshot.observers;
    components_ = snapshot.components;
    teamCritic_ = snapshot.teamCritic;
    observation_ = snapshot.observation;
    rewards_ = snapshot.rewards;
    actions_ = snapshot.actions;
    // task.json may have been read again since: the groups and the rewards are those of the game now.
    FollowGroups(snapshot.gameGroups);
    FollowRewardsAndActions();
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

/**
 * @brief The observation is read from top to bottom, one group (or reward) after the other: each stands on the right of the
 *        blocks it needs first, in the order of its values. Blocks that feed no group come last.
 */
void PlaceByGroup(NetworkDocument& drawing, std::vector<bool> const& positioned, std::map<std::string, std::size_t> const& depth)
{
    std::map<std::string, std::size_t> index;
    std::size_t last = 0;
    std::vector<std::vector<std::string>> bands;
    for (std::size_t node = 0; node < drawing.nodes.size(); ++node)
    {
        std::string const& name = drawing.nodes[node].name;
        index[name] = node;
        last = std::max(last, depth.at(name));
        if (IsGroup(drawing.nodes[node])) bands.push_back(NodesBehind(drawing, name));
    }
    bands.emplace_back();
    for (EditorNode const& node : drawing.nodes) bands.back().push_back(node.name);
    std::set<std::string> placed;
    float top = 0.F;
    for (std::vector<std::string> const& band : bands)
    {
        std::map<std::size_t, float> bottoms;
        for (std::string const& name : band)
        {
            std::size_t const node = index.at(name);
            if (!placed.insert(name).second || positioned[node]) continue;
            EditorNode& block = drawing.nodes[node];
            std::size_t const column = block.type == GameGroupType || block.type == GameRewardType || block.type == GameCommandType ? last : depth.at(name);
            float& bottom = bottoms.emplace(column, top).first->second;
            block.position = {ObservationColumn * static_cast<float>(column), bottom};
            // An input and a group of the game have a line of their own instead of ports.
            std::size_t const lines = std::max<std::size_t>(1, ObservationPorts(drawing, block).size());
            bottom += ObservationBase + PortHeight * static_cast<float>(lines) + RowGap;
        }
        for (auto const& [column, bottom] : bottoms) top = std::max(top, bottom);
    }
}

} // namespace

/** @brief Places nodes without a saved position: one column per depth, stacked in file order without overlap. */
void GraphDocument::PlaceUnpositioned(Network network, std::vector<bool> const& positioned)
{
    NetworkDocument& target = Mutable(network);
    std::map<std::string, std::size_t> const depth = Depths(target);
    if (IsComputation(network))
    {
        PlaceByGroup(target, positioned, depth);
        return;
    }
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
