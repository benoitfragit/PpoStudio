// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/editor/algorithm_readiness.cpp
 * @brief The problems of a project for its algorithm, and their repairs.
 */
#include "ppokit/editor/algorithm_readiness.hpp"

#include "ppokit/editor/task_actions.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <stdexcept>

namespace ppokit::editor {
namespace {

using Json = nlohmann::ordered_json;

/** @brief Blocks whose single input is a vector: a concatenation before them changes only its width. */
constexpr char const* VectorBlocks[] = {"dense", "mlp", "layer_norm"};
/** @brief Vertical and horizontal room a new block takes on the canvas. */
constexpr float BlockRoomBelow = 140.F;
constexpr float BlockRoomRight = 220.F;

std::string Text(EditorNode const& node, char const* key)
{
    auto const found = node.parameters.find(key);
    return found != node.parameters.end() && found->is_string() ? found->get<std::string>() : std::string();
}

bool ReadsAction(EditorNode const& node)
{
    if (node.type != "input") return false;
    std::string const from = Text(node, "from");
    return from == "action" || from.rfind("action.", 0) == 0;
}

EditorNode const* Find(NetworkDocument const& network, std::string const& name)
{
    for (EditorNode const& node : network.nodes)
    {
        if (node.name == name) return &node;
    }
    return nullptr;
}

/** @brief Where the action joins the critic: a concatenation, or the wire a new one is put on. */
struct Join final
{
    std::string concat;
    /** @brief Without a concatenation: the only input, and the block it feeds. */
    std::string source;
    std::string target;
    std::string refusal;
};

Join CriticJoin(NetworkDocument const& critic)
{
    Join join;
    std::vector<EditorNode const*> concats;
    std::vector<EditorNode const*> inputs;
    for (EditorNode const& node : critic.nodes)
    {
        if (node.type == "concat") concats.push_back(&node);
        if (node.type == "input") inputs.push_back(&node);
    }
    if (concats.size() == 1)
    {
        join.concat = concats.front()->name;
        return join;
    }
    if (concats.empty() && inputs.size() == 1)
    {
        std::vector<EditorEdge> fed;
        for (EditorEdge const& edge : critic.edges)
        {
            if (edge.source == inputs.front()->name) fed.push_back(edge);
        }
        if (fed.size() == 1 && fed.front().port.empty())
        {
            EditorNode const* const target = Find(critic, fed.front().target);
            bool const vector = target != nullptr && !target->parameters.contains("share")
                && std::any_of(std::begin(VectorBlocks), std::end(VectorBlocks),
                    [&](char const* type) { return target->type == type; });
            if (vector)
            {
                join.source = inputs.front()->name;
                join.target = target->name;
                return join;
            }
        }
    }
    join.refusal = "By hand, on the Network page: put a Concat block where the critic joins what it reads, and wire "
                   "an Input block reading 'action' into it.";
    return join;
}

} // namespace

bool CriticReadsAction(GraphDocument const& network)
{
    auto const& nodes = network.At(Network::Critic).nodes;
    return std::any_of(nodes.begin(), nodes.end(), ReadsAction);
}

std::string CriticActionRefusal(GraphDocument const& network)
{
    return CriticReadsAction(network) ? std::string() : CriticJoin(network.At(Network::Critic)).refusal;
}

void UseStateLogStd(GraphDocument& network)
{
    std::vector<std::string> heads;
    for (EditorNode const& node : network.At(Network::Actor).nodes)
    {
        if (node.type == "gaussian_head" && Text(node, "log_std") != "state") heads.push_back(node.name);
    }
    network.Grouped([&] {
        for (std::string const& head : heads)
        {
            // The bounds the Network page gives a log-std computed from the state.
            network.SetParameters(Network::Actor, head,
                Json{{"log_std", "state"}, {"log_std_min", -20.0}, {"log_std_max", 2.0}});
        }
    });
}

void AddCriticAction(GraphDocument& network)
{
    if (CriticReadsAction(network)) return;
    Join const join = CriticJoin(network.At(Network::Critic));
    if (!join.refusal.empty()) throw std::runtime_error(join.refusal);
    network.Grouped([&] {
        NetworkDocument const& critic = network.At(Network::Critic);
        if (!join.concat.empty())
        {
            Position below = Find(critic, join.concat)->position;
            below.x -= BlockRoomRight;
            below.y += BlockRoomBelow;
            std::string const input = network.AddNode(Network::Critic, schema::BlockType::Input, below);
            network.SetParameter(Network::Critic, input, "from", "action");
            network.Connect(Network::Critic, input, join.concat,
                network.NextNumberedPort(Network::Critic, join.concat));
            return;
        }
        Position const from = Find(critic, join.source)->position;
        Position const to = Find(critic, join.target)->position;
        // Room for the new block: everything from the target on moves right.
        std::vector<std::pair<std::string, Position>> moved;
        for (EditorNode const& node : critic.nodes)
        {
            if (node.position.x >= to.x) moved.push_back({node.name, {node.position.x + BlockRoomRight, node.position.y}});
        }
        for (auto const& [name, position] : moved) network.MoveNode(Network::Critic, name, position);
        std::string const input =
            network.AddNode(Network::Critic, schema::BlockType::Input, {from.x, from.y + BlockRoomBelow});
        network.SetParameter(Network::Critic, input, "from", "action");
        std::string const concat = network.AddNode(Network::Critic, schema::BlockType::Concat, to);
        network.Connect(Network::Critic, join.source, concat, "in1");
        network.Connect(Network::Critic, input, concat, "in2");
        network.Connect(Network::Critic, concat, join.target, "");
    });
}

void RemoveCriticAction(GraphDocument& network)
{
    network.Grouped([&] {
        std::vector<std::string> inputs;
        for (EditorNode const& node : network.At(Network::Critic).nodes)
        {
            if (ReadsAction(node)) inputs.push_back(node.name);
        }
        for (std::string const& input : inputs)
        {
            std::vector<std::string> fed;
            for (EditorEdge const& edge : network.At(Network::Critic).edges)
            {
                if (edge.source == input) fed.push_back(edge.target);
            }
            network.RemoveNode(Network::Critic, input);
            for (std::string const& target : fed)
            {
                EditorNode const* const node = Find(network.At(Network::Critic), target);
                if (node == nullptr || node->type != "concat") continue;
                std::vector<std::string> sources;
                std::vector<EditorEdge> readers;
                for (EditorEdge const& edge : network.At(Network::Critic).edges)
                {
                    if (edge.target == target) sources.push_back(edge.source);
                    if (edge.source == target) readers.push_back(edge);
                }
                if (sources.size() != 1) continue;
                network.RemoveNode(Network::Critic, target);
                for (EditorEdge const& reader : readers)
                {
                    network.Connect(Network::Critic, sources.front(), reader.target, reader.port);
                }
            }
        }
    });
}

std::vector<ReadinessProblem> LaunchProblems(AlgorithmEntry const* algorithm, NextTraining const& next)
{
    std::vector<ReadinessProblem> problems;
    if (next.curriculum && CopiesATeacher(algorithm))
    {
        problems.push_back({ReadinessFix::CurriculumOff, "A copy learns from recordings, not from the stages of a curriculum.",
            "The stages only change what is played, and nothing is played here.\n\nFix switches the curriculum off. Its stages are "
            "kept: switch it on again on the Curriculum page."});
    }
    std::string const chosen = algorithm == nullptr ? "ppo" : algorithm->name;
    if (!next.continues.empty() && next.continues != chosen)
    {
        std::string former = "PPO";
        for (AlgorithmEntry const& entry : AlgorithmCatalog())
            if (next.continues == entry.name) former = entry.label;
        std::string const label = algorithm == nullptr ? "PPO" : algorithm->label;
        problems.push_back({ReadinessFix::StartFresh, "The agent was trained with " + former + ": " + label + " cannot continue it.",
            "Each algorithm keeps its own notes beside the agent, and cannot read those of another.\n\nStart from scratch makes the "
            "next Train begin a new agent. The former one is archived, not lost. To continue it, choose " + former + " again."});
    }
    return problems;
}

std::vector<ReadinessProblem> ReadinessProblems(AlgorithmEntry const* algorithm, schema::TaskSchema const& task,
    std::string_view taskText, GraphDocument const* network, DemonstrationSummary const* shown)
{
    std::vector<ReadinessProblem> problems;
    bool const sac = algorithm != nullptr && std::string_view(algorithm->name) == "sac";
    if (algorithm == nullptr)
    {
        if (network != nullptr && CriticReadsAction(*network))
        {
            problems.push_back({ReadinessFix::NoCriticAction, "PPO cannot use a critic that reads the action.",
                "The critic is the network that scores. With PPO it scores the situation alone; with SAC, the situation "
                "and the action.\n\nFix removes the action from its inputs. Ctrl+Z on the Network page brings it back."});
        }
        return problems;
    }
    if (std::string const refusal = algorithm->refusal(task); !refusal.empty())
    {
        problems.push_back({ReadinessFix::None, refusal, "Choose another learning algorithm."});
        return problems;
    }
    if (network != nullptr)
    {
        for (Network const part : {Network::Actor, Network::Critic})
        {
            auto const& nodes = network->At(part).nodes;
            // The critic graph is not used by DQN nor by imitation.
            bool const used = sac || part == Network::Actor;
            if (used && std::any_of(nodes.begin(), nodes.end(),
                    [](EditorNode const& node) { return node.type == "gru" || node.type == "lstm"; }))
            {
                problems.push_back({ReadinessFix::None,
                    std::string(algorithm->label) + " cannot train a network with a memory (gru, lstm).",
                    "Replace it on the Network page, or choose PPO."});
                break;
            }
        }
    }
    if (shown != nullptr && CopiesATeacher(algorithm))
    {
        if (!shown->problem.empty())
        {
            problems.push_back({ReadinessFix::None, "A file of demonstrations cannot be read.", shown->problem});
        }
        else if (shown->episodes == 0)
        {
            problems.push_back({ReadinessFix::RecordTeacher, "There is nothing to copy yet: record a teacher first.",
                "Record plays the teacher of the environment and writes what it sees and does in the folder demonstrations.\n\nThe "
                "environment has a teacher when its class has void Teacher(float* action), or def teacher(game, observation) for a "
                "game in Python. Without one, put your own recordings in that folder: .csv files, one line per decision."});
        }
    }
    if (!sac) return problems;

    if (network != nullptr
        && std::any_of(network->At(Network::Critic).nodes.begin(), network->At(Network::Critic).nodes.end(),
            [](EditorNode const& node) { return node.parameters.contains("share"); }))
    {
        problems.push_back({ReadinessFix::None, "SAC cannot train a critic that shares blocks with the actor.",
            "SAC trains the network that acts (actor) and those that score (critics) apart. On the Network page, "
            "replace the shared block of the critic by a block of its own, or choose PPO."});
    }

    std::string groups;
    for (schema::ActionGroup const& group : task.actions)
    {
        if (ActionMapOf(taskText, group.name) != "tanh") groups += (groups.empty() ? "" : ", ") + group.name;
    }
    if (!groups.empty())
    {
        problems.push_back({ReadinessFix::TanhActions, "Actions must be mapped with \"tanh\": " + groups + ".",
            "SAC needs to know how far each action can go. \"tanh\" bends any value the network gives into the bounds of "
            "the action, smoothly, so that SAC still learns near them.\n\nFix writes \"map\": \"tanh\" in task.json, "
            "after asking you. Models trained before the change no longer load."});
    }
    if (network == nullptr) return problems;
    auto const& actor = network->At(Network::Actor).nodes;
    if (std::any_of(actor.begin(), actor.end(),
            [](EditorNode const& node) { return node.type == "gaussian_head" && Text(node, "log_std") != "state"; }))
    {
        problems.push_back({ReadinessFix::StateLogStd, "The action head must compute its spread from the state.",
            "The spread is how far the agent strays from its best action to try others. SAC learns when to try and "
            "when to be precise, so the network must choose the spread in each situation.\n\nFix lets it: \"log_std\": "
            "\"state\" on the Gaussian head of the network."});
    }
    if (!CriticReadsAction(*network))
    {
        std::string const refusal = CriticActionRefusal(*network);
        problems.push_back({refusal.empty() ? ReadinessFix::CriticAction : ReadinessFix::None,
            "The critic must also read the action.",
            std::string("The critic is the network that scores. SAC asks it: how good is this action in this situation? "
                        "So it must see the action too.\n\n")
                + (refusal.empty() ? "Fix shows it the action: an Input block reading \"action\", before its first block." : refusal)});
    }
    return problems;
}

} // namespace ppokit::editor
