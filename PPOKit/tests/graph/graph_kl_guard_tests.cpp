// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/** @file
 *  @brief A rejected minibatch does not step warmed Adam, with or without shared blocks.
 */
#include "ppokit/graph/checkpoint_io.hpp"
#include "ppokit/graph/graph_learner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>

namespace {

namespace graph = ppokit::graph;
namespace checkpoint = graph::checkpoint;
using Learner = graph::GraphLearner<1, 1>;

void Require(bool condition, char const* message)
{
    if (!condition) throw std::runtime_error(message);
}

class Scratch final
{
public:
    Scratch() : path(std::filesystem::temp_directory_path() / ("ppokit_kl_guard_" + std::to_string(std::random_device{}())))
    {
        Require(std::filesystem::create_directory(path), "could not create isolated checkpoint directory");
    }
    ~Scratch() { std::error_code ignored; std::filesystem::remove_all(path, ignored); }
    std::filesystem::path const path;
};

Learner ScalarLearner(bool shared, std::size_t minibatch = 1)
{
    auto const makeGraph = [](graph::HeadKind kind) {
        graph::Graph result;
        auto const input = result.AddInput("input", graph::Shape::Vector(1));
        auto const trunk = result.AddNode("trunk", std::make_unique<graph::DenseNode>(1, 1, graph::Activation::Identity),
            {input});
        result.AddOutput(result.AddNode("head", std::make_unique<graph::HeadNode>(kind, 1, 1), {trunk}));
        return result;
    };
    graph::PolicyLayout layout;
    layout.actorInputs = {{0, graph::Shape::Vector(1), std::nullopt}};
    layout.criticInputs = layout.actorInputs;
    layout.heads = ppokit::heads::GaussianActionHeads(1);
    if (shared) layout.sharedBlocks = {{"trunk", "trunk"}};

    ppokit::core::PpoSettings settings;
    settings.minibatch = minibatch;
    settings.epochs = 1;
    settings.seed = 7;
    settings.targetKl = 0.04;
    settings.actorLearningRate = settings.criticLearningRate = 0.01;
    // The single sample's normalized advantage is zero; entropy warms actor log-std moments anyway.
    settings.entropyCoefficient = 0.1;
    return Learner(makeGraph(graph::HeadKind::Gaussian), makeGraph(graph::HeadKind::Value), layout, settings);
}

ppokit::core::UpdateStatistics OneMinibatch(Learner& learner, double oldLogProbabilityOffset, double advantage = 1.0)
{
    Learner::Buffer::Row row;
    row.observation = {0.25F};
    auto const decision = learner.Decide(row.observation);
    row.action = decision.action;
    row.logProbability = decision.logProbability + oldLogProbabilityOffset;
    row.value = decision.value;
    row.reward = row.value + advantage;
    row.end = ppokit::runtime::StepEnd::Terminated;
    Learner::Buffer buffer(1);
    buffer.Append(row);
    return learner.Update(buffer);
}

struct State final
{
    checkpoint::Tensors actor;
    checkpoint::Tensors critic;
    graph::Adam::State actorOrJoint;
    graph::Adam::State criticAdam;
};

State Saved(Learner& learner, std::filesystem::path const& path)
{
    ppokit::artifacts::ArtifactIdentity identity;
    identity.task = "kl_guard";
    identity.backend = "graph";
    identity.observationSize = identity.actionSize = 1;
    learner.SaveTraining(path, identity);
    std::ifstream input(path);
    std::string header;
    Require(static_cast<bool>(std::getline(input, header)), "could not read training checkpoint header");
    auto const name = path.string();
    auto const actor = learner.Actor().Parameters();
    auto const critic = learner.Critic().Parameters();
    State state;
    state.actor = checkpoint::ReadTensors(input, "actor", checkpoint::SizesOf(actor), name);
    state.critic = checkpoint::ReadTensors(input, "critic", checkpoint::SizesOf(critic), name);
    if (learner.Joint())
    {
        // This fixture shares the critic trunk; only its head belongs to Adam in addition to the actor.
        auto joint = actor;
        learner.Critic().At(learner.Critic().Find("head")).CollectParameters(joint);
        state.actorOrJoint = checkpoint::ReadAdam(input, "adam", joint, name);
    }
    else
    {
        state.actorOrJoint = checkpoint::ReadAdam(input, "actor_adam", actor, name);
        state.criticAdam = checkpoint::ReadAdam(input, "critic_adam", critic, name);
    }
    return state;
}

bool BitsEqual(checkpoint::Tensors const& a, checkpoint::Tensors const& b)
{
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](auto const& x, auto const& y) {
        return x.size() == y.size() && (x.empty() || std::memcmp(x.data(), y.data(), x.size() * sizeof(float)) == 0);
    });
}

bool Nonzero(checkpoint::Tensors const& tensors)
{
    return std::any_of(tensors.begin(), tensors.end(), [](auto const& tensor) {
        return std::any_of(tensor.begin(), tensor.end(), [](float value) { return value != 0.F; });
    });
}

void Rejection(bool shared, std::filesystem::path const& folder)
{
    auto learner = ScalarLearner(shared);
    Require(learner.Joint() == shared, "incorrect fixture optimizer configuration");
    auto const warm = OneMinibatch(learner, 0.0);
    auto const before = Saved(learner, folder / "before.ppokit");
    auto const& adam = before.actorOrJoint;
    Require(warm.actorKlSkips == 0 && adam.steps == 1 && Nonzero(adam.first) && Nonzero(adam.second),
        "an accepted minibatch must warm the optimizer age and both moments");

    // Sampled KL is 0.10 (> 0.06); reported approximate KL is expm1(-0.10) + 0.10 (< 0.06).
    auto const skipped = OneMinibatch(learner, 0.10);
    auto const after = Saved(learner, folder / "after.ppokit");
    Require(skipped.updates == 2 && skipped.actorKlSkips == 1
            && std::abs(skipped.approximateKl - (std::expm1(-0.10) + 0.10)) < 1e-7,
        "sampled KL rejects one minibatch even though the reported approximate KL is below the gate");
    Require(BitsEqual(before.actor, after.actor) && after.actorOrJoint.steps == adam.steps
            && BitsEqual(adam.first, after.actorOrJoint.first) && BitsEqual(adam.second, after.actorOrJoint.second),
        "a KL rejection advances neither actor weights nor the actor or joint Adam state");
    if (shared)
    {
        Require(BitsEqual(before.critic, after.critic), "a rejected joint step leaves all critic weights unchanged");
    }
    else
    {
        Require(before.criticAdam.steps == 1 && after.criticAdam.steps == 2
                && !BitsEqual(before.critic, after.critic)
                && !BitsEqual(before.criticAdam.first, after.criticAdam.first)
                && !BitsEqual(before.criticAdam.second, after.criticAdam.second),
            "a separate critic still advances its weights, age and moments");
    }

    // One action of 512 left far behind, 80.9: the bound of the ratio, 20, must not bring the mean under the limit of 0.06.
    auto far = ScalarLearner(shared, 512);
    Learner::Buffer many(512);
    for (std::size_t index = 0; index < 512; ++index)
    {
        Learner::Buffer::Row row;
        row.observation = {0.25F};
        auto const decision = far.Decide(row.observation);
        row.action = decision.action;
        row.logProbability = decision.logProbability + (index == 0 ? 80.892928 : 0.0);
        row.value = decision.value;
        row.reward = row.value + 1.0;
        row.end = ppokit::runtime::StepEnd::Terminated;
        many.Append(row);
    }
    Require(far.Update(many).actorKlSkips == 1, "the guard reads the whole distance");
    // A target the network cannot take in float: refused before it sees an infinite gradient.
    auto diverged = ScalarLearner(shared);
    bool refused = false;
    try { (void)OneMinibatch(diverged, 0.0, 1e39); }
    catch (std::exception const& error) { refused = std::string(error.what()).find("non-finite value error") != std::string::npos; }
    Require(refused, "a value gradient that overflows a float is refused");
    std::cout << (shared ? "joint" : "separate") << ": 1 skipped minibatch; sampled=0.10, approximate="
              << skipped.approximateKl << '\n';
}

} // namespace

int main() try
{
    Scratch const scratch;
    Rejection(false, scratch.path);
    Rejection(true, scratch.path);
    return EXIT_SUCCESS;
}
catch (std::exception const& error)
{
    std::cerr << "FAILED: " << error.what() << '\n';
    return EXIT_FAILURE;
}
