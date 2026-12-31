// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// DQN (ppokit/algorithms/dqn_algorithm.hpp): its targets, loss and gradient against the formulas
// of the papers written out for a linear network, what it learns, its files and its refusals.
#include "ppokit/algorithms/registry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace schema = ppokit::schema;
using ppokit::algorithms::AlgorithmStep;
using ppokit::algorithms::DqnAlgorithm;
using ppokit::algorithms::SingleAgentAlgorithm;
using ppokit::runtime::StepEnd;

int failures = 0;

void Check(bool condition, std::string const& what)
{
    if (!condition)
    {
        ++failures;
        std::cerr << "FAILED: " << what << '\n';
    }
}

void Refuses(std::function<void()> const& action, std::string const& expected, std::string const& what)
{
    try
    {
        action();
        Check(false, what + ": accepted");
    }
    catch (std::exception const& error)
    {
        Check(std::string(error.what()).find(expected) != std::string::npos, what + ": " + error.what());
    }
}

constexpr char Choice[] = R"("actions": {"move": {"head": "categorical", "names": ["direction"], "categories": 3}})";
constexpr std::size_t Actions = 3;
constexpr std::size_t Inputs = 2;
/** The network outputs of the actions are weights * observation + bias. */
constexpr char Linear[] = R"("head": {"type": "categorical_head"}}, "edges": [["in", "head"]])";
constexpr char Hidden[] = R"("trunk": {"type": "dense", "width": 32, "activation": "tanh"}, "head": {"type": "categorical_head"}},
    "edges": [["in", "trunk"], ["trunk", "head"]])";

constexpr char Unbounded[] = R"("trunk": {"type": "dense", "width": 1024, "activation": "relu"}, "head": {"type": "categorical_head"}},
    "edges": [["in", "trunk"], ["trunk", "head"]])";

struct Project final
{
    Project(std::string const& actions, std::string const& actor, std::string const& training, std::string const& groups = "")
        : task(schema::ParseTaskSchema(R"({"schema": "ppokit.task/1", "name": "choice", "namespace": "choice",
              "observation": {"seen": {"size": 2})" + groups + "}, " + actions + R"(, "rewards": {"Right": {"label": "Right", "weight": 1.0}}})", "task.json")),
          graphs(schema::ParseBlockGraph(R"({"schema": "ppokit.graph/2", "actor": {"nodes": {"in": {"type": "input", "from": "observation.seen"}, )"
              + actor + R"(}, "critic": {"nodes": {"in": {"type": "input", "from": "observation.seen"}, "value": {"type": "value"}},
              "edges": [["in", "value"]]}})", "network.json", task)),
          plan(schema::ParseTrainingPlan(R"({"schema": "ppokit.train/1", "algorithm": "dqn", "dqn": {)" + training + "}}", "training.json"))
    {
    }

    ppokit::algorithms::AlgorithmSetup Setup() const { return {task, graphs, plan}; }

    schema::TaskSchema task;
    schema::BlockGraphSchema graphs;
    schema::TrainingPlan plan;
};

using Observation = std::array<float, Inputs>;
using Values = std::array<double, Actions>;

Values Read(DqnAlgorithm& learner, Observation const& observation)
{
    float const* const values = learner.Q(observation.data());
    return {values[0], values[1], values[2]};
}

std::size_t Largest(Values const& values)
{
    return static_cast<std::size_t>(std::max_element(values.begin(), values.end()) - values.begin());
}

/** One step alone in the replay memory: the loss and the gradient of the next update are those of that step. */
void OneStepFollowsThePapers()
{
    std::mt19937 rng(7);
    std::normal_distribution<float> normal;
    bool targetsDiffer = false;
    bool beyondOne = false;
    for (int trial = 0; trial < 60; ++trial)
    {
        bool const twice = trial % 2 == 0;
        bool const squared = trial % 4 >= 2;
        Project const project(Choice, Linear, std::string(R"("gamma": 0.9, "rollout_steps": 1, "replay_steps": 1, "minibatch": 1,
            "gradient_steps": 1, "learning_rate": 0.1, "target_every": 1000, "max_gradient_norm": 0, "double_targets": ")")
                + (twice ? "on" : "off") + R"(", )" + (squared ? R"("loss": "squared", )" : "") + R"("seed": )" + std::to_string(trial + 1));
        DqnAlgorithm learner(project.Setup());
        // The first update moves the network away from its target, which stays the first network.
        Observation const seen{normal(rng), normal(rng)};
        Observation const next{normal(rng), normal(rng)};
        Values const frozen = Read(learner, next);
        for (int update = 0; update < 2; ++update)
        {
            float const action = static_cast<float>(rng() % Actions);
            bool const terminated = trial % 5 == 0;
            double const reward = 2.0 * normal(rng);
            Values const before = Read(learner, seen);
            Values const online = Read(learner, next);
            std::size_t const best = Largest(twice ? online : frozen);
            targetsDiffer = targetsDiffer || (!terminated && Largest(online) != Largest(frozen));
            double const target = static_cast<float>(reward) + (terminated ? 0.0 : 0.9 * frozen[best]);
            double const error = before[static_cast<std::size_t>(action)] - target;
            double const loss = squared || std::abs(error) <= 1.0 ? 0.5 * error * error : std::abs(error) - 0.5;
            double const slope = squared ? error : std::clamp(error, -1.0, 1.0);
            beyondOne = beyondOne || (squared && std::abs(error) > 1.5);
            double const norm = std::abs(slope) * std::sqrt(1.0 + seen[0] * seen[0] + seen[1] * seen[1]);

            AlgorithmStep step;
            step.observation = seen.data();
            step.action = &action;
            step.reward = reward;
            step.end = terminated ? StepEnd::Terminated : (trial % 3 == 0 ? StepEnd::Truncated : StepEnd::Running);
            if (!terminated) (void)learner.Value(next.data(), 0);
            learner.Append(step, 0);
            auto const statistics = learner.Update();
            Values const after = Read(learner, seen);
            std::string const name = "trial " + std::to_string(trial) + ", update " + std::to_string(update);
            Check(std::abs(statistics.valueLoss - loss) < 1e-4 * (1.0 + loss), name + ": the loss of the paper");
            Check(std::abs(statistics.actorGradientNorm - norm) < 1e-4 * (1.0 + norm), name + ": its gradient");
            // The first step of Adam goes against the gradient; only the action taken is concerned.
            for (std::size_t other = 0; update == 0 && other < Actions; ++other)
            {
                double const moved = after[other] - before[other];
                Check(other == static_cast<std::size_t>(action) ? moved * slope <= 0.0 && moved != 0.0 : moved == 0.0,
                    name + ": the value of the action taken moves towards its target, alone");
            }
        }
    }
    Check(targetsDiffer, "the trials tell double targets from the others");
    Check(beyondOne, "and the squared loss from the Huber loss");
}

/**
 * What a cut step leads to counts as its best choice allowed there. None allowed, as when a clock stops the game: nothing
 * can follow, the step is worth its reward. A choice that does not count in that state is 0, as the policy plays it.
 */
void TheMaskSaysWhatCanFollow()
{
    std::string const masked = R"("actions": {"move": {"head": "categorical", "names": ["direction"], "categories": 3,
        "mask": "legal", "active": {"direction": {"when": "open", "above": 0.5}}}})";
    std::string const groups = R"(, "legal": {"size": 3}, "state": {"fields": ["open"]})";
    std::mt19937 rng(5);
    std::normal_distribution<float> normal;
    bool maskDecides = false;
    for (unsigned trial = 0; trial < 64; ++trial)
    {
        std::array<bool, Actions> const allowed{(trial & 1U) != 0, (trial & 2U) != 0, (trial & 4U) != 0};
        bool const counts = (trial & 8U) == 0;
        bool const twice = (trial & 16U) == 0;
        Project const project(masked, Linear, std::string(R"("gamma": 0.9, "rollout_steps": 1, "replay_steps": 1, "minibatch": 1,
            "gradient_steps": 1, "learning_rate": 0.1, "target_every": 1000, "loss": "squared", "double_targets": ")")
                + (twice ? "on" : "off") + R"(", "seed": )" + std::to_string(trial + 1), groups);
        DqnAlgorithm learner(project.Setup());
        std::array<float, 6> const seen{normal(rng), normal(rng), 1.F, 1.F, 1.F, 1.F};
        std::array<float, 6> const last{normal(rng), normal(rng), allowed[0] ? 1.F : 0.F, allowed[1] ? 1.F : 0.F,
            allowed[2] ? 1.F : 0.F, counts ? 1.F : 0.F};
        auto const read = [&](std::array<float, 6> const& observation) {
            float const* const values = learner.Q(observation.data());
            return Values{values[0], values[1], values[2]};
        };
        Values const frozen = read(last);
        std::string const name = "mask trial " + std::to_string(trial);
        // The first update moves the network away from its target, which stays the first network.
        for (int update = 0; update < 2; ++update)
        {
            float const action = static_cast<float>(rng() % Actions);
            Values const before = read(seen);
            Values const chooses = twice ? read(last) : frozen;
            std::size_t best = counts ? Actions : 0;
            for (std::size_t choice = 0; counts && choice < Actions; ++choice)
                if (allowed[choice] && (best == Actions || chooses[choice] > chooses[best])) best = choice;
            maskDecides = maskDecides || (best < Actions && best != Largest(chooses));
            double const target = 0.5 + (best < Actions ? 0.9 * frozen[best] : 0.0);
            double const error = before[static_cast<std::size_t>(action)] - target;

            AlgorithmStep step;
            step.observation = seen.data();
            step.action = &action;
            step.reward = 0.5;
            step.end = StepEnd::Truncated;
            (void)learner.Value(last.data(), 0);
            learner.Append(step, 0);
            auto const statistics = learner.Update();
            Check(std::abs(statistics.valueLoss - 0.5 * error * error) < 1e-4 * (1.0 + error * error),
                name + ", update " + std::to_string(update) + ": what follows the cut");
        }
        if (!counts || allowed[0] || allowed[1] || allowed[2]) continue;
        float action = 0.F;
        double unused = 0.0;
        Refuses([&] { learner.Best(last.data(), &action); }, "allows no category", name + ": a decision asked there");
        Refuses([&] { learner.Decide(last.data(), &action, unused, unused, 0); }, "allows no category", name + ": the same in a training");
    }
    Check(maskDecides, "the trials tell the best allowed choice from the best one");
}

/** Two environments, more steps than the memory holds: the last ones are there, each with what followed it. */
void ReplayKeepsTheLastSteps()
{
    constexpr std::size_t Capacity = 6;
    ppokit::algorithms::ReplayMemory memory(Capacity, Inputs, 2);
    std::vector<std::array<float, 3>> expected;
    for (int step = 0; step < 40; ++step)
    {
        for (int environment = 0; environment < 2; ++environment)
        {
            std::vector<float> const from{static_cast<float>(100 * environment + step), 0.F};
            float const seen = from[0];
            // Every fifth step ends its episode; every seventh is followed by an observation of its own (a time limit).
            bool const ends = step % 5 == 4;
            std::vector<float> const next{step % 7 == 6 ? seen + 0.5F : seen + 1.F, 0.F};
            memory.Add(static_cast<std::size_t>(environment), from.data(), 1, seen * 2.F, ends ? nullptr : next.data());
            expected.push_back({seen, ends ? -1.F : next[0], seen * 2.F});
        }
        std::vector<std::array<float, 3>> held;
        for (std::size_t at = 0; at < memory.Size(); ++at)
        {
            float const* const next = memory.Following(at);
            held.push_back({*memory.Observation(at), next != nullptr ? *next : -1.F, memory.Reward(at)});
        }
        std::vector<std::array<float, 3>> last(expected.end() - static_cast<std::ptrdiff_t>(std::min(Capacity, expected.size())), expected.end());
        std::sort(held.begin(), held.end());
        std::sort(last.begin(), last.end());
        Check(held == last, "the memory holds the last steps, after step " + std::to_string(step));
        Check(memory.Frames() <= Capacity + 4, "and shares their observations");
    }
}

/** Two rooms: the action that pays now is not the one that leads to the reward. */
void Collect(SingleAgentAlgorithm& learner, std::vector<Observation>& states)
{
    std::size_t const count = learner.Environments();
    std::vector<float> actions(count);
    std::vector<float const*> observations(count);
    std::vector<float*> chosen(count);
    std::vector<double> unused(count);
    std::vector<double> values(count);
    while (!learner.Full())
    {
        for (std::size_t at = 0; at < count; ++at)
        {
            observations[at] = states[at].data();
            chosen[at] = &actions[at];
        }
        learner.DecideAll(observations.data(), chosen.data(), unused.data(), values.data());
        for (std::size_t at = 0; at < count; ++at)
        {
            Observation const before = states[at];
            bool const second = before[1] > 0.5F;
            AlgorithmStep step;
            step.observation = before.data();
            step.action = &actions[at];
            step.end = second || actions[at] != 2.F ? StepEnd::Terminated : StepEnd::Running;
            // First room: 1 pays a little and ends, 2 opens the second room, where 0 pays a lot.
            step.reward = second ? (actions[at] == 0.F ? 1.0 : 0.0) : (actions[at] == 1.F ? 0.3 : 0.0);
            states[at] = step.end == StepEnd::Running ? Observation{0.F, 1.F} : Observation{1.F, 0.F};
            if (step.end == StepEnd::Running) step.nextValue = learner.Value(states[at].data(), at);
            learner.Append(step, at);
        }
    }
}

std::string Bytes(fs::path const& file)
{
    std::ifstream in(file, std::ios::binary);
    std::stringstream content;
    content << in.rdbuf();
    std::string const text = content.str();
    // The header holds the time of the save.
    return text.substr(text.find('\n') + 1);
}

void LearnsAndResumes(fs::path const& folder)
{
    Project const project(Choice, Hidden, R"("gamma": 0.9, "rollout_steps": 128, "environments": 4, "replay_steps": 500,
        "minibatch": 100, "gradient_steps": 64, "learning_rate": 0.005, "target_every": 50, "exploration_updates": 5)");
    auto const identity = schema::ArtifactIdentityOf(project.task, project.graphs);
    DqnAlgorithm learner(project.Setup());
    std::vector<Observation> states(4, Observation{1.F, 0.F});
    for (int update = 0; update < 15; ++update)
    {
        Collect(learner, states);
        auto const statistics = learner.Update();
        Check(std::abs(statistics.entropyCoefficient - std::max(0.05, 1.0 - 0.19 * update)) < 1e-9, "the exploration goes down");
    }
    float action = -1.F;
    learner.Best(Observation{1.F, 0.F}.data(), &action);
    Check(action == 2.F, "it goes to the second room rather than taking the small reward");
    learner.Best(Observation{0.F, 1.F}.data(), &action);
    Check(action == 0.F, "and takes the reward there");
    Values const first = Read(learner, {1.F, 0.F});
    Check(std::abs(first[2] - 0.9) < 0.05 && std::abs(first[1] - 0.3) < 0.05, "the outputs are the returns, discounted");

    learner.SaveTraining(folder / "a.ppokit", identity);
    learner.SavePolicy(folder / "policy.ppokit", identity);
    DqnAlgorithm resumed(project.Setup());
    DqnAlgorithm again(project.Setup());
    resumed.LoadTraining(folder / "a.ppokit", identity);
    again.LoadTraining(folder / "a.ppokit", identity);
    resumed.SaveTraining(folder / "b.ppokit", identity);
    Check(resumed.Updates() == 15 && Bytes(folder / "a.ppokit") == Bytes(folder / "b.ppokit"), "a load gives back what was saved");
    std::vector<Observation> other = states;
    Collect(resumed, states);
    Collect(again, other);
    (void)resumed.Update();
    (void)again.Update();
    resumed.SaveTraining(folder / "b.ppokit", identity);
    again.SaveTraining(folder / "c.ppokit", identity);
    Check(Bytes(folder / "b.ppokit") == Bytes(folder / "c.ppokit"), "two resumed trainings are the same training");

    // What evaluation, viewer and export open: the actor, as for PPO.
    ppokit::graph::GraphLearnerCore player(schema::BuildGraph(project.graphs.actor), schema::BuildGraph(project.graphs.critic),
        schema::MakePolicyLayout(project.graphs, project.task), project.plan.Settings(), Inputs, 1);
    for (char const* const file : {"policy.ppokit", "a.ppokit"})
    {
        player.LoadPolicy(folder / file, identity);
        player.Mean(Observation{1.F, 0.F}.data(), &action);
        Check(action == 2.F, std::string(file) + " is a policy for the other tools");
    }
    Refuses([&] { player.LoadTraining(folder / "a.ppokit", identity); }, "another algorithm", "PPO does not continue DQN");
    player.SaveTraining(folder / "ppo.ppokit", identity);
    Refuses([&] { resumed.LoadTraining(folder / "ppo.ppokit", identity); }, "another algorithm", "DQN does not continue PPO");
}

/** An update that fails changes nothing: the file saved after it is the one saved before the collection. */
void FailedUpdateIsUndone(fs::path const& folder)
{
    Project const project(Choice, Unbounded, R"("rollout_steps": 8, "replay_steps": 64, "minibatch": 32, "gradient_steps": 40,
        "target_every": 3, "learning_rate": 0.01)");
    auto const identity = schema::ArtifactIdentityOf(project.task, project.graphs);
    DqnAlgorithm learner(project.Setup());
    std::vector<Observation> states(1, Observation{1.F, 0.F});
    Collect(learner, states);
    (void)learner.Update();
    learner.SaveTraining(folder / "before.ppokit", identity);
    float action = 0.F;
    for (int step = 0; step < 8; ++step)
    {
        Observation const seen = step == 7 ? Observation{3e38F, 3e38F} : Observation{1.F, 0.F};
        double unused = 0.0;
        if (step != 7) learner.Decide(seen.data(), &action, unused, unused, 0);
        AlgorithmStep taken;
        taken.observation = seen.data();
        taken.action = &action;
        taken.end = StepEnd::Terminated;
        learner.Append(taken, 0);
    }
    Refuses([&] { (void)learner.Update(); }, "non-finite", "an observation too large for the network");
    learner.SaveTraining(folder / "after.ppokit", identity);
    Check(learner.UpdateFailed() && learner.Updates() == 1 && Bytes(folder / "before.ppokit") == Bytes(folder / "after.ppokit"),
        "a failed update leaves the last good networks");
}

void Refusals()
{
    Project const project(Choice, Linear, R"("rollout_steps": 2)");
    DqnAlgorithm learner(project.Setup());
    Observation const seen{1.F, 0.F};
    float action = 0.F;
    AlgorithmStep step;
    step.observation = seen.data();
    step.action = &action;
    Refuses([&] { learner.Append(step, 0); }, "needs Value", "a step without what followed it");
    Refuses([&] { learner.Append(step, 1); }, "environment 1 of 1", "an environment that does not exist");
    Refuses([&] { (void)learner.Update(); }, "requires every step", "an update before its steps");
    std::string const gaussian = R"("actions": {"push": {"head": "gaussian", "names": ["force"]}})";
    Refuses([&] {
        Project const other(gaussian, R"("head": {"type": "gaussian_head", "log_std": "parameter"}}, "edges": [["in", "head"]])", "");
        DqnAlgorithm const refused(other.Setup());
    }, "one choice among a few actions", "continuous actions");
    Refuses([&] {
        Project const other(Choice, R"("memory": {"type": "gru", "width": 4}, "head": {"type": "categorical_head"}},
            "edges": [["in", "memory"], ["memory", "head"]])", "");
        DqnAlgorithm const refused(other.Setup());
    }, "memory", "a network with a memory");

    auto const plan = [](std::string const& text) {
        return schema::ParseTrainingPlan("{\"schema\": \"ppokit.train/1\"" + text + "}", "training.json");
    };
    Refuses([&] { (void)plan(R"(, "algorithm": "sarsa")"); }, "algorithm: expected one of \"ppo\", \"mappo\", \"dqn\", \"sac\"", "an unknown algorithm");
    Refuses([&] { (void)plan(R"(, "algorithm": "dqn", "dqn": {"learning_rat": 1})"); }, "did you mean 'learning_rate'?", "a typo");
    Refuses([&] { (void)plan(R"(, "dqn": {"gamma": 0.5})"); }, "\"algorithm\": \"dqn\"", "parameters nothing reads");
    Refuses([&] { (void)plan(R"(, "algorithm": "dqn", "dqn": {"rollout_steps": 10, "environments": 3})"); },
        "dqn.environments", "environments that do not share the steps");
    Check(plan("").AlgorithmFor(false) == "ppo" && plan("").AlgorithmFor(true) == "mappo", "without a name: PPO or MAPPO");
    schema::TrainingPlan const team = plan(R"(, "algorithm": "mappo")");
    Refuses([&] { (void)ppokit::algorithms::MakeSingleAgent({project.task, project.graphs, team}); }, "does not learn one agent",
        "a team's algorithm for one agent");
    schema::TrainingPlan const ppo = plan(R"(, "algorithm": "ppo", "ppo": {"rollout_steps": 6, "environments": 2})");
    Check(ppokit::algorithms::MakeSingleAgent({project.task, project.graphs, ppo})->StepsPerUpdate() == 6, "PPO by its name");
}

} // namespace

int main()
{
    fs::path const folder = fs::temp_directory_path() / "ppokit_dqn_tests";
    fs::create_directories(folder);
    try
    {
        OneStepFollowsThePapers();
        TheMaskSaysWhatCanFollow();
        ReplayKeepsTheLastSteps();
        LearnsAndResumes(folder);
        FailedUpdateIsUndone(folder);
        Refusals();
    }
    catch (std::exception const& error)
    {
        Check(false, error.what());
    }
    std::error_code ignored;
    fs::remove_all(folder, ignored);
    std::cout << (failures == 0 ? "DQN tests passed" : "DQN tests failed") << '\n';
    return failures == 0 ? 0 : 1;
}
