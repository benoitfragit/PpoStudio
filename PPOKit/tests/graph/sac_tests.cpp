// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// SAC (ppokit/algorithms/sac_algorithm.hpp): its actions and its gradient steps against the losses of
// arXiv:1812.05905 written out in double, whose gradients are finite differences; what it learns, its files, its
// refusals, and the same bits whatever the threads and the instructions of the processor.
#include "ppokit/algorithms/registry.hpp"
#include "ppokit/runtime/update_threads.hpp"
#include "ppokit/schema/action_commands.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

/** Calls of operator new by the whole program. */
std::atomic<long> allocations{0};

void* operator new(std::size_t size)
{
    ++allocations;
    if (void* const memory = std::malloc(size != 0 ? size : 1)) return memory;
    throw std::bad_alloc();
}
void operator delete(void* memory) noexcept
{
    std::free(memory);
}
void operator delete(void* memory, std::size_t) noexcept
{
    std::free(memory);
}

namespace {

namespace fs = std::filesystem;
namespace schema = ppokit::schema;
using ppokit::algorithms::AlgorithmStep;
using ppokit::algorithms::SacAlgorithm;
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

constexpr std::size_t Inputs = 2;
constexpr std::size_t Actions = 3;
constexpr std::size_t Hidden = 4;
using Observation = std::array<float, Inputs>;
using Action = std::array<float, Actions>;
using Numbers = std::vector<double>;

constexpr char TwoGroups[] = R"("arm": {"head": "gaussian", "names": ["lift", "turn"], "bounds": [-2, 6], "map": "tanh"},
    "hand": {"head": "gaussian", "names": ["close"], "map": "tanh"})";
constexpr char StateHead[] = R"("head": {"type": "gaussian_head", "log_std": "state", "log_std_min": -20, "log_std_max": 2})";
/** The critic reads the hand before the arm: the action comes back in its order all the same. */
constexpr char GroupCritic[] = R"("nodes": {"in": {"type": "input", "from": "observation.seen"},
    "hand": {"type": "input", "from": "action.hand"}, "arm": {"type": "input", "from": "action.arm"}, "all": {"type": "concat"},
    "trunk": {"type": "dense", "width": 4, "activation": "tanh"}, "value": {"type": "value"}},
    "edges": [["hand", "all.in1"], ["in", "all.in2"], ["arm", "all.in3"], ["all", "trunk"], ["trunk", "value"]])";
constexpr char PlainCritic[] = R"("nodes": {"in": {"type": "input", "from": "observation.seen"}, "act": {"type": "input", "from": "action"},
    "all": {"type": "concat"}, "trunk": {"type": "mlp", "layers": 2, "width": 64, "activation": "relu"}, "value": {"type": "value"}},
    "edges": [["in", "all.in1"], ["act", "all.in2"], ["all", "trunk"], ["trunk", "value"]])";

std::string Trunk(std::size_t width, std::string const& activation = "tanh")
{
    return R"("trunk": {"type": "dense", "width": )" + std::to_string(width) + R"(, "activation": ")" + activation + R"("}, )";
}

std::string Actor(std::string const& nodes, std::string const& edges = R"(["in", "trunk"], ["trunk", "head"])")
{
    return R"("nodes": {"in": {"type": "input", "from": "observation.seen"}, )" + nodes + R"(}, "edges": [)" + edges + "]";
}

struct Project final
{
    Project(std::string const& actions, std::string const& actor, std::string const& critic, std::string const& training,
        std::string const& algorithm = "sac", std::string const& normalize = "", std::string const& improve = "",
        fs::path project = {})
        : task(schema::ParseTaskSchema(R"({"schema": "ppokit.task/1", "name": "moves", "namespace": "moves",
              "observation": {"seen": {"size": 2)" + normalize + R"(}}, "actions": {)" + actions
              + R"(}, "rewards": {"Right": {"label": "Right", "weight": 1.0}}})", "task.json")),
          graphs(schema::ParseBlockGraph(R"({"schema": "ppokit.graph/2", "actor": {)" + actor + R"(}, "critic": {)" + critic + "}}",
              "network.json", task)),
          plan(schema::ParseTrainingPlan(R"({"schema": "ppokit.train/1", "algorithm": ")" + algorithm + "\", \""
              + algorithm + "\": {" + training + "}" + (improve.empty() ? "" : ", \"improve\": {" + improve + "}") + "}", "training.json")),
          folder(std::move(project))
    {
    }

    ppokit::algorithms::AlgorithmSetup Setup() const { return {task, graphs, plan, folder}; }

    schema::TaskSchema task;
    schema::BlockGraphSchema graphs;
    schema::TrainingPlan plan;
    fs::path folder;
};

// --- The reference: the formulas, in double ------------------------------------------------------

/** weights [outputs x inputs] then biases, from `at` in the parameters; moves `at` after them. */
Numbers Layer(Numbers const& parameters, std::size_t& at, Numbers const& inputs, std::size_t outputs)
{
    Numbers result(outputs);
    std::size_t const biases = at + inputs.size() * outputs;
    for (std::size_t output = 0; output < outputs; ++output)
    {
        result[output] = parameters[biases + output];
        for (std::size_t input = 0; input < inputs.size(); ++input)
            result[output] += parameters[at + output * inputs.size() + input] * inputs[input];
    }
    at = biases + outputs;
    return result;
}

Numbers Tanh(Numbers values)
{
    for (double& value : values) value = std::tanh(value);
    return values;
}

struct Policy final
{
    Numbers mean;
    Numbers logStd;
};

Policy PolicyOf(Numbers const& actor, Observation const& seen)
{
    std::size_t at = 0;
    Numbers const hidden = Tanh(Layer(actor, at, {seen[0], seen[1]}, Hidden));
    Policy policy;
    policy.mean = Layer(actor, at, hidden, Actions);
    policy.logStd = Layer(actor, at, hidden, Actions);
    for (double& value : policy.logStd) value = std::min(2.0, std::max(-20.0, value));
    return policy;
}

struct Drawn final
{
    Numbers action;
    double logProbability = 0.0;
};

Drawn Draw(Numbers const& actor, Observation const& seen, double const* noise)
{
    Policy const policy = PolicyOf(actor, seen);
    Drawn drawn;
    for (std::size_t axis = 0; axis < Actions; ++axis)
    {
        double const deviation = std::exp(policy.logStd[axis]);
        double const action = std::tanh(policy.mean[axis] + deviation * noise[axis]);
        double const pi = 3.14159265358979323846;
        drawn.action.push_back(action);
        drawn.logProbability += std::log(std::exp(-0.5 * noise[axis] * noise[axis]) / (deviation * std::sqrt(2.0 * pi)));
        drawn.logProbability -= std::log(1.0 - action * action + 1e-6);
    }
    return drawn;
}

/** The value of one critic whose parameters start at `at`: hand, observation, arm, as GroupCritic wires them. */
double ValueOf(Numbers const& critics, std::size_t at, Observation const& seen, Numbers const& action)
{
    Numbers const hidden = Tanh(Layer(critics, at, {action[2], seen[0], seen[1], action[0], action[1]}, Hidden));
    return Layer(critics, at, hidden, 1)[0];
}

double Lowest(Numbers const& critics, Observation const& seen, Numbers const& action)
{
    return std::min(ValueOf(critics, 0, seen, action), ValueOf(critics, critics.size() / 2, seen, action));
}

Numbers Gradient(Numbers parameters, std::function<double(Numbers const&)> const& loss)
{
    Numbers gradient(parameters.size());
    double const step = 1e-5;
    for (std::size_t index = 0; index < parameters.size(); ++index)
    {
        double const value = parameters[index];
        parameters[index] = value + step;
        double const above = loss(parameters);
        parameters[index] = value - step;
        gradient[index] = (above - loss(parameters)) / (2.0 * step);
        parameters[index] = value;
    }
    return gradient;
}

double Norm(Numbers const& values)
{
    double squares = 0.0;
    for (double const value : values) squares += value * value;
    return std::sqrt(squares);
}

/** Adam (Kingma and Ba, 2015), beta 0.9 and 0.999, epsilon 1e-8. */
struct ReferenceAdam final
{
    void Step(Numbers& parameters, Numbers const& gradient, double rate)
    {
        first.resize(parameters.size());
        second.resize(parameters.size());
        ++steps;
        for (std::size_t index = 0; index < parameters.size(); ++index)
        {
            first[index] = 0.9 * first[index] + 0.1 * gradient[index];
            second[index] = 0.999 * second[index] + 0.001 * gradient[index] * gradient[index];
            parameters[index] -= rate * first[index] / (1.0 - std::pow(0.9, steps))
                / (std::sqrt(second[index] / (1.0 - std::pow(0.999, steps))) + 1e-8);
        }
    }

    Numbers first;
    Numbers second;
    int steps = 0;
};

Numbers Flat(ppokit::graph::Graph& graph)
{
    Numbers values;
    for (ppokit::graph::Parameter const* const parameter : graph.Parameters())
        values.insert(values.end(), parameter->value.begin(), parameter->value.end());
    return values;
}

Numbers Both(ppokit::graph::Graph& one, ppokit::graph::Graph& two)
{
    Numbers values = Flat(one);
    Numbers const others = Flat(two);
    values.insert(values.end(), others.begin(), others.end());
    return values;
}

double Distance(Numbers const& found, Numbers const& expected)
{
    double largest = found.size() == expected.size() ? 0.0 : 1e9;
    for (std::size_t index = 0; index < std::min(found.size(), expected.size()); ++index)
        largest = std::max(largest, std::abs(found[index] - expected[index]));
    return largest;
}

struct Step final
{
    Observation seen;
    Numbers action;
    double reward;
    Observation next;
    StepEnd end;
};

/** What the training starts from. */
enum class Start
{
    Zero,
    /** A copy whose actor is held for this update: the critics learn alone. */
    HeldCopy,
    /** A copy and demonstrations: the critics learn on them first, then everything learns. */
    CopyAndDemonstrations
};

struct Trial final
{
    int seed;
    std::size_t minibatch;
    std::size_t gradientSteps;
    bool automatic;
    double maximumNorm;
    /** Set to the bias of the log deviation of the first component: beyond 2, the clamp holds it. */
    double logStdBias;
    Start start = Start::Zero;
};

constexpr double Deviation = 0.3;

/** The parameters of the actor of a copy, once its deviation is set again: the last layer gives log(0.3) in every state. */
Numbers WriteCopy(Project const& project)
{
    SacAlgorithm copy(project.Setup());
    copy.SavePolicy(project.folder / "copy.ppokit", schema::ArtifactIdentityOf(project.task, project.graphs));
    Numbers actor = Flat(copy.Actor());
    std::size_t const biases = actor.size() - Actions;
    for (std::size_t index = biases - Actions * Hidden; index < biases; ++index) actor[index] = 0.0;
    for (std::size_t index = biases; index < actor.size(); ++index) actor[index] = static_cast<float>(std::log(Deviation));
    return actor;
}

/** Three episodes of three decisions; the second ends the game. The steps a memory can hold of them: 2, 3 and 2. */
std::vector<Step> WriteDemonstrations(Project const& project, std::mt19937& world)
{
    std::normal_distribution<float> draw;
    ppokit::demonstrations::Recorder recorder(project.task);
    std::vector<Step> steps;
    for (int episode = 0; episode < 3; ++episode)
    {
        recorder.StartEpisode();
        std::array<Observation, 4> seen{};
        for (Observation& one : seen) one = {draw(world), draw(world)};
        for (std::size_t line = 0; line < 3; ++line)
        {
            bool const ended = episode == 1 && line == 2;
            Action const command{2.F + 4.F * std::tanh(draw(world)), 2.F + 4.F * std::tanh(draw(world)), std::tanh(draw(world))};
            float const reward = draw(world);
            recorder.Add(seen[line].data(), command.data(), reward, ended);
            if (line == 2 && !ended) continue;
            steps.push_back({seen[line], {(command[0] - 2.0) / 4.0, (command[1] - 2.0) / 4.0, command[2]}, reward, seen[line + 1],
                ended ? StepEnd::Terminated : StepEnd::Running});
        }
    }
    fs::create_directories(project.folder / "demonstrations");
    std::ofstream(project.folder / "demonstrations" / "teacher.csv", std::ios::binary) << recorder.Text();
    return steps;
}

/**
 * One update of several gradient steps, from the documented random numbers alone: every network, target and the
 * temperature end where the formulas say.
 */
void UpdateFollowsTheFormulas(Trial const& trial, fs::path const& folder)
{
    bool const held = trial.start == Start::HeldCopy;
    bool const remembers = trial.start == Start::CopyAndDemonstrations;
    std::size_t const teaching = remembers ? 2 * trial.gradientSteps : 0;
    // As many as a minibatch: before that an update teaches nothing.
    std::size_t const collected = std::max<std::size_t>(24, trial.minibatch);
    constexpr std::size_t Random = 9;
    double const gamma = 0.9;
    double const actorRate = 0.003;
    double const criticRate = 0.01;
    double const targetRate = 0.3;
    std::string const name = "seed " + std::to_string(trial.seed);
    std::ostringstream training;
    training << R"("gamma": 0.9, "environments": 2, "replay_steps": 400, "random_steps": 9, "rollout_steps": )" << collected
             << R"(, "minibatch": )" << trial.minibatch << R"(, "gradient_steps": )" << trial.gradientSteps
             << R"(, "learning_rate": 0.003, "critic_learning_rate": 0.01, "target_rate": 0.3, "initial_temperature": 0.7,
                "entropy_per_action": -0.5, "max_gradient_norm": )" << trial.maximumNorm << R"(, "temperature": ")"
             << (trial.automatic ? "automatic" : "fixed") << R"(", "seed": )" << trial.seed;
    std::string const nodes = Actor(Trunk(Hidden) + StateHead);
    std::mt19937 world(static_cast<std::uint32_t>(trial.seed + 100));
    std::vector<Step> memory;
    Numbers copied;
    if (trial.start != Start::Zero) copied = WriteCopy(Project(TwoGroups, nodes, GroupCritic, R"("seed": 77)", "sac", "", "", folder));
    if (remembers) memory = WriteDemonstrations(Project(TwoGroups, nodes, GroupCritic, "", "sac", "", "", folder), world);
    std::size_t const remembered = memory.size();
    Check(remembered == (remembers ? 7U : 0U), name + ": what is remembered of the demonstrations");
    Project const project(TwoGroups, nodes, GroupCritic, training.str(), "sac", "",
        trial.start == Start::Zero ? ""
            : std::string(R"("policy": "copy.ppokit", "deviation": 0.3, "critic_updates": )") + (held ? "1" : R"(2, "demonstrations": true)"),
        folder);
    SacAlgorithm learner(project.Setup());

    // The generator: the actor, then the first critic, then the second.
    std::mt19937 generator(static_cast<std::uint32_t>(trial.seed));
    ppokit::graph::Graph actorGraph = schema::BuildGraph(project.graphs.actor);
    ppokit::graph::Graph criticGraph = schema::BuildGraph(project.graphs.critic);
    actorGraph.Initialize(generator);
    Check((trial.start == Start::Zero ? Flat(actorGraph) : copied) == Flat(learner.Actor()), name + ": the actor is drawn first, or that of the copy");
    for (std::size_t critic = 0; critic < 2; ++critic)
    {
        criticGraph.Initialize(generator);
        Check(Flat(criticGraph) == Flat(learner.Critic(critic)) && Flat(criticGraph) == Flat(learner.Target(critic)),
            name + ": then the critics, and their targets are copies");
    }
    if (trial.start == Start::Zero) learner.Actor().Parameters().back()->value[0] = static_cast<float>(trial.logStdBias);
    auto const uniform = [&] { return ppokit::heads::UnitUniform<double>(generator); };
    auto const normal = [&] {
        double const first = uniform();
        double const second = uniform();
        return std::sqrt(-2.0 * std::log(1.0 - first)) * std::cos(2.0 * 3.14159265358979323846 * second);
    };

    Numbers actor = Flat(learner.Actor());
    Numbers critics = Both(learner.Critic(0), learner.Critic(1));
    Numbers targets = critics;

    // The collection.
    std::normal_distribution<float> draw;
    while (!learner.Full())
    {
        std::array<Observation, 2> const seen{Observation{draw(world), draw(world)}, Observation{draw(world), draw(world)}};
        std::array<Action, 2> latent{};
        std::array<float const*, 2> const observations{seen[0].data(), seen[1].data()};
        std::array<float*, 2> const actions{latent[0].data(), latent[1].data()};
        std::array<double, 2> unused{};
        learner.DecideAll(observations.data(), actions.data(), unused.data(), unused.data());
        for (std::size_t environment = 0; environment < 2; ++environment)
        {
            Step step;
            step.seen = seen[environment];
            step.next = {draw(world), draw(world)};
            step.reward = draw(world);
            std::size_t const number = memory.size() - remembered;
            step.end = number % 4 == 1 ? StepEnd::Terminated : number % 4 == 2 ? StepEnd::Truncated : StepEnd::Running;
            Policy const policy = PolicyOf(actor, step.seen);
            for (std::size_t axis = 0; axis < Actions; ++axis)
            {
                double const expected = trial.start == Start::Zero && number < Random ? std::atanh(2.0 * uniform() - 1.0)
                                                        : policy.mean[axis] + std::exp(policy.logStd[axis]) * normal();
                Check(std::abs(latent[environment][axis] - expected) < 1e-5 * (1.0 + std::abs(expected)),
                    name + ": the action of step " + std::to_string(number));
                step.action.push_back(std::tanh(static_cast<double>(latent[environment][axis])));
            }
            AlgorithmStep taken;
            taken.observation = step.seen.data();
            taken.action = latent[environment].data();
            taken.reward = step.reward;
            taken.end = step.end;
            if (step.end != StepEnd::Terminated) taken.nextValue = learner.Value(step.next.data(), environment);
            learner.Append(taken, environment);
            memory.push_back(step);
        }
    }
    Check(memory.size() == remembered + collected, name + ": the steps of an update");

    // The update.
    Numbers logTemperature{std::log(0.7)};
    ReferenceAdam actorAdam;
    ReferenceAdam criticAdam;
    ReferenceAdam temperatureAdam;
    double const batch = static_cast<double>(trial.minibatch);
    double criticLosses = 0.0;
    double actorLosses = 0.0;
    double entropies = 0.0;
    double values = 0.0;
    double squaredErrors = 0.0;
    double actorNorms = 0.0;
    double criticNorms = 0.0;
    Numbers goals;
    for (std::size_t round = 0; round < teaching + trial.gradientSteps; ++round)
    {
        // The critics alone: nothing of these steps is reported.
        bool const teaches = round < teaching;
        std::vector<Step const*> steps;
        for (std::size_t row = 0; row < trial.minibatch; ++row)
            steps.push_back(&memory[static_cast<std::size_t>(uniform() * static_cast<double>(memory.size()))]);
        Numbers noise(trial.minibatch * Actions);
        Numbers nextNoise(trial.minibatch * Actions);
        for (double& value : noise) value = normal();
        for (double& value : nextNoise) value = normal();

        double const alpha = trial.automatic ? std::exp(logTemperature[0]) : 0.7;
        double meanLogProbability = 0.0;
        Numbers worth;
        for (std::size_t row = 0; row < trial.minibatch; ++row)
        {
            meanLogProbability += Draw(actor, steps[row]->seen, &noise[row * Actions]).logProbability / batch;
            worth.push_back(static_cast<float>(steps[row]->reward));
            if (steps[row]->end == StepEnd::Terminated) continue;
            Drawn const next = Draw(actor, steps[row]->next, &nextNoise[row * Actions]);
            worth.back() += gamma * (Lowest(targets, steps[row]->next, next.action) - alpha * next.logProbability);
        }
        if (!teaches) entropies -= meanLogProbability;
        auto const criticLoss = [&](Numbers const& parameters) {
            double loss = 0.0;
            for (std::size_t row = 0; row < trial.minibatch; ++row)
            {
                for (std::size_t const at : {std::size_t{0}, parameters.size() / 2})
                    loss += 0.5 * std::pow(ValueOf(parameters, at, steps[row]->seen, steps[row]->action) - worth[row], 2) / batch;
            }
            return loss;
        };
        auto const actorLoss = [&](Numbers const& parameters) {
            double loss = 0.0;
            for (std::size_t row = 0; row < trial.minibatch; ++row)
            {
                Drawn const drawn = Draw(parameters, steps[row]->seen, &noise[row * Actions]);
                loss += (alpha * drawn.logProbability - Lowest(critics, steps[row]->seen, drawn.action)) / batch;
            }
            return loss;
        };
        auto const descend = [&](Numbers& parameters, std::function<double(Numbers const&)> const& loss, ReferenceAdam& adam,
                                 double rate) {
            Numbers gradient = Gradient(parameters, loss);
            double const scale = trial.maximumNorm > 0.0 ? std::min(1.0, trial.maximumNorm / (Norm(gradient) + 1e-6)) : 1.0;
            for (double& value : gradient) value *= scale;
            double const norm = Norm(gradient) / scale;
            adam.Step(parameters, gradient, rate);
            return norm;
        };
        auto const follow = [&] {
            for (std::size_t index = 0; index < targets.size(); ++index)
                targets[index] = (1.0 - targetRate) * targets[index] + targetRate * critics[index];
        };
        if (teaches)
        {
            descend(critics, criticLoss, criticAdam, criticRate);
            follow();
            continue;
        }
        for (std::size_t row = 0; row < trial.minibatch; ++row)
        {
            goals.push_back(worth[row]);
            for (std::size_t const at : {std::size_t{0}, critics.size() / 2})
            {
                double const value = ValueOf(critics, at, steps[row]->seen, steps[row]->action);
                values += value;
                squaredErrors += (value - worth[row]) * (value - worth[row]);
            }
        }
        if (trial.automatic && !held) temperatureAdam.Step(logTemperature, {-(meanLogProbability - 0.5 * Actions)}, criticRate);
        criticLosses += criticLoss(critics);
        criticNorms += descend(critics, criticLoss, criticAdam, criticRate);
        if (!held)
        {
            actorLosses += actorLoss(actor);
            actorNorms += descend(actor, actorLoss, actorAdam, actorRate);
        }
        follow();
    }

    auto const statistics = learner.Update();
    double const rounds = static_cast<double>(trial.gradientSteps);
    auto const close = [&](double found, double expected, char const* what) {
        Check(std::abs(found - expected) < 2e-5 * (1.0 + std::abs(expected)),
            name + ": " + what + ": " + std::to_string(found) + " for " + std::to_string(expected));
    };
    close(statistics.valueLoss, criticLosses / rounds, "the loss of the critics");
    close(statistics.policyLoss, actorLosses / rounds, "the loss of the actor");
    close(statistics.entropy, entropies / rounds, "the entropy");
    double const answers = 2.0 * static_cast<double>(goals.size());
    double goal = 0.0;
    for (double const one : goals) goal += one / static_cast<double>(goals.size());
    double variance = 0.0;
    for (double const one : goals) variance += (one - goal) * (one - goal) / static_cast<double>(goals.size());
    close(statistics.valueMean, values / answers, "the mean action value");
    close(statistics.explainedVariance, 1.0 - squaredErrors / answers / variance, "the explained variance");
    close(statistics.actorGradientNorm, actorNorms / rounds, "the gradient norm of the actor, before its limit");
    close(statistics.criticGradientNorm, criticNorms / rounds, "the gradient norm of the critics, before its limit");
    close(statistics.entropyCoefficient, trial.automatic ? std::exp(logTemperature[0]) : 0.7, "the temperature");
    // A step of Adam moves by about its rate: 1 % of that tells any other formula.
    double const actorDistance = Distance(Flat(learner.Actor()), actor);
    double const criticDistance = Distance(Both(learner.Critic(0), learner.Critic(1)), critics);
    double const targetDistance = Distance(Both(learner.Target(0), learner.Target(1)), targets);
    Check(actorDistance < 0.01 * actorRate, name + ": the actor: " + std::to_string(actorDistance / actorRate) + " of its rate");
    Check(criticDistance < 0.01 * criticRate, name + ": the critics: " + std::to_string(criticDistance / criticRate) + " of their rate");
    Check(targetDistance < 0.01 * criticRate, name + ": the targets: " + std::to_string(targetDistance / criticRate) + " of the rate");
}

/** A full memory forgets its oldest step: each slot keeps the action, the reward and the states of one step. */
void FullMemoryKeepsWholeSteps()
{
    constexpr std::size_t Capacity = 3;
    ppokit::algorithms::ReplayMemory memory(Capacity, 1, 1, 2);
    for (int step = 0; step < 8; ++step)
    {
        float const number = static_cast<float>(step);
        float const following = number + 1.F;
        std::array<float, 2> const action{10.F * number, 10.F * number + 1.F};
        memory.Add(0, &number, action.data(), 100.F * number, &following);
    }
    std::vector<int> kept;
    for (std::size_t slot = 0; slot < memory.Size(); ++slot)
    {
        float const number = *memory.Observation(slot);
        kept.push_back(static_cast<int>(number));
        Check(memory.Values(slot)[0] == 10.F * number && memory.Values(slot)[1] == 10.F * number + 1.F
                && memory.Reward(slot) == 100.F * number && *memory.Following(slot) == number + 1.F,
            "a full memory: the step of slot " + std::to_string(slot) + " is whole");
    }
    std::sort(kept.begin(), kept.end());
    Check(kept == std::vector<int>{5, 6, 7}, "a full memory keeps the last steps");
}

// --- Learning, files -----------------------------------------------------------------------------

constexpr char OneAction[] = R"("push": {"head": "gaussian", "names": ["force"], "bounds": [0, 10], "map": "tanh"})";

/** One step per episode, worth more as the action comes near half the first number seen. */
void Collect(SingleAgentAlgorithm& learner, std::mt19937& world)
{
    std::uniform_real_distribution<float> draw(-1.F, 1.F);
    while (!learner.Full())
    {
        for (std::size_t environment = 0; environment < learner.Environments(); ++environment)
        {
            Observation const seen{draw(world), draw(world)};
            float latent = 0.F;
            double unused = 0.0;
            learner.Decide(seen.data(), &latent, unused, unused, environment);
            AlgorithmStep step;
            step.observation = seen.data();
            step.action = &latent;
            step.end = StepEnd::Terminated;
            step.reward = -4.0 * std::pow(std::tanh(latent) - 0.5 * seen[0], 2);
            learner.Append(step, environment);
        }
    }
}

std::string Text(fs::path const& file)
{
    std::ifstream in(file, std::ios::binary);
    std::stringstream content;
    content << in.rdbuf();
    return content.str();
}

std::string Bytes(fs::path const& file)
{
    std::string const text = Text(file);
    // The header holds the time of the save.
    return text.substr(text.find('\n') + 1);
}

Project Pushes(std::string const& training)
{
    return Project(OneAction, Actor(Trunk(32, "relu") + StateHead), PlainCritic, training);
}

void LearnsAndResumes(fs::path const& folder)
{
    Project const project = Pushes(R"("rollout_steps": 64, "environments": 2, "random_steps": 200, "gradient_steps": 64,
        "minibatch": 64, "learning_rate": 0.003, "critic_learning_rate": 0.003, "replay_steps": 5000)");
    auto const identity = schema::ArtifactIdentityOf(project.task, project.graphs);
    SacAlgorithm learner(project.Setup());
    std::mt19937 world(5);
    std::string const start = [&] {
        learner.SaveTraining(folder / "start.ppokit", identity);
        return Bytes(folder / "start.ppokit");
    }();
    for (int update = 0; update < 25; ++update)
    {
        Collect(learner, world);
        auto const statistics = learner.Update();
        // 200 random steps, 64 per update: the fourth one learns.
        Check((statistics.valueLoss == 0.0) == (update < 3), "an update teaches nothing before the memory holds random_steps");
        if (update != 2) continue;
        learner.SavePolicy(folder / "third.ppokit", identity);
        Check(start.rfind(Bytes(folder / "third.ppokit"), 0) == 0 && learner.Updates() == 3, "but it counts");
    }
    double worst = 0.0;
    for (float const seen : {-0.8F, -0.3F, 0.2F, 0.7F})
    {
        Observation const observation{seen, 0.1F};
        float latent = 0.F;
        learner.Best(observation.data(), &latent);
        worst = std::max(worst, std::abs(std::tanh(static_cast<double>(latent)) - 0.5 * seen));
    }
    Check(worst < 0.12, "it learns the action that pays: " + std::to_string(worst) + " away");
    Check(learner.Temperature() < 0.5, "and its temperature goes down");

    // Sessions too short to play random_steps: each one is a resume, whose memory starts empty.
    fs::path const played = folder / "short.ppokit";
    {
        SacAlgorithm first(project.Setup());
        Numbers const before = Flat(first.Actor());
        for (int session = 0; session < 3; ++session)
        {
            SacAlgorithm next(project.Setup());
            if (session != 0) next.LoadTraining(played, identity);
            for (int update = 0; update < 2; ++update)
            {
                Collect(next, world);
                bool const learned = next.Update().valueLoss != 0.0;
                Check(learned == (session != 0), "short sessions: only the first one waits for random_steps");
            }
            next.SaveTraining(played, identity);
            if (session == 2) Check(Flat(next.Actor()) != before, "short sessions learn");
        }
    }

    // A minibatch larger than an update: a session waits for it, and what is announced is what happens.
    {
        Project const large = Pushes(R"("rollout_steps": 16, "random_steps": 100, "gradient_steps": 2, "minibatch": 40, "replay_steps": 5000)");
        auto const filling = [&](SacAlgorithm& session) {
            std::size_t updates = 0;
            for (Collect(session, world); session.Update().valueLoss == 0.0; Collect(session, world)) ++updates;
            return updates;
        };
        SacAlgorithm fresh(large.Setup());
        fresh.SaveTraining(played, identity);
        SacAlgorithm session(large.Setup());
        session.LoadTraining(played, identity);
        auto const& plan = large.Setup().plan;
        Check(filling(fresh) == 6 && plan.UpdatesBeforeLearning(false, 0) == 6, "a new training waits for random_steps");
        Check(filling(session) == 2 && plan.UpdatesBeforeLearning(true, 0) == 2, "a resume waits for a minibatch");
        Check(plan.UpdatesBeforeLearning(true, 7) == 2 && plan.UpdatesBeforeLearning(true, 40) == 0 && plan.UpdatesBeforeLearning(false, 50) == 3,
            "what the demonstrations bring is counted");
    }

    learner.SaveTraining(folder / "a.ppokit", identity);
    learner.SavePolicy(folder / "policy.ppokit", identity);
    SacAlgorithm resumed(project.Setup());
    SacAlgorithm again(project.Setup());
    resumed.LoadTraining(folder / "a.ppokit", identity);
    again.LoadTraining(folder / "a.ppokit", identity);
    resumed.SaveTraining(folder / "b.ppokit", identity);
    Check(resumed.Updates() == 25 && Bytes(folder / "a.ppokit") == Bytes(folder / "b.ppokit"), "a load gives back what was saved");
    // It explores with its policy, not at random: the first actions of both learners are the same.
    Observation const seen{0.5F, 0.5F};
    float one = 0.F;
    float two = 0.F;
    double unused = 0.0;
    learner.Decide(seen.data(), &one, unused, unused, 0);
    resumed.Decide(seen.data(), &two, unused, unused, 0);
    Check(one == two, "a resumed training explores with its policy");
    resumed.LoadTraining(folder / "a.ppokit", identity);
    std::mt19937 other = world;
    for (int update = 0; update < 5; ++update)
    {
        Collect(resumed, world);
        Collect(again, other);
        Check(resumed.Update().valueLoss != 0.0, "and learns again from the first minibatch");
        (void)again.Update();
    }
    resumed.SaveTraining(folder / "b.ppokit", identity);
    again.SaveTraining(folder / "c.ppokit", identity);
    Check(Bytes(folder / "b.ppokit") == Bytes(folder / "c.ppokit"), "two resumed trainings are the same training");

    // What evaluation, viewer and export open: the actor, beside a critic that values an action.
    ppokit::graph::GraphLearnerCore player(schema::BuildGraph(project.graphs.actor), schema::BuildGraph(project.graphs.critic),
        schema::MakePolicyLayout(project.graphs, project.task), project.plan.Settings(), Inputs, 1);
    learner.Best(seen.data(), &one);
    for (char const* const file : {"policy.ppokit", "a.ppokit"})
    {
        player.LoadPolicy(folder / file, identity);
        player.Mean(seen.data(), &two);
        Check(one == two, std::string(file) + " is a policy for the other tools");
    }
    Refuses([&] { player.LoadTraining(folder / "a.ppokit", identity); }, "another algorithm", "PPO does not continue SAC");
    player.SaveTraining(folder / "ppo.ppokit", identity);
    Refuses([&] { resumed.LoadTraining(folder / "ppo.ppokit", identity); }, "another algorithm", "SAC does not continue PPO");
}

/** A file cut anywhere, or with a number that is none, is refused and changes nothing. */
/** A training that goes on from a copy: its files say everything, but the memory, where the demonstrations come back. */
void ImprovedTrainingResumes(fs::path const& folder)
{
    fs::create_directories(folder);
    std::string const settings = R"("rollout_steps": 16, "environments": 1, "random_steps": 0, "gradient_steps": 4, "minibatch": 8)";
    std::string const nodes = Actor(Trunk(Hidden) + StateHead);
    std::mt19937 world(5);
    (void)WriteCopy(Project(TwoGroups, nodes, GroupCritic, "", "sac", "", "", folder));
    (void)WriteDemonstrations(Project(TwoGroups, nodes, GroupCritic, "", "sac", "", "", folder), world);
    Project const project(TwoGroups, nodes, GroupCritic, settings, "sac", "", R"("policy": "copy.ppokit", "demonstrations": true)", folder);
    auto const identity = schema::ArtifactIdentityOf(project.task, project.graphs);
    auto const play = [](SingleAgentAlgorithm& learner, std::mt19937 game) {
        std::normal_distribution<float> draw;
        while (!learner.Full())
        {
            Observation const seen{draw(game), draw(game)};
            Action latent{};
            double unused = 0.0;
            learner.Decide(seen.data(), latent.data(), unused, unused, 0);
            AlgorithmStep step;
            step.observation = seen.data();
            step.action = latent.data();
            step.end = StepEnd::Terminated;
            step.reward = draw(game);
            learner.Append(step, 0);
        }
        (void)learner.Update();
    };
    SacAlgorithm first(project.Setup());
    play(first, std::mt19937(1));
    first.SaveTraining(folder / "one", identity);
    // The same file, continued twice, and once over a learner that already played: the same training.
    SacAlgorithm second(project.Setup());
    second.LoadTraining(folder / "one", identity);
    play(second, std::mt19937(2));
    second.SaveTraining(folder / "two", identity);
    first.LoadTraining(folder / "one", identity);
    Check(first.Remembered() == 7, "a resume forgets what was played and remembers the demonstrations again");
    play(first, std::mt19937(2));
    first.SaveTraining(folder / "again", identity);
    Check(Bytes(folder / "two") == Bytes(folder / "again"), "a training from a copy resumes with its demonstrations, and them alone");
    Check(Bytes(folder / "one") != Bytes(folder / "two"), "and learns");

    // From the copy alone: the critics learn alone for two updates that learn, a resume and its empty memory included.
    std::string const filling = R"("rollout_steps": 16, "environments": 1, "random_steps": 40, "gradient_steps": 4, "minibatch": 8)";
    Project const alone(TwoGroups, nodes, GroupCritic, filling, "sac", "", R"("policy": "copy.ppokit", "critic_updates": 2)", folder);
    auto const updatesHeld = [&](int resumeAt) {
        auto learner = std::make_unique<SacAlgorithm>(alone.Setup());
        Numbers const copied = Flat(learner->Actor());
        for (int update = 1; update <= 20; ++update)
        {
            play(*learner, std::mt19937(static_cast<std::uint32_t>(update)));
            if (Flat(learner->Actor()) != copied) return update;
            if (update != resumeAt) continue;
            learner->SaveTraining(folder / "early", identity);
            learner = std::make_unique<SacAlgorithm>(alone.Setup());
            learner->LoadTraining(folder / "early", identity);
        }
        return 0;
    };
    Check(updatesHeld(0) == 5, "two updates fill the memory, two teach the critics, the fifth moves the actor");
    Check(updatesHeld(2) == 5, "a resume while the memory fills waits for a minibatch alone, then two for the critics");
    // Four times more steps per update after a resume: an actor that learns goes on.
    std::string slower = filling;
    slower.replace(slower.find("\"gradient_steps\": 4"), 19, "\"gradient_steps\": 1");
    SacAlgorithm started(Project(TwoGroups, nodes, GroupCritic, slower, "sac", "", R"("policy": "copy.ppokit", "critic_updates": 2)", folder).Setup());
    for (int update = 1; update <= 5; ++update) play(started, std::mt19937(static_cast<std::uint32_t>(update)));
    started.SaveTraining(folder / "early", identity);
    SacAlgorithm faster(alone.Setup());
    faster.LoadTraining(folder / "early", identity);
    Numbers const learned = Flat(faster.Actor());
    for (int update = 6; update <= 8; ++update) play(faster, std::mt19937(static_cast<std::uint32_t>(update)));
    Check(Flat(faster.Actor()) != learned, "an actor that has started to learn is not held again");
    Check(updatesHeld(3) == 5, "a resume after one update of the critics: one is left");
}

void RefusedStarts(fs::path const& folder)
{
    fs::create_directories(folder / "demonstrations");
    std::string const nodes = Actor(Trunk(Hidden) + StateHead);
    auto const start = [&](std::string const& improve, std::string const& settings = "") {
        return [=] { SacAlgorithm const learner(Project(TwoGroups, nodes, GroupCritic, settings, "sac", "", improve, folder).Setup()); };
    };
    Refuses(start(R"("policy": "copy.ppokit")"), "ppokit-run improve puts the copy there", "a copy that is not there");
    Project const other(TwoGroups, Actor(Trunk(Hidden + 1) + StateHead), GroupCritic, "", "sac", "", "", folder);
    SacAlgorithm(other.Setup()).SavePolicy(folder / "copy.ppokit", schema::ArtifactIdentityOf(other.task, other.graphs));
    Refuses(start(R"("policy": "copy.ppokit")"), "copy.ppokit", "the copy of another network");
    Refuses(start(R"("demonstrations": true)"), "no demonstration to learn from", "no demonstration");
    std::string const header = ppokit::demonstrations::HeaderLine(other.task);
    std::ofstream(folder / "demonstrations" / "mine.csv", std::ios::binary) << header << "\n1,0,0,0,0,0\n1,0,0,0,0,0\n";
    Refuses(start(R"("demonstrations": true)"), "no columns \"reward\" and \"end\"", "demonstrations without rewards");
    std::ofstream many(folder / "demonstrations" / "mine.csv", std::ios::binary);
    many << header << ",reward,end\n";
    for (int line = 0; line < 9; ++line) many << "1,0,0,0,0,0,1,0\n";
    many.close();
    auto const refusedLines = [&](std::string const& text, std::string const& reason, std::string const& what) {
        std::ofstream(folder / "demonstrations" / "mine.csv", std::ios::binary) << header << ",reward,end\n" << text;
        Refuses(start(R"("demonstrations": true)"), reason, what);
        Project const copying(TwoGroups, nodes, GroupCritic, "", "sac", "", "", folder);
        Check(ppokit::demonstrations::LoadDemonstrations(folder, copying.task).Lines() == 3, what + ": a copy still reads them");
    };
    refusedLines("1,0,0,0,0,0,1,0\n1,0,0,0,0,0,1,1\n1,0,0,0,0,0,1,0\n", "line 4: the line before ended the game", "a game that goes on after its end");
    refusedLines("1,0,0,0,0,0,1,0\n1,0,0,0,0,0,1,no\n2,0,0,0,0,0,1,0\n", "line 3: end: 'no'", "an end that is neither 0 nor 1");
    refusedLines("1,0,0,0,0,0,,0\n1,0,0,0,0,0,1,0\n2,0,0,0,0,0,1,0\n", "line 2: reward: ''", "a reward that is missing");
    Project shaped(TwoGroups, nodes, GroupCritic, "", "sac", "", R"("demonstrations": true)", folder);
    shaped.task.rewards[0].potential = true;
    Refuses([&] { SacAlgorithm const learner(shaped.Setup()); }, "Right is a potential", "rewards that a training pays otherwise");
    Refuses([&] { (void)ppokit::algorithms::MakeTeam(Project(TwoGroups, nodes, GroupCritic, "", "ppo", "", R"("policy": "a")", folder).Setup()); },
        "a team does not go on from a copy", "a team");

    // The deviation asked is beyond the limits of the head: at the limit, it can still learn.
    std::string const narrow = Actor(Trunk(Hidden) + R"("head": {"type": "gaussian_head", "log_std": "state", "log_std_min": -1, "log_std_max": 2})");
    (void)WriteCopy(Project(TwoGroups, narrow, GroupCritic, "", "sac", "", "", folder));
    Numbers const limited = Flat(SacAlgorithm(Project(TwoGroups, narrow, GroupCritic, "", "sac", "", R"("policy": "copy.ppokit")", folder).Setup()).Actor());
    Check(limited.back() == -1.0, "a deviation of 0.2 stops at the limit of the head: " + std::to_string(limited.back()));

    std::ofstream again(folder / "demonstrations" / "mine.csv", std::ios::binary);
    again << header << ",reward,end\n";
    for (int line = 0; line < 9; ++line) again << "1,0,0,0,0,0,1,0\n";
    again.close();
    Refuses(start(R"("demonstrations": true)", R"("replay_steps": 8, "minibatch": 2)"), "raise it", "a memory too small for them");
    start(R"("demonstrations": true)")();
    for (auto const& [improve, reason] : {std::pair<std::string, std::string>{"", ""}, {R"("demonstrations": false)", "set \"policy\""},
             {R"("policy": "")", "expected the name"}, {R"("policy": "a", "deviation": 0)", "is outside"},
             {R"("policy": "a", "critic_updates": 1.5)", "whole number"}, {R"("policy": "a", "polices": 1)", "polices"}})
    {
        if (improve.empty()) continue;
        Refuses(start(improve), reason, "improve {" + improve + "}");
    }
    Refuses([&] { (void)schema::ParseTrainingPlan(R"({"schema": "ppokit.train/1", "improve": {"policy": "a", "demonstrations": true}})", "t"); },
        "PPO learns from what it has just played", "PPO with demonstrations");
    for (char const* const algorithm : {"dqn", "imitation", "mappo"})
    {
        Refuses([&] {
            (void)schema::ParseTrainingPlan(
                std::string(R"({"schema": "ppokit.train/1", "algorithm": ")") + algorithm + R"(", "improve": {"policy": "a"}})", "t");
        }, "does not go on from a copy", algorithm);
    }
}

void DamagedFiles(fs::path const& folder)
{
    Project const project = Pushes(R"("rollout_steps": 16, "random_steps": 0, "gradient_steps": 2, "minibatch": 16)");
    auto const identity = schema::ArtifactIdentityOf(project.task, project.graphs);
    SacAlgorithm learner(project.Setup());
    std::mt19937 world(5);
    Collect(learner, world);
    (void)learner.Update();
    learner.SaveTraining(folder / "good.ppokit", identity);
    std::string const good = Text(folder / "good.ppokit");
    SacAlgorithm other(project.Setup());
    other.SaveTraining(folder / "other.ppokit", identity);
    std::string const before = Bytes(folder / "other.ppokit");
    for (std::string const section : {"actor", "sac_critic1", "sac_critic2", "sac_target1", "sac_target2", "sac_log_temperature",
             "sac_actor_adam", "sac_critic_adam", "sac_temperature_adam", "rng"})
    {
        std::size_t const at = good.find('\n' + section);
        Check(at != std::string::npos, "the section " + section);
        std::size_t const numbers = good.find('\n', at + 1);
        for (std::string const& damaged : {good.substr(0, at + 1), good.substr(0, numbers + 4),
                 good.substr(0, at + 1) + "x" + good.substr(at + 1), good.substr(0, numbers + 1) + "nan " + good.substr(numbers + 1)})
        {
            std::ofstream(folder / "damaged.ppokit", std::ios::binary) << damaged;
            Refuses([&] { other.LoadTraining(folder / "damaged.ppokit", identity); }, "damaged.ppokit", "damaged in " + section);
        }
    }
    std::ofstream(folder / "damaged.ppokit", std::ios::binary) << good << "more";
    Refuses([&] { other.LoadTraining(folder / "damaged.ppokit", identity); }, "damaged.ppokit", "something after the end");
    other.SaveTraining(folder / "other.ppokit", identity);
    Check(Bytes(folder / "other.ppokit") == before, "a refused file changes nothing");
}

/** An update that fails changes nothing: the file saved after it is the one saved before the collection. */
void FailedUpdateIsUndone(fs::path const& folder)
{
    Project const project = Pushes(R"("rollout_steps": 8, "random_steps": 0, "replay_steps": 64, "minibatch": 8, "gradient_steps": 40)");
    auto const identity = schema::ArtifactIdentityOf(project.task, project.graphs);
    SacAlgorithm learner(project.Setup());
    std::mt19937 world(5);
    Collect(learner, world);
    (void)learner.Update();
    learner.SaveTraining(folder / "before.ppokit", identity);
    for (int step = 0; step < 8; ++step)
    {
        Observation const seen{0.5F, 0.5F};
        float latent = 0.F;
        double unused = 0.0;
        learner.Decide(seen.data(), &latent, unused, unused, 0);
        AlgorithmStep taken;
        taken.observation = seen.data();
        taken.action = &latent;
        taken.reward = step == 7 ? 3e38 : 0.0;
        taken.end = StepEnd::Terminated;
        learner.Append(taken, 0);
    }
    // The large reward is drawn after some steps: the networks have moved by then.
    Refuses([&] { (void)learner.Update(); }, "PPOKit", "a reward too large for the critics");
    learner.SaveTraining(folder / "after.ppokit", identity);
    Check(learner.UpdateFailed() && learner.Updates() == 1 && Bytes(folder / "before.ppokit") == Bytes(folder / "after.ppokit"),
        "a failed update leaves the last good networks");
}

/** Once its replay memory is full, a training allocates nothing. */
void NothingIsAllocated()
{
    Project const project = Pushes(R"("rollout_steps": 64, "environments": 2, "random_steps": 32, "replay_steps": 100, "minibatch": 40,
        "gradient_steps": 3, "max_gradient_norm": 1)");
    SacAlgorithm learner(project.Setup());
    std::mt19937 world(5);
    for (int update = 0; update < 4; ++update)
    {
        Collect(learner, world);
        (void)learner.Update();
    }
    long const before = allocations;
    Collect(learner, world);
    long const collected = allocations;
    (void)learner.Update();
    long const updated = allocations;
    Check(collected == before, "a collection allocates nothing: " + std::to_string(collected - before));
    Check(updated == collected, "an update allocates nothing: " + std::to_string(updated - collected));
}

/** What a short training saves, with the threads given. */
std::string Trained(fs::path const& folder, std::size_t threads)
{
    // 300 rows: more than a pass of the networks.
    Project const project(TwoGroups, Actor(Trunk(96, "relu") + StateHead), PlainCritic, R"("rollout_steps": 320, "environments": 5,
        "random_steps": 40, "minibatch": 300, "gradient_steps": 3, "max_gradient_norm": 0.5)");
    auto const identity = schema::ArtifactIdentityOf(project.task, project.graphs);
    SacAlgorithm learner(project.Setup());
    ppokit::runtime::UpdateThreads shared(threads);
    learner.SetParallel(threads > 1 ? &shared : nullptr);
    std::mt19937 world(3);
    std::normal_distribution<float> draw;
    for (int update = 0; update < 2; ++update)
    {
        while (!learner.Full())
        {
            for (std::size_t environment = 0; environment < 5; ++environment)
            {
                Observation const seen{draw(world), draw(world)};
                Observation const next{draw(world), draw(world)};
                Action latent{};
                double unused = 0.0;
                learner.Decide(seen.data(), latent.data(), unused, unused, environment);
                AlgorithmStep step;
                step.observation = seen.data();
                step.action = latent.data();
                step.reward = draw(world);
                step.nextValue = learner.Value(next.data(), environment);
                learner.Append(step, environment);
            }
        }
        (void)learner.Update();
    }
    fs::path const file = folder / ("threads" + std::to_string(threads) + ".ppokit");
    learner.SaveTraining(file, identity);
    return Bytes(file);
}

std::string Fingerprint(std::string const& text)
{
    std::uint64_t hash = 1469598103934665603ULL;
    for (char const letter : text) hash = (hash ^ static_cast<unsigned char>(letter)) * 1099511628211ULL;
    return std::to_string(hash);
}

/** This program again, whose kernels are those of PPOKIT_SIMD: they are chosen once per process. */
std::string FingerprintAt(std::string const& program, std::string const& level)
{
#ifdef _WIN32
    _putenv_s("PPOKIT_SIMD", level.c_str());
    FILE* const pipe = _popen(("\"\"" + program + "\" --fingerprint\"").c_str(), "r");
#else
    setenv("PPOKIT_SIMD", level.c_str(), 1);
    FILE* const pipe = popen(("'" + program + "' --fingerprint").c_str(), "r");
#endif
    std::string answer;
    for (int letter = pipe != nullptr ? std::fgetc(pipe) : EOF; letter != EOF; letter = std::fgetc(pipe))
    {
        if (letter >= '0' && letter <= '9') answer += static_cast<char>(letter);
    }
#ifdef _WIN32
    if (pipe != nullptr) _pclose(pipe);
#else
    if (pipe != nullptr) pclose(pipe);
#endif
    return answer;
}

void SameBits(fs::path const& folder, std::string const& program)
{
    std::string const alone = Trained(folder, 1);
    Check(alone == Trained(folder, 4), "the same bits on 1 and 4 threads");
    for (char const* const level : {"baseline", "avx2"})
        Check(Fingerprint(alone) == FingerprintAt(program, level), std::string("the same bits with the instructions ") + level);
}

void Refusals()
{
    std::string const actor = Actor(Trunk(Hidden) + StateHead);
    auto const refuses = [](Project const& project, std::string const& expected, std::string const& what) {
        Refuses([&] { SacAlgorithm const refused(project.Setup()); }, expected, what);
    };
    refuses({R"("push": {"head": "gaussian", "names": ["force"]})", actor, PlainCritic, ""},
        "\"map\": \"tanh\" in task.json: actions.push", "a clipped action");
    refuses({R"("push": {"head": "bernoulli", "names": ["go"]})", Actor(Trunk(Hidden) + R"("head": {"type": "bernoulli_head"})"),
                PlainCritic, ""}, "continuous actions: task.json: actions.push", "a yes or no action");
    std::string const stateCritic = R"("nodes": {"in": {"type": "input", "from": "observation.seen"}, "value": {"type": "value"}},
        "edges": [["in", "value"]])";
    refuses({OneAction, actor, stateCritic, ""}, "\"from\": \"action\"", "a critic without the action");
    refuses({OneAction, Actor(Trunk(Hidden) + R"("head": {"type": "gaussian_head", "log_std": "parameter"})"), PlainCritic, ""},
        "\"log_std\": \"state\"", "one deviation for every state");
    refuses({OneAction, Actor(R"("memory": {"type": "gru", "width": 4}, )" + std::string(StateHead),
                 R"(["in", "memory"], ["memory", "head"])"), PlainCritic, ""}, "memory", "a network with a memory");
    refuses({OneAction, actor, PlainCritic, "", "sac", R"(, "normalize": "running")"}, "\"running\"", "statistics that move");

    // The reason that nothing can repair comes first: "tanh" would not make this action learnable.
    Project partial(R"("push": {"head": "gaussian", "names": ["force"]})", actor, PlainCritic, "");
    partial.task.activities.push_back({"force", 0, 0, schema::ActivityTest::Above, 0.0});
    refuses(partial, "active only in some states", "an action that is off in some states");

    Project const project(OneAction, actor, PlainCritic, R"("rollout_steps": 2)");
    SacAlgorithm learner(project.Setup());
    Observation const seen{1.F, 0.F};
    float action = 0.F;
    AlgorithmStep step;
    step.observation = seen.data();
    step.action = &action;
    Refuses([&] { learner.Append(step, 0); }, "needs Value", "a step without what followed it");
    Refuses([&] { learner.Append(step, 1); }, "environment 1 of 1", "an environment that does not exist");
    Refuses([&] { (void)learner.Update(); }, "requires every step", "an update before its steps");
    action = std::numeric_limits<float>::infinity();
    Refuses([&] { learner.Append(step, 0); }, "non-finite action", "an infinite action");

    // PPO values states: it says so, naming the input. DQN has no critic.
    Project const ppo(OneAction, actor, PlainCritic, "", "ppo");
    Refuses([&] { (void)ppokit::algorithms::MakeSingleAgent(ppo.Setup()); }, "network.json: critic.nodes.act.from", "PPO with this critic");
    Project const dqn(R"("move": {"head": "categorical", "names": ["direction"], "categories": 3})",
        Actor(Trunk(Hidden) + R"("head": {"type": "categorical_head"})"), PlainCritic, "", "dqn");
    Check(ppokit::algorithms::MakeSingleAgent(dqn.Setup())->StepsPerUpdate() > 0, "DQN ignores the critic");

    auto const plan = [](std::string const& text) {
        return schema::ParseTrainingPlan("{\"schema\": \"ppokit.train/1\", " + text + "}", "training.json");
    };
    Refuses([&] { (void)plan(R"("algorithm": "sac", "sac": {"target_rat": 1})"); }, "did you mean 'target_rate'?", "a typo");
    Refuses([&] { (void)plan(R"("sac": {"gamma": 0.5})"); }, "\"algorithm\": \"sac\"", "parameters nothing reads");
    Refuses([&] { (void)plan(R"("algorithm": "sac", "sac": {"rollout_steps": 10, "environments": 3})"); }, "sac.environments",
        "environments that do not share the steps");
    Refuses([&] { (void)plan(R"("algorithm": "sac", "sac": {"replay_steps": 100})"); }, "sac.replay_steps",
        "a memory smaller than a minibatch");
    schema::TrainingPlan const read = plan(R"("algorithm": "sac", "sac": {"gamma": 0.5, "temperature": "fixed", "seed": 7})");
    Check(read.Sac() && read.Settings().gamma == 0.5 && read.Settings().seed == 7 && !read.sac.AutomaticTemperature(), "what the file says");
}

/** The command of "map": "tanh": between the bounds, whatever the latent value. */
void Commands()
{
    Project const project(TwoGroups, Actor(Trunk(Hidden) + StateHead), GroupCritic, "");
    schema::ActionCommands const commands(project.task);
    std::vector<float> buffer;
    std::vector<float> const latent{0.5F, -30.F, 0.F, 30.F, -0.25F, 1.F};
    float const* const command = commands.Of(latent.data(), 2, buffer);
    std::vector<double> const expected{-2.0 + 8.0 * (std::tanh(0.5) + 1.0) / 2.0, -2.0, 0.0, 6.0,
        -2.0 + 8.0 * (std::tanh(-0.25) + 1.0) / 2.0, std::tanh(1.0)};
    for (std::size_t index = 0; index < expected.size(); ++index)
        Check(std::abs(command[index] - expected[index]) < 1e-6, "the command " + std::to_string(index));
    Check(command[1] == -2.F && command[3] == 6.F, "the bounds themselves at the ends");
}

} // namespace

int main(int count, char** arguments)
{
    bool const fingerprint = count > 1 && std::string(arguments[1]) == "--fingerprint";
    fs::path const folder = fs::temp_directory_path() / (fingerprint ? "ppokit_sac_tests_bits" : "ppokit_sac_tests");
    fs::create_directories(folder);
    try
    {
        if (fingerprint)
        {
            std::cout << Fingerprint(Trained(folder, 1)) << '\n';
        }
        else
        {
            UpdateFollowsTheFormulas({1, 6, 1, true, 0.0, 0.1}, folder);
            UpdateFollowsTheFormulas({2, 6, 4, true, 0.0, 0.1}, folder);
            UpdateFollowsTheFormulas({3, 6, 4, false, 0.0, 0.1}, folder);
            UpdateFollowsTheFormulas({4, 6, 3, true, 0.05, 0.1}, folder);
            // The clamp, apart: the deviation is exp(2), and its weights receive nothing from the first component.
            UpdateFollowsTheFormulas({5, 6, 2, true, 0.0, 5.0}, folder);
            UpdateFollowsTheFormulas({6, 6, 2, true, 0.0, -30.0}, folder);
            // More rows than a pass of the networks.
            UpdateFollowsTheFormulas({7, 300, 2, true, 0.0, 0.1}, folder);
            UpdateFollowsTheFormulas({8, 6, 2, true, 0.0, 0.0, Start::HeldCopy}, folder / "held");
            UpdateFollowsTheFormulas({9, 6, 2, true, 0.05, 0.0, Start::CopyAndDemonstrations}, folder / "copy");
            UpdateFollowsTheFormulas({10, 300, 1, false, 0.0, 0.0, Start::CopyAndDemonstrations}, folder / "large");
            ImprovedTrainingResumes(folder / "resumed");
            RefusedStarts(folder / "refused");
            FullMemoryKeepsWholeSteps();
            LearnsAndResumes(folder);
            DamagedFiles(folder);
            FailedUpdateIsUndone(folder);
            NothingIsAllocated();
            SameBits(folder, arguments[0]);
            Refusals();
            Commands();
        }
    }
    catch (std::exception const& error)
    {
        Check(false, error.what());
    }
    std::error_code ignored;
    fs::remove_all(folder, ignored);
    if (!fingerprint) std::cout << (failures == 0 ? "SAC tests passed" : "SAC tests failed") << '\n';
    return failures == 0 ? 0 : 1;
}
