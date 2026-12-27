// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Imitation (ppokit/algorithms/imitation_algorithm.hpp) and the demonstrations it reads
// (ppokit/demonstrations/demonstrations.hpp): its gradient steps against its losses written out in double, whose
// gradients are finite differences; what it learns, its files, its refusals, the files of a spreadsheet, and the same
// bits whatever the threads and the instructions of the processor.
#include "ppokit/algorithms/registry.hpp"
#include "ppokit/runtime/update_threads.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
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
namespace demonstrations = ppokit::demonstrations;
using ppokit::algorithms::ImitationAlgorithm;
using demonstrations::Demonstrations;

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

using Numbers = std::vector<double>;

/** Every kind of action: two mapped commands, one of them off when x is above 0.5, a yes/no and a masked choice. */
constexpr char EveryAction[] = R"("arm": {"head": "gaussian", "names": ["lift"], "bounds": [-2, 6], "map": "tanh"},
    "slide": {"head": "gaussian", "names": ["push"], "bounds": [0, 10], "active": {"push": {"when": "x", "at_most": 0.5}}},
    "hand": {"head": "bernoulli", "names": ["close"]},
    "gear": {"head": "categorical", "names": ["ratio"], "categories": 3, "mask": "gears"})";
constexpr char OnePush[] = R"("push": {"head": "gaussian", "names": ["force"], "bounds": [0, 10], "map": "tanh"})";
constexpr std::size_t Inputs = 5;
constexpr std::size_t Actions = 4;
constexpr std::size_t Hidden = 4;

struct Project final
{
    Project(std::string const& actions, std::string const& heads, std::string const& training, std::size_t width = Hidden,
        std::string const& normalize = "", std::string const& activation = "tanh")
        : task(schema::ParseTaskSchema(R"({"schema": "ppokit.task/1", "name": "moves", "namespace": "moves",
              "observation": {"seen": {"fields": ["x", "y"])" + normalize + R"(}, "gears": {"size": 3}}, "actions": {)" + actions
              + R"(}, "rewards": {"Right": {"label": "Right", "weight": 1.0}}})", "task.json")),
          graphs(schema::ParseBlockGraph(R"({"schema": "ppokit.graph/2", "actor": {"nodes": {
              "in": {"type": "input", "from": "observation.seen"}, "trunk": {"type": "dense", "width": )"
              + std::to_string(width) + R"(, "activation": ")" + activation + "\"}, " + heads
              + R"(}, "critic": {"nodes": {"in": {"type": "input", "from": "observation.seen"}, "value": {"type": "value"}},
              "edges": [["in", "value"]]}})", "network.json", task)),
          plan(schema::ParseTrainingPlan(R"({"schema": "ppokit.train/1", "algorithm": "imitation", "imitation": {)"
              + training + "}}", "training.json"))
    {
    }
    /** The same task and networks, for a training that goes on from a copy in `where`. */
    Project(Project const& copied, std::string const& improving, fs::path where)
        : task(copied.task), graphs(copied.graphs), plan(schema::ParseTrainingPlan(improving, "training.json")), folder(std::move(where))
    {
    }

    ppokit::algorithms::AlgorithmSetup Setup() const { return {task, graphs, plan, folder}; }
    Demonstrations Read(std::string const& text) const
    {
        Demonstrations lines(task.observation.size, task.actionSize);
        lines.Add(text, "lines.csv", task);
        return lines;
    }

    schema::TaskSchema task;
    schema::BlockGraphSchema graphs;
    schema::TrainingPlan plan;
    fs::path folder;
};

std::string EveryHead(bool stateDeviation)
{
    return R"("moves": {"type": "gaussian_head", "log_std": )"
        + std::string(stateDeviation ? R"("state", "log_std_min": -20, "log_std_max": 2)" : "\"parameter\"") + R"(},
        "closes": {"type": "bernoulli_head"}, "ratios": {"type": "categorical_head"}},
        "edges": [["in", "trunk"], ["trunk", "moves"], ["trunk", "closes"], ["trunk", "ratios"]])";
}
/** The end of the actor of a project with one Gaussian head. */
constexpr char OneHead[] = R"("head": {"type": "gaussian_head", "log_std": "parameter"}}, "edges": [["in", "trunk"], ["trunk", "head"]])";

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

double Distance(Numbers const& found, Numbers const& expected)
{
    double largest = found.size() == expected.size() ? 0.0 : 1e9;
    for (std::size_t index = 0; index < std::min(found.size(), expected.size()); ++index)
        largest = std::max(largest, std::abs(found[index] - expected[index]));
    return largest;
}

/** One demonstrated line: what was seen, and what the teacher did. */
struct Line final
{
    std::vector<float> seen;
    std::vector<float> command;
};

struct Outputs final
{
    Numbers mean;
    Numbers logStd;
    double close = 0.0;
    Numbers ratio;
};

Outputs OutputsOf(Numbers const& actor, Line const& line, bool stateDeviation)
{
    std::size_t at = 0;
    Numbers const hidden = Tanh(Layer(actor, at, {line.seen[0], line.seen[1]}, Hidden));
    Outputs outputs;
    outputs.mean = Layer(actor, at, hidden, 2);
    if (stateDeviation) outputs.logStd = Layer(actor, at, hidden, 2);
    else
    {
        outputs.logStd = {actor[at], actor[at + 1]};
        at += 2;
    }
    outputs.close = Layer(actor, at, hidden, 1)[0];
    outputs.ratio = Layer(actor, at, hidden, 3);
    return outputs;
}

double Density(double value, double mean, double logStd)
{
    double const distance = (value - mean) / std::exp(logStd);
    return -0.5 * distance * distance - logStd - 0.5 * std::log(2.0 * 3.14159265358979323846);
}

/** The loss of one line, as the header of the algorithm writes it. */
double LossOf(Numbers const& actor, Line const& line, bool squared, bool stateDeviation)
{
    Outputs const outputs = OutputsOf(actor, line, stateDeviation);
    double const lift = (line.command[0] + 2.0) / 4.0 - 1.0;
    double const push = line.command[1] / 5.0 - 1.0;
    bool const pushes = line.seen[0] <= 0.5F;
    double loss = 0.0;
    if (squared)
    {
        loss += std::pow(std::tanh(outputs.mean[0]) - lift, 2);
        if (pushes) loss += std::pow(outputs.mean[1] / 5.0 - 1.0 - push, 2);
    }
    else
    {
        double const held = std::min(1.0 - 1e-6, std::max(-1.0 + 1e-6, lift));
        loss -= Density(std::atanh(held), outputs.mean[0], outputs.logStd[0]);
        if (pushes) loss -= Density(line.command[1], outputs.mean[1], outputs.logStd[1]);
    }
    double const sign = line.command[2] > 0.5F ? 1.0 : -1.0;
    loss += std::log(1.0 + std::exp(-sign * outputs.close));
    double total = 0.0;
    for (std::size_t choice = 0; choice < 3; ++choice)
        if (line.seen[2 + choice] > 0.5F) total += std::exp(outputs.ratio[choice]);
    return loss + std::log(total) - outputs.ratio[static_cast<std::size_t>(line.command[3])];
}

/** Lines of every kind: off commands, commands at a bound, forbidden choices. */
std::vector<Line> DrawLines(std::size_t count, std::uint32_t seed)
{
    std::mt19937 world(seed);
    std::normal_distribution<float> draw;
    std::vector<Line> lines;
    for (std::size_t index = 0; index < count; ++index)
    {
        Line line;
        line.seen = {draw(world), draw(world), 1.F, index % 3 == 0 ? 0.F : 1.F, 1.F};
        float const push = std::min(10.F, std::max(0.F, 5.F + 3.F * draw(world)));
        line.command = {index % 7 == 0 ? 6.F : 2.F + 3.F * std::tanh(draw(world)), line.seen[0] <= 0.5F ? push : 0.F,
            draw(world) > 0.F ? 1.F : 0.F, static_cast<float>(index % 3 == 0 ? 2 : index % 2)};
        lines.push_back(line);
    }
    return lines;
}

std::string Written(Project const& project, std::vector<Line> const& lines, std::size_t length)
{
    demonstrations::Recorder recorder(project.task);
    for (std::size_t index = 0; index < lines.size(); ++index)
    {
        if (index % length == 0) recorder.StartEpisode();
        recorder.Add(lines[index].seen.data(), lines[index].command.data(), 0.5F * static_cast<float>(index), index + 1 == lines.size());
    }
    return recorder.Text();
}

struct Trial final
{
    int seed;
    std::size_t minibatch;
    std::size_t gradientSteps;
    bool squared;
    bool stateDeviation;
    double maximumNorm;
};

/** An update of several gradient steps ends where the formulas say, from the documented random numbers alone. */
void UpdateFollowsTheFormulas(Trial const& trial)
{
    double const rate = 0.01;
    std::string const name = "seed " + std::to_string(trial.seed);
    std::ostringstream training;
    training << R"("learning_rate": 0.01, "validation_every": 5, "minibatch": )" << trial.minibatch << R"(, "gradient_steps": )"
             << trial.gradientSteps << R"(, "max_gradient_norm": )" << trial.maximumNorm << R"(, "loss": ")"
             << (trial.squared ? "squared" : "likelihood") << R"(", "seed": )" << trial.seed;
    Project const project(EveryAction, EveryHead(trial.stateDeviation), training.str());
    std::vector<Line> const lines = DrawLines(70, static_cast<std::uint32_t>(trial.seed));
    ImitationAlgorithm learner(project.Setup(), project.Read(Written(project, lines, 7)));
    // Ten episodes of 7 lines: the fifth and the tenth are kept aside.
    std::vector<Line const*> learned;
    std::vector<Line const*> kept;
    for (std::size_t index = 0; index < lines.size(); ++index)
        (index / 7 % 5 == 4 ? kept : learned).push_back(&lines[index]);
    Check(learner.LearnedLines().size() == 56 && learner.KeptLines().size() == 14 && learner.KeptLines()[0] == 28,
        name + ": one episode in five is kept aside");

    std::mt19937 generator(static_cast<std::uint32_t>(trial.seed));
    ppokit::graph::Graph graph = schema::BuildGraph(project.graphs.actor);
    graph.Initialize(generator);
    Numbers actor = Flat(learner.Actor());
    ReferenceAdam adam;
    double losses = 0.0;
    double norms = 0.0;
    for (std::size_t round = 0; round < trial.gradientSteps; ++round)
    {
        std::vector<Line const*> batch;
        for (std::size_t row = 0; row < trial.minibatch; ++row)
        {
            double const drawn = ppokit::heads::UnitUniform<double>(generator) * static_cast<double>(learned.size());
            batch.push_back(learned[static_cast<std::size_t>(drawn)]);
        }
        auto const loss = [&](Numbers const& parameters) {
            double total = 0.0;
            for (Line const* const line : batch) total += LossOf(parameters, *line, trial.squared, trial.stateDeviation);
            return total / static_cast<double>(batch.size());
        };
        losses += loss(actor);
        Numbers gradient = Gradient(actor, loss);
        norms += Norm(gradient);
        double const scale = trial.maximumNorm > 0.0 ? std::min(1.0, trial.maximumNorm / (Norm(gradient) + 1e-6)) : 1.0;
        for (double& value : gradient) value *= scale;
        adam.Step(actor, gradient, rate);
    }
    double validation = 0.0;
    for (Line const* const line : kept)
        validation += LossOf(actor, *line, trial.squared, trial.stateDeviation) / static_cast<double>(kept.size());

    auto const statistics = learner.Update();
    double const rounds = static_cast<double>(trial.gradientSteps);
    auto const close = [&](double found, double expected, char const* what) {
        Check(std::abs(found - expected) < 1e-4 * (1.0 + std::abs(expected)),
            name + ": " + what + ": " + std::to_string(found) + " for " + std::to_string(expected));
    };
    close(statistics.policyLoss, losses / rounds, "the loss");
    close(statistics.valueLoss, validation, "the loss on the episodes kept aside");
    close(statistics.actorGradientNorm, norms / rounds, "the gradient norm, before its limit");
    // A step of Adam moves by about its rate: 1 % of that tells any other formula.
    double const distance = Distance(Flat(learner.Actor()), actor);
    Check(distance < 0.01 * rate, name + ": the actor: " + std::to_string(distance / rate) + " of its rate");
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

/** What a teacher may answer is checked before the game plays it. */
void AnswersOfATeacher()
{
    std::string const text = R"({"schema": "ppokit.task/1", "name": "gears", "namespace": "gears",
 "observation": {"road": {"fields": ["left"]}},
 "actions": {"wheel": {"head": "gaussian", "names": ["turn"], "map": "clip", "bounds": [-1, 1]},
   "gear": {"head": "categorical", "names": ["gear"], "categories": 3}},
 "rewards": {"Right": {"weight": 1.0}}})";
    schema::TaskSchema const task = schema::ParseTaskSchema(text, "task.json");
    float const seen = 0.F;
    auto const answer = [&](float turn, float gear) {
        return [&, turn, gear] {
            std::vector<float> command(task.actionSize);
            for (schema::ActionGroup const& group : task.actions) command[group.offset] = group.name == "gear" ? gear : turn;
            demonstrations::RequirePlayable(task, &seen, command.data());
        };
    };
    answer(20.F, 2.F)();
    Refuses(answer(0.F, 7.F), "gives 7 for action.gear.gear: the choices are the whole numbers from 0 to 2", "a choice that does not exist");
    Refuses(answer(0.F, 1.5F), "whole numbers", "half a choice");
    Refuses(answer(std::numeric_limits<float>::quiet_NaN(), 0.F), "not a finite number", "a command that is no number");
}

/** A teacher that pushes 5 + 4 x, a rule the network can hold. */
std::string PushLines(Project const& project, std::size_t episodes)
{
    std::mt19937 world(11);
    std::uniform_real_distribution<float> draw(-1.F, 1.F);
    demonstrations::Recorder recorder(project.task);
    for (std::size_t line = 0; line < episodes * 20; ++line)
    {
        if (line % 20 == 0) recorder.StartEpisode();
        std::vector<float> const seen{draw(world), draw(world), 0.F, 0.F, 0.F};
        float const push = 5.F + 4.F * seen[0];
        recorder.Add(seen.data(), &push, 0.F, false);
    }
    return recorder.Text();
}

void LearnsAndResumes(fs::path const& folder)
{
    Project const project(OnePush, OneHead, R"("learning_rate": 0.01, "minibatch": 64, "gradient_steps": 50)", 32,
        R"(, "normalize": "running")");
    auto const identity = schema::ArtifactIdentityOf(project.task, project.graphs);
    std::string const text = PushLines(project, 20);
    ImitationAlgorithm learner(project.Setup(), project.Read(text));
    Check(learner.Full() && learner.StepsPerUpdate() == 0, "an update needs no step of the environment");
    ppokit::core::UpdateStatistics statistics;
    for (int update = 0; update < 10; ++update) statistics = learner.Update();
    Check(statistics.explainedVariance > 0.99, "it agrees with its teacher: " + std::to_string(statistics.explainedVariance));
    std::vector<float> const seen{0.5F, -0.3F, 0.F, 0.F, 0.F};
    float latent = 0.F;
    learner.Best(seen.data(), &latent);
    Check(std::abs(5.0 + 5.0 * std::tanh(latent) - 7.0) < 0.2, "it pushes as its teacher");

    learner.SaveTraining(folder / "a.ppokit", identity);
    learner.SavePolicy(folder / "policy.ppokit", identity);
    ImitationAlgorithm resumed(project.Setup(), project.Read(text));
    resumed.LoadTraining(folder / "a.ppokit", identity);
    resumed.SaveTraining(folder / "b.ppokit", identity);
    Check(resumed.Updates() == 10 && Bytes(folder / "a.ppokit") == Bytes(folder / "b.ppokit"), "a load gives back what was saved");
    for (int update = 0; update < 3; ++update)
    {
        (void)learner.Update();
        (void)resumed.Update();
    }
    learner.SaveTraining(folder / "a13.ppokit", identity);
    resumed.SaveTraining(folder / "b13.ppokit", identity);
    Check(Bytes(folder / "a13.ppokit") == Bytes(folder / "b13.ppokit"), "a resumed training is the one that never stopped");

    // What evaluation, viewer and export open.
    ppokit::graph::GraphLearnerCore player(schema::BuildGraph(project.graphs.actor), schema::BuildGraph(project.graphs.critic),
        schema::MakePolicyLayout(project.graphs, project.task), project.plan.Settings(), Inputs, 1);
    float played = 0.F;
    for (char const* const file : {"policy.ppokit", "a.ppokit"})
    {
        player.LoadPolicy(folder / file, identity);
        player.Mean(seen.data(), &played);
        Check(latent == played, std::string(file) + " is a policy for the other tools");
    }
    Refuses([&] { player.LoadTraining(folder / "a.ppokit", identity); }, "another algorithm", "PPO does not continue a copy");
    player.SaveTraining(folder / "ppo.ppokit", identity);
    Refuses([&] { resumed.LoadTraining(folder / "ppo.ppokit", identity); }, "another algorithm", "a copy does not continue PPO");

    // ppokit-artifact opens a training without its demonstrations.
    ImitationAlgorithm opened(project.Setup(), Demonstrations(Inputs, 1));
    opened.LoadTraining(folder / "a.ppokit", identity);
    opened.SaveTraining(folder / "b.ppokit", identity);
    Check(Bytes(folder / "a.ppokit") == Bytes(folder / "b.ppokit"), "a training opens without its demonstrations");
    Refuses([&] { (void)opened.Update(); }, "no demonstration", "but it does not go on");

    // A file cut anywhere, or with a number that is none, is refused and changes nothing.
    std::string const good = Text(folder / "a.ppokit");
    std::string const before = Bytes(folder / "b13.ppokit");
    for (std::string const section : {"actor", "observation_statistics", "imitation_adam", "rng"})
    {
        std::size_t const at = good.find('\n' + section);
        Check(at != std::string::npos, "the section " + section);
        if (at == std::string::npos) continue;
        std::size_t const numbers = good.find('\n', at + 1);
        for (std::string const& damaged : {good.substr(0, at + 1), good.substr(0, numbers + 4),
                 good.substr(0, at + 1) + "x" + good.substr(at + 1), good.substr(0, numbers + 1) + "nan " + good.substr(numbers + 1)})
        {
            std::ofstream(folder / "damaged.ppokit", std::ios::binary) << damaged;
            Refuses([&] { resumed.LoadTraining(folder / "damaged.ppokit", identity); }, "damaged.ppokit", "damaged in " + section);
        }
    }
    resumed.SaveTraining(folder / "b.ppokit", identity);
    Check(Bytes(folder / "b.ppokit") == before, "a refused file changes nothing");
}

/** An update that fails changes nothing, even when the network has moved by then. */
void FailedUpdateIsUndone(fs::path const& folder)
{
    // One line in twenty holds a command whose gradient no float can hold: the update meets it after some steps.
    std::string const push = R"("push": {"head": "gaussian", "names": ["force"], "map": "none"})";
    std::string const training = R"("minibatch": 2, "validation_every": 0, "loss": "likelihood", "gradient_steps": )";
    Project const project(push, OneHead, training + "200");
    std::string text = demonstrations::HeaderLine(project.task) + "\n";
    for (int line = 0; line < 20; ++line) text += std::string("1,0.5,0.5,0,0,0,") + (line < 19 ? "1\n" : "3e38\n");
    Project const single(push, OneHead, training + "1");
    ImitationAlgorithm first(single.Setup(), single.Read(text));
    Numbers const start = Flat(first.Actor());
    (void)first.Update();
    Check(Flat(first.Actor()) != start, "the first step is a good one");

    ImitationAlgorithm learner(project.Setup(), project.Read(text));
    auto const identity = schema::ArtifactIdentityOf(project.task, project.graphs);
    learner.SaveTraining(folder / "before.ppokit", identity);
    Refuses([&] { (void)learner.Update(); }, "PPOKit", "a command too large for the network");
    learner.SaveTraining(folder / "after.ppokit", identity);
    Check(learner.UpdateFailed() && learner.Updates() == 0 && Flat(learner.Actor()) == start
            && Bytes(folder / "before.ppokit") == Bytes(folder / "after.ppokit"),
        "a failed update leaves the last good network");
}

void NothingIsAllocated()
{
    Project const project(EveryAction, EveryHead(false), R"("minibatch": 300, "gradient_steps": 3, "max_gradient_norm": 1)");
    ImitationAlgorithm learner(project.Setup(), project.Read(Written(project, DrawLines(700, 3), 7)));
    (void)learner.Update();
    long const before = allocations;
    (void)learner.Update();
    long const updated = allocations;
    Check(updated == before, "an update allocates nothing: " + std::to_string(updated - before));
}

/** What a short training saves, with the threads given. */
std::string Trained(fs::path const& folder, std::size_t threads)
{
    // 300 rows: more than a pass of the network.
    Project const project(EveryAction, EveryHead(true), R"("minibatch": 300, "gradient_steps": 5, "max_gradient_norm": 0.5)", 96,
        "", "relu");
    ImitationAlgorithm learner(project.Setup(), project.Read(Written(project, DrawLines(700, 3), 7)));
    ppokit::runtime::UpdateThreads shared(threads);
    learner.SetParallel(threads > 1 ? &shared : nullptr);
    (void)learner.Update();
    (void)learner.Update();
    fs::path const file = folder / ("threads" + std::to_string(threads) + ".ppokit");
    learner.SaveTraining(file, schema::ArtifactIdentityOf(project.task, project.graphs));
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

/** PPO from a copy: its actor and its scales, a deviation set in the unit of each command, and the critic alone first. */
void PpoGoesOnFromACopy(fs::path const& folder)
{
    using ppokit::algorithms::AlgorithmStep;
    using ppokit::algorithms::MakeSingleAgent;
    for (bool const stateDeviation : {false, true})
    {
        std::string const name = stateDeviation ? "a deviation for each state" : "one deviation";
        Project const copied(EveryAction, EveryHead(stateDeviation), R"("seed": 3, "loss": "likelihood")", Hidden, R"(, "normalize": "running")");
        ImitationAlgorithm copy(copied.Setup(), copied.Read(Written(copied, DrawLines(70, 3), 7)));
        (void)copy.Update();
        auto const identity = schema::ArtifactIdentityOf(copied.task, copied.graphs);
        copy.SavePolicy(folder / "copy.ppokit", identity);
        Project const project(copied, R"({"schema": "ppokit.train/1", "ppo": {"rollout_steps": 32, "minibatch": 16, "epochs": 2},
            "improve": {"policy": "copy.ppokit", "deviation": 0.1, "critic_updates": 1}})", folder);
        auto const learner = MakeSingleAgent(project.Setup());
        std::mt19937 world(9);
        std::normal_distribution<float> draw;
        std::vector<float> seen{0.2F, 0.4F, 1.F, 1.F, 1.F};
        auto const decides = [&](ppokit::algorithms::SingleAgentAlgorithm& one) {
            std::vector<float> action(Actions);
            one.Best(seen.data(), action.data());
            return action;
        };
        std::vector<float> const start = decides(copy);
        Check(decides(*learner) == start, name + ": PPO starts with the decisions of the copy");
        // The spread of what it tries: 0.1 of the output of a tanh, 0.1 of half of 0..10.
        std::array<double, 2> squares{};
        constexpr int Draws = 4000;
        for (int count = 0; count < Draws; ++count)
        {
            std::vector<float> action(Actions);
            double unused = 0.0;
            learner->Decide(seen.data(), action.data(), unused, unused, 0);
            for (std::size_t axis = 0; axis < 2; ++axis) squares[axis] += std::pow(action[axis] - start[axis], 2) / Draws;
        }
        Check(std::abs(std::sqrt(squares[0]) - 0.1) < 0.01 && std::abs(std::sqrt(squares[1]) - 0.5) < 0.05,
            name + ": it tries " + std::to_string(std::sqrt(squares[0])) + " and " + std::to_string(std::sqrt(squares[1])) + " around them");
        double const before = learner->Value(seen.data(), 0);
        for (int update = 0; update < 2; ++update)
        {
            while (!learner->Full())
            {
                std::vector<float> const observation{0.3F * draw(world), draw(world), 1.F, 1.F, 1.F};
                std::vector<float> action(Actions);
                AlgorithmStep step;
                learner->Decide(observation.data(), action.data(), step.logProbability, step.value, 0);
                step.observation = observation.data();
                step.action = action.data();
                step.reward = 1.0 - action[2];
                step.end = ppokit::runtime::StepEnd::Terminated;
                learner->Append(step, 0);
            }
            (void)learner->Update();
            learner->SavePolicy(folder / ("ppo" + std::to_string(update)), identity);
        }
        auto const actorOf = [&](char const* file) {
            // The scales go on with what is played: the weights alone are compared.
            std::string const bytes = Bytes(folder / file);
            return bytes.substr(0, bytes.find("observation_statistics"));
        };
        Check(learner->Value(seen.data(), 0) != before, name + ": the critic learns");
        Check(actorOf("ppo0") != actorOf("ppo1"), name + ": the actor moves after the updates of the critic alone");
        auto const fresh = MakeSingleAgent(project.Setup());
        fresh->SavePolicy(folder / "start", identity);
        Check(actorOf("ppo0") == actorOf("start"), name + ": and not before");
    }
}

void SameBits(fs::path const& folder, std::string const& program)
{
    std::string const alone = Trained(folder, 1);
    Check(alone == Trained(folder, 4), "the same bits on 1 and 4 threads");
    for (char const* const level : {"baseline", "avx2"})
        Check(Fingerprint(alone) == FingerprintAt(program, level), std::string("the same bits with the instructions ") + level);
}

/** What a spreadsheet writes gives the very numbers of the file it came from. */
void FilesOfASpreadsheet()
{
    Project const project(EveryAction, EveryHead(true), "");
    std::vector<Line> const lines = DrawLines(30, 9);
    std::string const text = Written(project, lines, 7);
    Demonstrations const plain = project.Read(text);
    Check(plain.Lines() == 30 && plain.Episodes().size() == 5 && plain.Episodes().back().lines == 2, "the lines of a file");
    auto const same = [&](Demonstrations const& other) {
        return other.Lines() == plain.Lines() && other.Episodes().size() == plain.Episodes().size()
            && std::equal(plain.Observation(0), plain.Observation(0) + plain.Lines() * Inputs, other.Observation(0))
            && std::equal(plain.Command(0), plain.Command(0) + plain.Lines() * Actions, other.Command(0));
    };
    bool exact = true;
    for (std::size_t line = 0; line < lines.size(); ++line)
        exact = exact && std::equal(lines[line].seen.begin(), lines[line].seen.end(), plain.Observation(line))
            && std::equal(lines[line].command.begin(), lines[line].command.end(), plain.Command(line));
    Check(exact, "what is recorded is read back to the last bit");

    std::string french = "\xEF\xBB\xBF";
    for (char const letter : text)
        french += letter == ',' ? std::string(";") : letter == '.' ? std::string(",") : letter == '\n' ? std::string("\r\n")
                                                                                              : std::string(1, letter);
    // The names of the columns keep their dots.
    std::size_t const names = french.find('\r');
    std::string first = french.substr(0, names);
    std::replace(first.begin(), first.end(), ',', '.');
    Check(same(project.Read(first + french.substr(names) + ";;;\r\n")), "semicolons, decimal commas, a byte order mark and blank lines");
    std::string tabs = text;
    std::replace(tabs.begin(), tabs.end(), ',', '\t');
    Check(same(project.Read(tabs)), "tabs");

    // Columns in another order, with one more.
    std::string reversed;
    std::istringstream rows(text);
    for (std::string row; std::getline(rows, row);)
    {
        std::istringstream cells(row);
        std::string turned = reversed.empty() ? "note" : "12:30";
        for (std::string cell; std::getline(cells, cell, ',');) turned = cell + "," + turned;
        reversed += turned + "\n";
    }
    Demonstrations const turned = project.Read(reversed);
    Check(same(turned) && turned.Files()[0].ignored == std::vector<std::string>{"note"}, "columns in any order, others ignored and named");

    auto const shares = demonstrations::CountChoices(plain, project.task);
    Check(shares.size() == 2 && shares[1].name == "gear.ratio" && shares[1].counts[0] + shares[1].counts[1] + shares[1].counts[2] == 30,
        "how often each choice is shown");
}

void RefusedLines()
{
    Project const project(EveryAction, EveryHead(true), "");
    std::string const names = demonstrations::HeaderLine(project.task) + "\n";
    auto const refuses = [&](std::string const& text, std::string const& expected, std::string const& what) {
        Refuses([&] { (void)project.Read(text); }, expected, what);
    };
    std::string const good = "1,0,0,1,1,0,1,2,1,0\n";
    Check(project.Read(names + good).Lines() == 1, "a good line");
    refuses("", "empty", "nothing");
    refuses(names, "no line", "names alone");
    refuses(good + good, "missing from its first line, which names them", "no names");
    refuses("episode,observation.seen.x\n1,2\n", "names them: observation.seen.y", "a missing column");
    refuses(names.substr(0, names.size() - 1) + ",episode\n" + good, "twice", "a column twice");
    refuses(names + good + "1,0,0,1,1,0,1,2,1\n", "line 3: 9 cells", "a short line");
    refuses(names + "1,0,zero,1,1,0,1,2,1,0\n", "observation.seen.y: 'zero' is not a number", "a word");
    refuses(names + "1,0,,1,1,0,1,2,1,0\n", "is not a number", "an empty cell");
    refuses(names + "1,0,nan,1,1,0,1,2,1,0\n", "is not a number", "not a number");
    refuses(names + "1,0,1e60,1,1,0,1,2,1,0\n", "is not a number", "a number too large");
    refuses(names + "1,0,0,1,1,0,7,2,1,0\n", "action.arm.lift is 7: the command must be from -2 to 6", "a command out of its bounds");
    refuses(names + "1,0,0,1,1,0,1,2,0.5,0\n", "a yes/no is 1 or 0", "half a yes");
    refuses(names + "1,0,0,1,1,0,1,2,1,3\n", "from 0 to 2", "a choice that does not exist");
    refuses(names + "1,0,0,1,1,0,1,2,1,2\n", "forbids this choice", "a masked choice");
    refuses(names + good + "2" + good.substr(1) + good, "episode '1' was already over", "an episode in two parts");
    Check(project.Read(names + "1,0.9,0,1,1,0,1,99,1,0\n").Command(0)[1] == 0.F, "a command that is off is not read");

    Demonstrations lines = project.Read(names + good);
    Refuses([&] { lines.Add(names + good + "1,0,0,1,1,0,7,2,1,0\n", "bad.csv", project.task); }, "bad.csv: line 3", "the file is named");
    Check(lines.Lines() == 1 && lines.Files().size() == 1, "a refused file adds nothing");
    demonstrations::Recorder recorder(project.task);
    std::vector<float> const seen{0.F, std::numeric_limits<float>::quiet_NaN(), 1.F, 1.F, 1.F};
    std::vector<float> const command(Actions, 0.F);
    Refuses([&] { recorder.Add(seen.data(), command.data(), 0.F, false); }, "not a finite number", "a teacher that sees nothing");
}

void Refusals(fs::path const& folder)
{
    Project const project(OnePush, OneHead, "");
    ppokit::algorithms::AlgorithmSetup setup{project.task, project.graphs, project.plan, folder / "nothing"};
    Refuses([&] { (void)ppokit::algorithms::MakeSingleAgent(setup); }, "ppokit-run demonstrate", "a project without demonstrations");
    fs::create_directories(folder / "demonstrations");
    std::ofstream(folder / "demonstrations" / "b.csv", std::ios::binary) << PushLines(project, 4);
    std::ofstream(folder / "demonstrations" / "a.csv", std::ios::binary) << PushLines(project, 7);
    std::ofstream(folder / "demonstrations" / "notes.txt") << "not read";
    setup.project = folder;
    Check(ppokit::algorithms::MakeSingleAgent(setup)->Full(), "the files of the folder");
    Demonstrations const both = demonstrations::LoadDemonstrations(folder, project.task);
    Check(both.Files().size() == 2 && both.Files()[0].episodes == 7 && both.Episodes().size() == 11, "in the order of their names");
    std::vector<std::uint8_t> const aside = demonstrations::KeptAside(both, 5);
    Check(std::count(aside.begin(), aside.end(), 1) == 1 && aside[4] == 1, "the fifth episode of each file is kept aside");
    std::vector<std::uint8_t> const last = demonstrations::KeptAside(both, 100);
    Check(std::count(last.begin(), last.end(), 1) == 1 && last.back() == 1, "or the last one, with few of them");
    Check(std::count(aside.begin(), aside.end(), 0) == 10, "and the others teach");
    std::vector<std::uint8_t> const alone = demonstrations::KeptAside(project.Read(PushLines(project, 1)), 5);
    Check(alone == std::vector<std::uint8_t>{0}, "a single episode teaches");

    Project const memory(OnePush, R"("memory": {"type": "gru", "width": 4}, "head": {"type": "gaussian_head", "log_std": "parameter"}},
        "edges": [["in", "trunk"], ["trunk", "memory"], ["memory", "head"]])", "");
    Refuses([&] { ImitationAlgorithm const refused(memory.Setup(), memory.Read(PushLines(memory, 4))); }, "memory", "a network with a memory");
    ImitationAlgorithm learner(project.Setup(), project.Read(PushLines(project, 4)));
    Refuses([&] { learner.Append({}, 0); }, "demonstrations", "a step of the environment");

    auto const plan = [](std::string const& text) {
        return schema::ParseTrainingPlan("{\"schema\": \"ppokit.train/1\", " + text + "}", "training.json");
    };
    Refuses([&] { (void)plan(R"("algorithm": "imitation", "imitation": {"validation_ever": 1})"); }, "did you mean 'validation_every'?", "a typo");
    Refuses([&] { (void)plan(R"("algorithm": "imitation", "imitation": {"validation_every": 1})"); }, "none to learn from", "every episode aside");
    Refuses([&] { (void)plan(R"("imitation": {"seed": 5})"); }, "\"algorithm\": \"imitation\"", "parameters nothing reads");
    schema::TrainingPlan const read = plan(R"("algorithm": "imitation", "imitation": {"loss": "likelihood", "seed": 7})");
    Check(read.Imitates() && read.Settings().seed == 7 && read.imitation.Loss() == ppokit::core::ImitationLoss::Likelihood, "what the file says");
}

} // namespace

int main(int count, char** arguments)
{
    bool const fingerprint = count > 1 && std::string(arguments[1]) == "--fingerprint";
    fs::path const folder = fs::temp_directory_path() / (fingerprint ? "ppokit_imitation_tests_bits" : "ppokit_imitation_tests");
    fs::create_directories(folder);
    try
    {
        if (fingerprint)
        {
            std::cout << Fingerprint(Trained(folder, 1)) << '\n';
        }
        else
        {
            UpdateFollowsTheFormulas({1, 6, 1, true, true, 0.0});
            UpdateFollowsTheFormulas({2, 8, 4, true, false, 0.0});
            UpdateFollowsTheFormulas({3, 8, 4, false, true, 0.0});
            UpdateFollowsTheFormulas({4, 8, 4, false, false, 0.0});
            UpdateFollowsTheFormulas({5, 8, 3, true, true, 0.05});
            // More rows than a pass of the network.
            UpdateFollowsTheFormulas({6, 300, 2, false, true, 0.0});
            AnswersOfATeacher();
            LearnsAndResumes(folder);
            FailedUpdateIsUndone(folder);
            NothingIsAllocated();
            PpoGoesOnFromACopy(folder);
            SameBits(folder, arguments[0]);
            FilesOfASpreadsheet();
            RefusedLines();
            Refusals(folder);
        }
    }
    catch (std::exception const& error)
    {
        Check(false, error.what());
    }
    std::error_code ignored;
    fs::remove_all(folder, ignored);
    if (!fingerprint) std::cout << (failures == 0 ? "Imitation tests passed" : "Imitation tests failed") << '\n';
    return failures == 0 ? 0 : 1;
}
