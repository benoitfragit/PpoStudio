// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/algorithm_readiness_tests.cpp
 * @brief The choice of an algorithm (ppokit/editor/algorithm_catalog.hpp): SAC in the list, which algorithms
 *        a task refuses, the check of the values together; and what a project lacks for SAC with its repairs
 *        (ppokit/editor/algorithm_readiness.hpp) on the graph and on task.json.
 */
#include "ppokit/editor/algorithm_readiness.hpp"
#include "ppokit/editor/task_actions.hpp"

#include "ppokit/core/sac_settings.hpp"

#include <algorithm>
#include <iostream>
#include <string>

namespace {

using namespace ppokit;
using editor::Network;
using editor::ReadinessFix;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

bool Contains(std::string const& text, std::string const& part)
{
    return text.find(part) != std::string::npos;
}

constexpr char const* ContinuousTask = R"({ "schema": "ppokit.task/1", "name": "tank", "namespace": "tank",
  "observation": { "level": { "fields": ["level", "target"] } },
  "actions": { "valve": { "head": "gaussian", "names": ["valve"], "bounds": [0, 1], "map": "clip" },
               "pump": { "head": "gaussian", "names": ["pump"], "bounds": [-1, 1] } },
  "rewards": { "Error": { "label": "Error", "weight": 1.0 } } })";

constexpr char const* ChoiceTask = R"({ "schema": "ppokit.task/1", "name": "belt", "namespace": "belt",
  "observation": { "level": { "fields": ["level", "target"] } },
  "actions": { "gate": { "head": "categorical", "names": ["gate"], "categories": 3 } },
  "rewards": { "Error": { "label": "Error", "weight": 1.0 } } })";

schema::TaskSchema Task(char const* text) { return schema::ParseTaskSchema(text, "task.json"); }

editor::AlgorithmEntry const& Entry(std::string const& name)
{
    for (editor::AlgorithmEntry const& entry : editor::AlgorithmCatalog())
    {
        if (name == entry.name) return entry;
    }
    throw std::runtime_error("no algorithm " + name);
}

void Catalog()
{
    editor::AlgorithmEntry const& sac = Entry("sac");
    std::vector<std::string> main;
    for (std::size_t const index : sac.main) main.emplace_back(sac.specs[index].name);
    Check(main == std::vector<std::string>{"learning_rate", "gamma", "rollout_steps", "gradient_steps", "replay_steps",
              "random_steps"},
        "SAC shows its six main settings first");
    bool ordered = sac.help().size() == core::SacParameterCount;
    for (std::size_t index = 0; ordered && index < core::SacParameterCount; ++index)
        ordered = std::string(sac.help()[index].name) == core::SacParameterSpecs[index].name
            && *sac.help()[index].what != '\0' && *sac.help()[index].typical != '\0' && *sac.help()[index].advice != '\0';
    Check(ordered, "every parameter of SAC has its help, in the order of the catalog");

    std::vector<double> values;
    for (core::PpoParameterSpec const& spec : core::SacParameterSpecs) values.push_back(spec.defaultValue);
    auto const set = [&values](core::SacParameter parameter, double value) {
        values[static_cast<std::size_t>(parameter)] = value;
    };
    Check(sac.check(values).empty(), "the defaults of SAC work together");
    set(core::SacParameter::Environments, 3.0);
    Check(Contains(sac.check(values), "cannot share 256"), "an uneven share of the steps is said");
    set(core::SacParameter::Environments, 1.0);
    set(core::SacParameter::ReplaySteps, 100.0);
    Check(Contains(sac.check(values), "replay memory (100"), "a memory smaller than the steps is said");
    set(core::SacParameter::ReplaySteps, 1000.0);
    set(core::SacParameter::Minibatch, 1024.0);
    Check(Contains(sac.check(values), "never holds a minibatch"), "a memory without room for a minibatch is said, as Save refuses it");
    set(core::SacParameter::Minibatch, 256.0);
    set(core::SacParameter::RandomSteps, 2000.0);
    Check(Contains(sac.check(values), "random steps"), "more random steps than the memory holds are said");
}

void TheNextTraining()
{
    auto const fixes = [](editor::AlgorithmEntry const* algorithm, editor::NextTraining const& next) {
        std::vector<editor::ReadinessFix> found;
        for (editor::ReadinessProblem const& problem : editor::LaunchProblems(algorithm, next)) found.push_back(problem.fix);
        return found;
    };
    using Fix = editor::ReadinessFix;
    Check(fixes(&Entry("imitation"), {true, ""}) == std::vector<Fix>{Fix::CurriculumOff}, "a copy does not follow a curriculum");
    Check(fixes(&Entry("sac"), {true, "sac"}).empty() && fixes(nullptr, {true, "ppo"}).empty() && fixes(nullptr, {false, ""}).empty(),
        "what goes on with its own agent has no problem");
    Check(fixes(&Entry("sac"), {false, "imitation"}) == std::vector<Fix>{Fix::StartFresh}
            && fixes(nullptr, {false, "sac"}) == std::vector<Fix>{Fix::StartFresh},
        "the agent of another algorithm cannot be continued");
    Check(Contains(editor::LaunchProblems(nullptr, {false, "sac"}).front().summary, "trained with SAC: PPO cannot continue it"),
        "and both are named: " + editor::LaunchProblems(nullptr, {false, "sac"}).front().summary);
}

void Refusals()
{
    schema::TaskSchema continuous = Task(ContinuousTask);
    schema::TaskSchema const choice = Task(ChoiceTask);
    Check(Entry("sac").refusal(continuous).empty(), "SAC learns continuous actions");
    Check(Contains(Entry("sac").refusal(choice), "continuous actions only"), "SAC refuses a choice, with the reason");
    Check(Entry("dqn").refusal(choice).empty(), "DQN learns one choice");
    Check(Contains(Entry("dqn").refusal(continuous), "one categorical action"), "DQN refuses continuous actions");
    continuous.maximumAgents = 4;
    Check(Contains(Entry("sac").refusal(continuous), "one agent"), "SAC refuses a team");
    schema::TaskSchema team = choice;
    team.maximumAgents = 2;
    Check(Contains(Entry("dqn").refusal(team), "one agent"), "DQN refuses a team");
    schema::TaskSchema partial = Task(ContinuousTask);
    partial.activities.emplace_back();
    Check(Contains(Entry("sac").refusal(partial), "off in some situations"), "SAC refuses an action that is not always active");
    schema::TaskSchema running = Task(ContinuousTask);
    running.observation.groups.front().normalization.mode = core::ObservationNormalization::Running;
    Check(Contains(Entry("sac").refusal(running), "running"), "SAC refuses running normalization");
}

/** @brief observation -> mlp -> value, and observation -> mlp -> Gaussian head. */
editor::GraphDocument Simple()
{
    return editor::GraphDocument::Open(R"({ "schema": "ppokit.graph/2",
      "actor": { "nodes": { "level": { "type": "input", "from": "observation.level" },
          "trunk": { "type": "mlp", "layers": 2, "width": 32, "activation": "tanh" },
          "push": { "type": "gaussian_head" } }, "edges": [ ["level", "trunk"], ["trunk", "push"] ] },
      "critic": { "nodes": { "level": { "type": "input", "from": "observation.level" },
          "trunk": { "type": "mlp", "layers": 2, "width": 32, "activation": "tanh" },
          "value": { "type": "value" } }, "edges": [ ["level", "trunk"], ["trunk", "value"] ] } })");
}

bool Wired(editor::GraphDocument const& network, std::string const& source, std::string const& target,
    std::string const& port)
{
    auto const& edges = network.At(Network::Critic).edges;
    return std::any_of(edges.begin(), edges.end(), [&](editor::EditorEdge const& edge) {
        return edge.source == source && edge.target == target && edge.port == port;
    });
}

void RepairsTheNetwork()
{
    editor::GraphDocument network = Simple();
    std::string const before = network.GraphJson();
    editor::UseStateLogStd(network);
    Check(Contains(network.GraphJson(), "\"log_std\": \"state\""), "the head computes its log-std from the state");
    network.Undo();
    Check(network.GraphJson() == before, "one undo takes it back");

    Check(editor::CriticActionRefusal(network).empty(), "an input before a dense block can take the action");
    editor::AddCriticAction(network);
    Check(editor::CriticReadsAction(network), "the critic reads the action");
    Check(Wired(network, "level", "concat_1", "in1") && Wired(network, "input_1", "concat_1", "in2")
            && Wired(network, "concat_1", "trunk", ""),
        "through a concatenation before its first block: " + network.GraphJson());
    std::string const joined = network.GraphJson();
    editor::AddCriticAction(network);
    Check(network.GraphJson() == joined, "a critic that reads the action is left alone");
    editor::RemoveCriticAction(network);
    Check(!editor::CriticReadsAction(network) && Wired(network, "level", "trunk", ""),
        "removing it gives the former wires back");
    network.Undo();
    network.Undo();
    Check(network.GraphJson() == before, "each repair is one undo step");

    // With a concatenation already there, the action takes its next port.
    editor::GraphDocument branches = editor::GraphDocument::Open(R"({ "schema": "ppokit.graph/2",
      "actor": { "nodes": {}, "edges": [] },
      "critic": { "nodes": { "a": { "type": "input", "from": "observation.level" },
          "b": { "type": "input", "from": "observation.level" }, "join": { "type": "concat" },
          "value": { "type": "value" } }, "edges": [ ["a", "join.in1"], ["b", "join.in2"], ["join", "value"] ] } })");
    editor::AddCriticAction(branches);
    Check(Wired(branches, "input_1", "join", "in3"), "the action joins the only concatenation: " + branches.GraphJson());

    // A set read by an encoder, or two inputs with two branches: no guess.
    editor::GraphDocument split = editor::GraphDocument::Open(R"({ "schema": "ppokit.graph/2",
      "actor": { "nodes": {}, "edges": [] },
      "critic": { "nodes": { "a": { "type": "input", "from": "observation.level" },
          "b": { "type": "input", "from": "observation.level" }, "value": { "type": "value" } },
        "edges": [ ["a", "value"] ] } })");
    std::string const kept = split.GraphJson();
    Check(Contains(editor::CriticActionRefusal(split), "By hand"), "an ambiguous critic says what to do");
    bool threw = false;
    try
    {
        editor::AddCriticAction(split);
    }
    catch (std::runtime_error const&)
    {
        threw = true;
    }
    Check(threw && split.GraphJson() == kept && !split.CanUndo(), "and is left untouched");
}

void Problems()
{
    schema::TaskSchema const task = Task(ContinuousTask);
    editor::GraphDocument network = Simple();
    auto problems = editor::ReadinessProblems(&Entry("sac"), task, ContinuousTask, &network);
    Check(problems.size() == 3 && problems[0].fix == ReadinessFix::TanhActions && Contains(problems[0].summary, "valve, pump")
            && problems[1].fix == ReadinessFix::StateLogStd && problems[2].fix == ReadinessFix::CriticAction,
        "SAC asks for tanh, a log-std of the state and a critic that reads the action");
    editor::UseStateLogStd(network);
    editor::AddCriticAction(network);
    problems = editor::ReadinessProblems(&Entry("sac"), task, ContinuousTask, &network);
    Check(problems.size() == 1, "what is repaired leaves the list");
    problems = editor::ReadinessProblems(nullptr, task, ContinuousTask, &network);
    Check(problems.size() == 1 && problems[0].fix == ReadinessFix::NoCriticAction, "PPO refuses a critic that reads the action");
    editor::GraphDocument const plain = Simple();
    Check(editor::ReadinessProblems(nullptr, task, ContinuousTask, &plain).empty(), "PPO asks nothing more");
    problems = editor::ReadinessProblems(&Entry("sac"), Task(ChoiceTask), ChoiceTask, &plain);
    Check(problems.size() == 1 && problems[0].fix == ReadinessFix::None, "a task SAC cannot learn is one problem, without a fix");

    auto const choices = editor::InputChoices(task, Network::Critic);
    auto const offers = [&choices](std::string const& choice) {
        return std::find(choices.begin(), choices.end(), choice) != choices.end();
    };
    Check(offers("action") && offers("action.valve") && offers("action.pump"), "the critic offers the actions");
    Check(editor::InputChoices(task, Network::Actor).size() == 1, "the actor does not");
}

void Maps()
{
    Check(editor::ActionMapOf(ContinuousTask, "valve") == "clip" && editor::ActionMapOf(ContinuousTask, "pump") == "clip",
        "the map of a group, clip when it says nothing");
    std::string const none = editor::WithActionMap(ContinuousTask, "task.json", {"valve"}, "none");
    Check(editor::ActionMapOf(none, "valve") == "none" && editor::ActionMapOf(none, "pump") == "clip",
        "one group changes, the others keep their map");
    Check(Task(none.c_str()).actions.front().mapping == schema::ActionMapping::None, "the parser reads it back");
    Check(editor::WithActionMap(none, "task.json", {"valve"}, "none") == none, "the same map changes nothing");
    auto const refused = [](char const* text, char const* group, char const* map) {
        try
        {
            (void)editor::WithActionMap(text, "task.json", {group}, map);
        }
        catch (std::runtime_error const&)
        {
            return true;
        }
        return false;
    };
    Check(refused(ChoiceTask, "gate", "clip"), "a choice has no map");
    Check(refused(ContinuousTask, "valve", "bogus"), "the parser refuses an unknown map");
}

} // namespace

int main()
{
    try
    {
        Catalog();
        Refusals();
        TheNextTraining();
        RepairsTheNetwork();
        Problems();
        Maps();
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    return failures == 0 ? 0 : 1;
}
