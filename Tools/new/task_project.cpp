// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief A new project around a task of one's own: what ppokit-new --task and the "New project" of the studio write.
 * @details Everything is there but the game: task.cpp has one line to fill in for each thing the task names. The
 * other files follow from the task, so the project builds, trains and is evaluated as it is written.
 */
#include "project_files.hpp"
#include "project_texts.hpp"

#include "ppokit/schema/task_codegen.hpp"
#include "ppokit/tools/scaffold.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ppokit::tools {
namespace {

using detail::Replace;
using schema::ActionHead;

constexpr char TaskHpp[] = R"(// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file task.hpp
 * @brief What the game of @NAME@ holds. Its rules are in task.cpp.
 */
#pragma once

// The names of task.json, written again at each build.
#include "@NAME@_layout.hpp"

#include "ppokit/runtime/step_end.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <random>

namespace @NAMESPACE@ {

using Slot = TaskLayout::Observation::Slot;
using Component = TaskLayout::Action::Component;
using Channel = TaskLayout::Reward::Channel;
using Observation = std::array<float, TaskLayout::Observation::Size>;
using Action = std::array<float, TaskLayout::Action::Size>;
using Rewards = std::array<double, TaskLayout::Reward::Count>;
using ppokit::runtime::StepEnd;

/** @brief Where a name of task.json is in its array: rewards[At(Channel::@FIRST_REWARD@)]. */
template<typename Name>
constexpr std::size_t At(Name name)
{
    return static_cast<std::size_t>(name);
}

class @TYPE@Task final
{
public:
    /** @brief Steps of an episode that is neither won nor lost. */
    static constexpr int StepLimit = 200;

    explicit @TYPE@Task(std::uint32_t seed) : random_(seed) {}

    /** @brief Starts an episode. */
    void Reset();
    /** @brief Plays one step: what the agent chose comes in, what it earned goes out. */
    StepEnd Step(Action const& action, Rewards& rewards);
    /** @brief What the agent sees now. */
    Observation Observe() const;
    /** @brief Whether the episode was won. */
    bool Won() const { return won_; }

private:
    // Add what your game holds here: positions, speeds...
    std::mt19937 random_;
    int steps_ = 0;
    bool won_ = false;
};

} // namespace @NAMESPACE@
)";

constexpr char TaskCpp[] = R"(// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file task.cpp
 * @brief The rules of @NAME@, to fill in: one line for each thing task.json names.
 */
#include "task.hpp"

#include <algorithm>

namespace @NAMESPACE@ {

void @TYPE@Task::Reset()
{
    steps_ = 0;
    won_ = false;
    // Put your game at its start. random_ can make each episode different.
}

StepEnd @TYPE@Task::Step(Action const& action, Rewards& rewards)
{
    // 1. What the agent chose. [[maybe_unused]] can go once your game reads the value.
@ACTIONS@
    // 2. Move your game by one step.
    ++steps_;

    // 3. What this step earns. The weights of task.json multiply these points.
@REWARDS@
    // 4. Is the episode won, or lost? It also stops after StepLimit steps.
    won_ = false;
    bool const lost = false;
    if (won_ || lost) return StepEnd::Terminated;
    return steps_ < StepLimit ? StepEnd::Running : StepEnd::Truncated;
}

Observation @TYPE@Task::Observe() const
{
    // What the agent sees. Numbers between -1 and 1 are the easiest to learn from.
    Observation seen{};
@OBSERVATIONS@
    return seen;
}

} // namespace @NAMESPACE@
)";

constexpr char EnvironmentCpp[] = R"(// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file environment.cpp
 * @brief Gives the game of task.cpp to ppokit-run. Nothing to change here.
 */
#include "task.hpp"

#include "ppokit/environment/sdk.hpp"

#include <algorithm>
#include <filesystem>

namespace {
using namespace @NAMESPACE@;

class @TYPE@Environment final
{
public:
    /** @brief The metrics of task.json: "success". */
    static constexpr std::size_t MetricCount = 1;

    @TYPE@Environment(std::filesystem::path const& /*project*/, std::uint64_t seed)
        : task_(static_cast<std::uint32_t>(seed))
    {
    }

    void Reset(float* observation, float* /*world*/)
    {
        task_.Reset();
        Show(observation);
    }

    StepEnd Step(float const* action, float* observation, float* /*world*/, double* rewards)
    {
        Action chosen{};
        std::copy_n(action, chosen.size(), chosen.begin());
        Rewards points{};
        StepEnd const end = task_.Step(chosen, points);
        for (std::size_t channel = 0; channel < points.size(); ++channel)
        {
            rewards[channel] = weights_[channel] * points[channel];
        }
        Show(observation);
        return end;
    }

    void EpisodeMetrics(double* metrics) const { metrics[0] = task_.Won() ? 1.0 : 0.0; }

    void SetWeights(double const* weights) { std::copy_n(weights, weights_.size(), weights_.begin()); }

    void Weights(double* weights) const { std::copy(weights_.begin(), weights_.end(), weights); }

private:
    void Show(float* observation) const
    {
        Observation const seen = task_.Observe();
        std::copy(seen.begin(), seen.end(), observation);
    }

    @TYPE@Task task_;
    Rewards weights_ = TaskLayout::Reward::DefaultWeights;
};
} // namespace

PPOKIT_ENVIRONMENT(@TYPE@Environment, TaskLayout::Name, TaskLayout::Observation::Size, TaskLayout::Action::Size,
    TaskLayout::Reward::Count, 0)
)";

constexpr char SuiteJson[] = R"({
  "schema": "ppokit.eval/1",
  "suite": "@NAME@_validation",
  "seeds": [2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008],
  "episodes": 4,
  "policy": "deterministic",
  "during_training": { "every_updates": 10 },
  "gates": {
    "success.rate": ">= 0.9"
  },
  "best": [
    { "metric": "success.rate", "prefer": "higher" },
    { "metric": "mean_return", "prefer": "higher" }
  ]
}
)";

constexpr char ReadmeMd[] = R"(# @NAME@

A game of your own, to write. The project is whole: it builds and it trains as it is. Only the
game is missing: the agent sees zeros and earns nothing until you fill in `task.cpp`.

## 1. Write the game

`task.cpp` has one line for each thing you named. Fill it in, in this order:

1. `Reset`: put the game at its start.
2. `Step`: read what the agent chose, move the game by one step, give the points, then say
   whether the episode is won or lost.
3. `Observe`: write what the agent sees.

What the game holds between two steps (positions, speeds...) goes in the class, in `task.hpp`.
Nothing to change in `environment.cpp`: it gives your game to PPOStudio.

## 2. Build it

In this folder; the second line again after each change of the C++ or of `task.json`:

```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="@PREFIX@"
cmake --build build --config Release
```

The path at the end of the first line is the folder PPOStudio is installed in.

## 3. Train it and watch it

Open this folder in `ppokit-studio`: Train, then Evaluate and Play. Or in a terminal:

```
ppokit-run check --project .
ppokit-run train --project .
ppokit-run eval --project .
ppokit-run play --project .
```

`check` tries the game before any training and names what is still empty, such as a number
that never changes. `eval` counts the episodes won. `play` prints what each episode returned;
to see your game drawn, look at `visualiser.cpp` in a project made with `--template pong`.

## The files

| File | What it is |
|------|------------|
| `task.json` | what the agent sees, what it can do, what earns points |
| `task.cpp`, `task.hpp` | the game |
| `environment.cpp` | gives the game to PPOStudio |
| `network.json` | the network of the agent |
| `training.json` | how it learns |
| `eval/validation.json` | the episodes that measure it, every 10 updates of a training |
| `project.json` | name of the project, and what runs it |
| `components/` | your own blocks for the network |
| `checkpoints/` | what a training writes |

A new observation, action or reward is added in `task.json` (the Environment page of the
studio), then gets its line in `task.cpp`. The agent sees a new observation only once it has
an input in `network.json` too (the Network page), linked to `features`, in the actor and in
the critic. A value added to an observation that is already there needs no change of the network.
)";

/** @brief Refuses the tasks whose game needs more than the C++ written here, instead of leaving a part out. */
void RequireCovered(schema::TaskSchema const& task)
{
    struct Part final
    {
        bool present;
        char const* what;
    };
    for (Part const& part : {Part{task.maximumAgents > 1, "several agents"}, Part{task.critic.has_value(), "a critic input"},
             Part{task.world.has_value(), "a world"}, Part{!task.scenario.empty(), "scenario parameters"}})
    {
        if (part.present)
        {
            throw std::invalid_argument(std::string("a project written from its task cannot have ") + part.what
                + ": start from a template instead");
        }
    }
    for (schema::ObservationGroup const& group : task.observation.groups)
    {
        if (group.isSet || group.featureNames.empty())
        {
            throw std::invalid_argument("observation." + group.name + ": name its values, such as \"fields\": [\"x\", \"y\"]");
        }
    }
    for (schema::ActionGroup const& group : task.actions)
    {
        if (group.head != ActionHead::Gaussian) continue;
        // The game holds floats: a bound beyond them is infinite, and two that are too close are the same.
        bool const held = std::max(std::abs(group.lowerBound), std::abs(group.upperBound)) <= std::numeric_limits<float>::max();
        if (!held || static_cast<float>(group.lowerBound) == static_cast<float>(group.upperBound))
        {
            throw std::invalid_argument("actions." + group.name + ".bounds: give two different numbers between -3.4e+38 and 3.4e+38, "
                                        "the limits of a float");
        }
    }
    if (task.metrics.size() != 1 || task.metrics.front().name != "success" || task.metrics.front().kind != schema::MetricKind::Flag)
    {
        throw std::invalid_argument("metrics: declare whether an episode was won, and nothing else: "
                                    "\"success\": { \"kind\": \"flag\" }");
    }
}

/** @brief Name of the variable that holds an action: the word of the task, or that word and '_' where C++ or task.cpp has it already. */
std::string VariableName(std::string const& component)
{
    // The other names Step declares, then macros of the standard headers and of the GNU dialect.
    static std::set<std::string> const Taken{"action", "rewards", "lost", "errno", "stdin", "stdout", "stderr", "linux", "unix"};
    std::string const name = schema::ToCamelCase(component);
    return schema::IsCppKeyword(name) || Taken.count(name) != 0 ? name + "_" : name;
}

std::string FloatLiteral(double value)
{
    return nlohmann::json(value).dump() + "F";
}

/** @brief One action read in its own type: an amount within its bounds, yes or no, or the number of a choice. */
std::string ActionLine(schema::ActionGroup const& group, std::string const& component)
{
    std::string const value = "action[At(Component::" + schema::ToPascalCase(component) + ")]";
    std::string const start = "    [[maybe_unused]] ";
    switch (group.head)
    {
    case ActionHead::Bernoulli:
        return start + "bool const " + VariableName(component) + " = " + value + " > 0.5F;\n";
    case ActionHead::Categorical:
        return start + "int const " + VariableName(component) + " = static_cast<int>(" + value + "); // 0 to "
            + std::to_string(group.categories - 1) + "\n";
    case ActionHead::Gaussian:
        break;
    }
    // Only "clip" leaves the bounds to the game.
    bool const clipped = group.mapping == schema::ActionMapping::Clip;
    return start + "float const " + VariableName(component) + " = "
        + (clipped ? "std::clamp(" + value + ", " + FloatLiteral(group.lowerBound) + ", " + FloatLiteral(group.upperBound) + ")" : value)
        + ";\n";
}

std::string ActionLines(schema::TaskSchema const& task)
{
    std::string lines;
    for (schema::ActionGroup const& group : task.actions)
        for (std::string const& component : group.componentNames) lines += ActionLine(group, component);
    return lines;
}

std::string RewardLines(schema::TaskSchema const& task)
{
    std::string lines;
    for (schema::RewardChannel const& channel : task.rewards)
        lines += "    rewards[At(Channel::" + schema::ToPascalCase(channel.name) + ")] = 0.0;\n";
    return lines;
}

/** @brief Whether the value at `slot` of the observation allows a choice of an action ("mask"): zero would allow none. */
bool AllowsAChoice(schema::TaskSchema const& task, std::size_t slot)
{
    return std::any_of(task.actions.begin(), task.actions.end(), [slot](schema::ActionGroup const& group) {
        return group.maskOffset && slot >= *group.maskOffset && slot < *group.maskOffset + group.Size() * group.categories;
    });
}

std::string ObservationLines(schema::TaskSchema const& task)
{
    std::string lines;
    std::size_t slot = 0;
    for (schema::ObservationGroup const& group : task.observation.groups)
    {
        lines += "    // " + group.name + "\n";
        for (std::string const& value : group.featureNames)
            lines += "    seen[At(Slot::" + schema::ToPascalCase(value) + ")] = " + (AllowsAChoice(task, slot++) ? "1.0F;\n" : "0.0F;\n");
    }
    return lines;
}

/** @brief The network.json of a new project: for each network, the observations joined, two small layers and what comes out. */
class NetworkText final
{
public:
    explicit NetworkText(schema::TaskSchema const& task) : task_(task) {}

    std::string Text() const
    {
        return "{\n  \"schema\": \"ppokit.graph/2\",\n  \"actor\": " + Network(Heads()) + ",\n  \"critic\": "
            + Network({{"value", "value"}}) + "\n}\n";
    }

private:
    /** @brief A node that ends a network: its name and its type. */
    using Head = std::pair<std::string, std::string>;

    /** @brief One head per kind of action, named like the action when it is the only one of its kind. */
    std::vector<Head> Heads() const
    {
        struct Kind final
        {
            ActionHead head;
            char const* several;
        };
        std::vector<Head> heads;
        for (Kind const& kind : {Kind{ActionHead::Gaussian, "amounts"}, Kind{ActionHead::Bernoulli, "switches"},
                 Kind{ActionHead::Categorical, "choices"}})
        {
            std::vector<std::string> names;
            for (schema::ActionGroup const& group : task_.actions)
                if (group.head == kind.head) names.push_back(group.name);
            if (!names.empty())
                heads.emplace_back(names.size() == 1 ? names.front() : kind.several, std::string(schema::ActionHeadName(kind.head)) + "_head");
        }
        return heads;
    }

    std::string Network(std::vector<Head> const& heads) const
    {
        std::set<std::string> taken;
        auto const unique = [&taken](std::string name) {
            while (!taken.insert(name).second) name += "_";
            return name;
        };
        std::string nodes;
        std::string edges;
        auto const add = [&nodes](std::string const& name, std::string const& what) {
            nodes += (nodes.empty() ? "" : ",\n") + ("      \"" + name + "\": { \"type\": " + what + " }");
        };
        auto const wire = [&edges](std::string const& from, std::string const& to) {
            edges += (edges.empty() ? "[\"" : ", [\"") + from + "\", \"" + to + "\"]";
        };
        // The observations first: they keep the words of the task.
        std::vector<std::string> inputs;
        for (schema::ObservationGroup const& group : task_.observation.groups)
        {
            inputs.push_back(unique(group.name));
            add(inputs.back(), "\"input\", \"from\": \"observation." + group.name + "\"");
        }
        std::string const features = unique("features");
        std::string const trunk = unique("trunk");
        add(features, "\"concat\"");
        add(trunk, R"("mlp", "layers": 2, "width": 32, "activation": "tanh")");
        for (std::size_t index = 0; index < inputs.size(); ++index) wire(inputs[index], features + ".in" + std::to_string(index + 1));
        wire(features, trunk);
        for (auto const& [name, type] : heads)
        {
            std::string const head = unique(name);
            add(head, "\"" + type + "\"");
            wire(trunk, head);
        }
        return "{\n    \"nodes\": {\n" + nodes + "\n    },\n    \"edges\": [ " + edges + " ]\n  }";
    }

    schema::TaskSchema const& task_;
};

} // namespace

std::filesystem::path WriteTaskProject(std::string const& name, std::filesystem::path const& into, std::string const& task)
{
    detail::RequireProjectName(name);
    schema::TaskSchema const read = schema::ParseTaskSchema(task, "task.json");
    // Refuses here the names that the first build would refuse.
    schema::RequireNewProjectNames(read);
    RequireCovered(read);

    auto const filled = [&name, &read](std::string text) {
        text = Replace(std::move(text), "@NAMESPACE@", read.cppNamespace);
        text = Replace(std::move(text), "@FIRST_REWARD@", schema::ToPascalCase(read.rewards.front().name));
        text = Replace(std::move(text), "@ACTIONS@", ActionLines(read));
        text = Replace(std::move(text), "@REWARDS@", RewardLines(read));
        text = Replace(std::move(text), "@OBSERVATIONS@\n", ObservationLines(read));
        text = Replace(Replace(std::move(text), "@SOURCES@", "environment.cpp task.cpp"), "@CURRICULUM@", "");
        return detail::Filled(std::move(text), name);
    };
    return detail::WriteProjectFiles(name, into, {
        {"project.json", filled(detail::ProjectJson)},
        {"task.json", task},
        {"network.json", NetworkText(read).Text()},
        {"training.json", filled(detail::TrainingJson)},
        {"eval/validation.json", filled(SuiteJson)},
        {"components/README.md", filled(detail::ComponentsReadme)},
        {"task.hpp", filled(TaskHpp)},
        {"task.cpp", filled(TaskCpp)},
        {"environment.cpp", filled(EnvironmentCpp)},
        {"CMakeLists.txt", filled(detail::CMakeListsTxt)},
        {"README.md", filled(ReadmeMd)},
        {".gitignore", filled(detail::GitIgnore)},
    });
}

} // namespace ppokit::tools
