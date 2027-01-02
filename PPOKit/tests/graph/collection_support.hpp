// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Projects and scripted games for the tests of the collections shared between learners.
 */
#pragma once

#include "ppokit/algorithms/algorithm.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "ppokit/schema/train_schema.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace ppokit::tests::collection {

/** @brief What varies between the projects under test. */
struct Variant final
{
    std::string name;
    /** @brief "gru", "lstm" or none, in the actor; the critic of one agent has the same, `criticMemory` allowing. */
    std::string memory;
    bool criticMemory = true;
    /** @brief Running statistics of the observations. */
    bool normalizes = false;
    /** @brief More of the "ppo" section of training.json. */
    std::string settings;
    /** @brief One agent: the critic shares the first block of the actor. */
    bool shares = false;
    /** @brief A team: the critic reads the observations themselves (concat of all of them). */
    bool criticReadsObservation = false;
    /** @brief A separate recurrent block for a team critic. */
    std::string teamMemory;
};

/** @brief Agents at most, and environments of every training. */
inline constexpr std::size_t TeamCapacity = 4;
inline constexpr std::size_t Environments = 8;
/** @brief Steps of each environment per update: sequences of 5 steps leave a shorter one at the end. */
inline constexpr std::size_t Steps = 23;

/** @brief Every head, components active in some states only, a mask of categories, a set and a grid. */
inline std::string TaskText(bool team, Variant const& variant)
{
    std::string const normalize = variant.normalizes ? R"(, "normalize": "running")" : "";
    std::string const width = variant.criticReadsObservation ? "27" : "6";
    std::string const others = variant.criticReadsObservation
        ? R"({ "size": 9 })" : R"({ "set": { "capacity": 3, "fields": ["x", "y", "present"], "mask": "present" } })";
    std::string const teamPart = !team ? "" : R"("agents": { "min": 1, "max": 4 },
      "critic": { "own": { "size": )" + width + R"( }, "team_mean": { "size": )" + width + R"( },
        "team_max": { "size": )" + width + R"( }, "living_fraction": { "size": 1 }, "team_fraction": { "size": 1 } },)";
    return R"({
      "schema": "ppokit.task/1", "name": "shared", "namespace": "shared", )" + teamPart + R"(
      "observation": {
        "state": { "fields": ["a", "b", "c", "d"])" + normalize + R"( },
        "flags": { "fields": ["ready", "armed"] },
        "allowed": { "size": 3 },
        "others": )" + others + R"(,
        "screen": { "size": 9 }
      },
      "actions": {
        "move": { "head": "gaussian", "names": ["u", "v"], "bounds": [-1, 1], "map": "clip",
                  "active": { "v": { "when": "ready", "above": 0.5 } } },
        "press": { "head": "bernoulli", "names": ["press"], "active": { "press": { "when": "armed", "at_most": 0.5 } } },
        "pick": { "head": "categorical", "names": ["pick"], "categories": 3, "mask": "allowed" }
      },
      "rewards": { "Score": { "label": "score" } }
    })";
}

/** @brief An actor with a convolution, attention, both poolings and, when the variant remembers, a memory. */
inline std::string NetworkText(bool team, Variant const& variant)
{
    std::string const remembers = variant.memory.empty() ? R"({ "type": "dense", "width": 6, "activation": "tanh" })"
                                                         : R"({ "type": ")" + variant.memory + R"(", "width": 6 })";
    std::string const criticRemembers = variant.memory.empty() || !variant.criticMemory
        ? R"({ "type": "dense", "width": 5, "activation": "relu" })"
        : R"({ "type": ")" + variant.memory + R"(", "width": 5 })";
    std::string const inputs = R"(
          "state": { "type": "input", "from": "observation.state" },
          "flags": { "type": "input", "from": "observation.flags" },
          "allowed": { "type": "input", "from": "observation.allowed" },
          "others": { "type": "input", "from": "observation.others" },
          "screen": { "type": "input", "from": "observation.screen" },)";
    std::string const actor = R"("actor": { "nodes": {)" + inputs + R"(
          "own": { "type": "dense", "width": 7, "activation": "tanh" },
          "look": { "type": "conv2d", "channels": 1, "height": 3, "width": 3, "filters": 3, "kernel": 2, "stride": 1, "activation": "relu" },
          "each": { "type": "entity_encoder", "width": 7, "activation": "tanh" },
          "attend": { "type": "masked_attention" },
          "highest": { "type": "masked_pool", "mode": "max" },
          "average": { "type": "masked_pool", "mode": "mean" },
          "all": { "type": "concat" },
          "summary": )" + remembers + R"(,
          "move": { "type": "gaussian_head" }, "press": { "type": "bernoulli_head" }, "pick": { "type": "categorical_head" } },
        "edges": [ ["state", "own"], ["screen", "look"], ["others", "each"], ["own", "attend.query"], ["each", "attend.set"],
          ["each", "highest"], ["each", "average"], ["own", "all.in1"], ["flags", "all.in2"], ["allowed", "all.in3"],
          ["look", "all.in4"], ["attend", "all.in5"], ["highest", "all.in6"], ["average", "all.in7"], ["all", "summary"],
          ["summary", "move"], ["summary", "press"], ["summary", "pick"] ] })";
    // The same without the heads that a critic does not have; the features of a team are then the observation.
    std::string const blind = R"("actor": { "nodes": {
          "state": { "type": "input", "from": "observation.state" }, "flags": { "type": "input", "from": "observation.flags" },
          "allowed": { "type": "input", "from": "observation.allowed" }, "others": { "type": "input", "from": "observation.others" },
          "screen": { "type": "input", "from": "observation.screen" }, "seen": { "type": "concat" },
          "own": { "type": "mlp", "layers": 1, "width": 9, "activation": "tanh" },
          "move": { "type": "gaussian_head" }, "press": { "type": "bernoulli_head" }, "pick": { "type": "categorical_head" } },
        "edges": [ ["state", "seen.in1"], ["flags", "seen.in2"], ["allowed", "seen.in3"], ["others", "seen.in4"], ["screen", "seen.in5"],
          ["seen", "own"], ["own", "move"], ["own", "press"], ["own", "pick"] ] })";
    if (team)
    {
        std::string const trunk = variant.teamMemory.empty()
            ? R"({ "type": "mlp", "layers": 1, "width": 11, "activation": "relu" })"
            : R"({ "type": ")" + variant.teamMemory + R"(", "width": 11 })";
        return R"({ "schema": "ppokit.graph/2", )" + (variant.criticReadsObservation ? blind : actor) + R"(,
          "critic": { "nodes": {
              "own": { "type": "input", "from": "critic.own" }, "mean": { "type": "input", "from": "critic.team_mean" },
              "max": { "type": "input", "from": "critic.team_max" }, "living": { "type": "input", "from": "critic.living_fraction" },
              "team": { "type": "input", "from": "critic.team_fraction" }, "all": { "type": "concat" },
              "trunk": )" + trunk + R"(, "value": { "type": "value" } },
            "edges": [ ["own", "all.in1"], ["mean", "all.in2"], ["max", "all.in3"], ["living", "all.in4"], ["team", "all.in5"],
              ["all", "trunk"], ["trunk", "value"] ] },
          "team_critic": { "features": ")" + (variant.criticReadsObservation ? "seen" : "summary") + R"(", "own": "critic.own",
            "mean": "critic.team_mean", "max": "critic.team_max", "living_fraction": "critic.living_fraction",
            "team_fraction": "critic.team_fraction" } })";
    }
    std::string const share = variant.shares ? R"(, "share": "own")" : "";
    return R"({ "schema": "ppokit.graph/2", )" + actor + R"(,
      "critic": { "nodes": {
          "state": { "type": "input", "from": "observation.state" }, "screen": { "type": "input", "from": "observation.screen" },
          "own": { "type": "dense", "width": 7, "activation": "tanh")" + share + R"( }, "all": { "type": "concat" },
          "summary": )" + criticRemembers + R"(, "value": { "type": "value" } },
        "edges": [ ["state", "own"], ["own", "all.in1"], ["screen", "all.in2"], ["all", "summary"], ["summary", "value"] ] } })";
}

inline std::string TrainingText(Variant const& variant, bool perEnvironment)
{
    return R"({ "schema": "ppokit.train/1", )" + std::string(perEnvironment ? R"("random": "per_environment", )" : "")
        + R"("ppo": { "environments": )" + std::to_string(Environments) + R"(, "rollout_steps": )" + std::to_string(Environments * Steps)
        + R"(, "minibatch": 40, "epochs": 2, "sequence_length": 5, "seed": 11)" + variant.settings + " } }";
}

/** @brief A project under test, read from its texts. */
struct Project final
{
    Project(bool isTeam, Variant const& variant, bool perEnvironment = true)
        : team(isTeam), task(schema::ParseTaskSchema(TaskText(isTeam, variant), "task.json")),
          graphs(schema::ParseBlockGraph(NetworkText(isTeam, variant), "network.json", task)),
          plan(schema::ParseTrainingPlan(TrainingText(variant, perEnvironment), "training.json")),
          identity(schema::ArtifactIdentityOf(task, graphs))
    {
    }

    algorithms::AlgorithmSetup Setup(std::size_t collects = 0) const { return {task, graphs, plan, {}, collects}; }

    bool team;
    schema::TaskSchema task;
    schema::BlockGraphSchema graphs;
    schema::TrainingPlan plan;
    artifacts::ArtifactIdentity identity;
};

/**
 * @brief A game that depends on its number and on the actions alone: played by a learner or by a
 *        collector, it is the same game as long as the actions are the same.
 * @details A team changes from an episode to the next; its agents are destroyed, and some come
 * back. The rows of those that are not there hold garbage, as a host may leave.
 */
class Game final
{
public:
    Game(Project const& project, std::size_t number)
        : agents_(project.task.maximumAgents), observationSize_(project.task.observation.size), actionSize_(project.task.actionSize),
          draw_(static_cast<std::uint32_t>(1000 + number)), observations(agents_ * observationSize_), actions(agents_ * actionSize_),
          rewards(agents_), available(agents_, 1), members_(agents_, 1)
    {
        Reset();
    }

    void Reset()
    {
        bool any = false;
        while (!any)
        {
            for (std::size_t agent = 0; agent < agents_; ++agent)
            {
                members_[agent] = agents_ == 1 || draw_() % 3 != 0 ? 1 : 0;
                any = any || members_[agent] != 0;
            }
        }
        available = members_;
        memory_ = 0.F;
        See();
    }

    /** @brief Between two steps, now and then: the state the next action is chosen on is not the one last observed. */
    void Move()
    {
        if (draw_() % 9 == 0)
        {
            See();
        }
    }

    /** @brief Plays `actions`: `observations`, `available`, `rewards` and `end` are those of the step. */
    void Step()
    {
        for (float const action : actions)
        {
            memory_ = 0.7F * memory_ + 0.1F * action;
        }
        std::uint32_t const fate = draw_() % 40;
        end = fate < 2 ? runtime::StepEnd::Terminated : fate == 2 ? runtime::StepEnd::Truncated : runtime::StepEnd::Running;
        for (std::size_t agent = 0; agent < agents_; ++agent)
        {
            if (agents_ != 1 && members_[agent] != 0)
            {
                available[agent] = draw_() % (available[agent] != 0 ? 12 : 4) != 0 ? available[agent] : (available[agent] != 0 ? 0 : 1);
            }
            rewards[agent] = 0.3 * static_cast<double>(memory_) + Unit() - static_cast<double>(actions[agent * actionSize_]) * 0.05;
        }
        See();
    }

private:
    float Unit() { return static_cast<float>(draw_() % 2001) / 1000.F - 1.F; }

    void See()
    {
        constexpr std::size_t Flags = 4;
        constexpr std::size_t Allowed = 6;
        constexpr std::size_t Others = 9;
        for (std::size_t agent = 0; agent < agents_; ++agent)
        {
            float* const row = observations.data() + agent * observationSize_;
            for (std::size_t value = 0; value < observationSize_; ++value)
            {
                row[value] = Unit() + memory_ * static_cast<float>(value % 3);
            }
            for (std::size_t flag = Flags; flag < Others; ++flag)
            {
                row[flag] = draw_() % 2 == 0 ? 1.F : 0.F;
            }
            row[Allowed + draw_() % 3] = 1.F;
            for (std::size_t other = 0; other < 3; ++other)
            {
                row[Others + other * 3 + 2] = draw_() % 3 == 0 ? 0.F : 1.F;
            }
            if (available[agent] == 0)
            {
                std::fill_n(row, observationSize_, 1e30F);
            }
        }
    }

    std::size_t agents_;
    std::size_t observationSize_;
    std::size_t actionSize_;
    std::mt19937 draw_;
    float memory_ = 0.F;

public:
    std::vector<float> observations;
    std::vector<float> actions;
    std::vector<double> rewards;
    std::vector<std::uint8_t> available;
    runtime::StepEnd end = runtime::StepEnd::Running;

private:
    std::vector<std::uint8_t> members_;
};

/** @brief The buffers of some games, one pointer per environment, as every interface takes them. */
struct Buffers final
{
    explicit Buffers(std::vector<Game*> const& games)
    {
        for (Game* const game : games)
        {
            observations.push_back(game->observations.data());
            available.push_back(game->available.data());
            actions.push_back(game->actions.data());
            rewards.push_back(game->rewards.data());
        }
        ends.resize(games.size());
    }

    std::vector<float const*> observations;
    std::vector<std::uint8_t const*> available;
    std::vector<float*> actions;
    std::vector<double const*> rewards;
    std::vector<runtime::StepEnd> ends;
};

inline void StepAll(std::vector<Game*> const& games, Buffers& buffers)
{
    for (std::size_t index = 0; index < games.size(); ++index)
    {
        games[index]->Step();
        buffers.ends[index] = games[index]->end;
        // Step replaces the availability in place: the pointers stay those of the buffers.
        buffers.available[index] = games[index]->available.data();
    }
}

/** @brief After a step was observed. */
inline void GoOn(std::vector<Game*> const& games)
{
    for (Game* const game : games)
    {
        if (runtime::EndsEpisode(game->end))
        {
            game->Reset();
        }
        else
        {
            game->Move();
        }
    }
}

} // namespace ppokit::tests::collection
