// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/schema/train_schema.hpp
 * @brief Training plan read from `train.json`: PPO hyper-parameters, optimizer and probes.
 *
 * @code{.json}
 * {
 *   "schema": "ppokit.train/1",
 *   "ppo": { "gamma": 0.995, "rollout_steps": 4096, "actor_learning_rate": 1e-4 },
 *   "optimizer": { "adam": "reference" },
 *   "probes": { "every": 10 }
 * }
 * @endcode
 *
 * "algorithm" names what learns: "ppo" (one agent) and "mappo" (a team) read the "ppo" section,
 * "dqn" reads a "dqn" section (ppokit/core/dqn_settings.hpp), "sac" a "sac" section
 * (ppokit/core/sac_settings.hpp). Without it, PPO or MAPPO, as the task has one agent or several.
 *
 * A PPO parameter the file does not set takes its default (ppokit/core/ppo_parameters.hpp
 * lists them all). Probes (ppokit/graph/probes.hpp) measure the network blocks every `every`
 * updates; they are off without the section. A curriculum is not declared here: it is the
 * curriculum file of the project (ppokit/runtime/curriculum.hpp).
 *
 * "random": "per_environment" (PPO and MAPPO) gives each environment a generator of its own for
 * its actions (ppokit/graph/environment_random.hpp): what an environment plays no longer depends
 * on the others, so several collectors may share the environments. Without the key one generator
 * serves them all, in turn.
 */
#pragma once

#include "ppokit/core/dqn_settings.hpp"
#include "ppokit/core/imitation_settings.hpp"
#include "ppokit/core/ppo_parameters.hpp"
#include "ppokit/core/sac_settings.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ppokit::schema {

/**
 * @brief The "improve" section: a training of PPO or SAC that goes on from a copy (ppokit/algorithms/starting_point.hpp).
 */
struct Improvement final
{
    /** @brief A policy file of the project, relative to it, whose actor is the first one; empty: none. */
    std::string policy;
    /** @brief SAC: the demonstrations of the project are the first steps of the replay memory. */
    bool demonstrations = false;
    /** @brief Exploration of the first actor, as a share of half the range of a command. */
    double deviation = 0.2;
    /**
     * @brief Updates during which the critic learns alone, so that the actor is not led by a critic that knows nothing.
     *        SAC with demonstrations makes their gradient steps at once, on the demonstrations: nothing is played for them.
     */
    std::size_t criticUpdates = 5;

    bool Asked() const noexcept { return !policy.empty() || demonstrations; }
};

/** @brief The one value of the "random" key. */
inline constexpr char const* RandomPerEnvironment = "per_environment";

/** @brief Validated content of train.json. */
struct TrainingPlan final
{
    /** @brief Name of the algorithm as the file gives it; empty when it does not. */
    std::string algorithm;
    /** @brief PPO hyper-parameters: the file's values, defaults for the others. */
    core::PpoParameterValues ppo;
    /** @brief DQN parameters: the file's values, defaults for the others. */
    core::DqnSettings dqn;
    /** @brief SAC parameters: the file's values, defaults for the others. */
    core::SacSettings sac;
    /** @brief Parameters of the learning by imitation: the file's values, defaults for the others. */
    core::ImitationSettings imitation;
    /** @brief What the training starts from; nothing asked: from scratch. */
    Improvement improvement;
    /** @brief Updates between two probed updates; 0 when the probes are off. */
    std::size_t probeEvery = 0;
    /** @brief "random": "per_environment": the actions of each environment are drawn from its own generator. */
    bool randomPerEnvironment = false;

    /** @brief The algorithm that learns a task of one agent, or of a `team`. */
    std::string AlgorithmFor(bool team) const
    {
        return algorithm.empty() ? (team ? "mappo" : "ppo") : algorithm;
    }

    // What the collection of the steps needs, whatever the algorithm.
    bool Dqn() const noexcept { return algorithm == "dqn"; }
    bool Sac() const noexcept { return algorithm == "sac"; }
    /** @brief Learns from the demonstrations of the project: a training steps no environment (RolloutSteps is 0). */
    bool Imitates() const noexcept { return algorithm == "imitation"; }
    /**
     * @brief Learns from a memory of past steps (DQN, SAC), with settings and metrics of its own. PPO and
     *        MAPPO do not: they learn from the last steps, with a critic that values the state alone.
     */
    bool Replays() const noexcept { return Dqn() || Sac(); }
    /** @brief Trains the critic of network.json: DQN has none, and a copy needs no value. */
    bool TrainsCritic() const noexcept { return !Dqn() && !Imitates(); }
    /** @brief The section of the file that holds the parameters and the seed. */
    char const* Section() const noexcept { return Dqn() ? "dqn" : Sac() ? "sac" : Imitates() ? "imitation" : "ppo"; }
    /** @brief Environment steps collected per update, all environments together. */
    std::size_t RolloutSteps() const noexcept
    {
        return Dqn() ? dqn.Whole(core::DqnParameter::RolloutSteps)
            : Sac()  ? sac.Whole(core::SacParameter::RolloutSteps)
            : Imitates() ? 0
                         : ppo.RolloutSteps();
    }
    std::size_t Environments() const noexcept
    {
        return Dqn() ? dqn.Whole(core::DqnParameter::Environments)
            : Sac()  ? sac.Whole(core::SacParameter::Environments)
            : Imitates() ? 1
                         : ppo.Environments();
    }
    /**
     * @brief Updates that only fill the replay memory: they teach nothing.
     * @param resumed Of a session that goes on with a training: it waits for a minibatch alone.
     * @param remembered Decisions of the demonstrations it starts from ("improve"), already in the memory.
     */
    std::size_t UpdatesBeforeLearning(bool resumed, std::size_t remembered) const noexcept
    {
        if (!Sac()) return 0;
        std::size_t const wanted = resumed ? sac.Whole(core::SacParameter::Minibatch) : sac.StepsBeforeLearning();
        return wanted <= remembered ? 0 : (wanted - remembered - 1) / RolloutSteps();
    }
    std::size_t SequenceLength() const noexcept { return ppo.SequenceLength(); }
    /** @brief The PPO settings; with another algorithm, its discount, seed and optimizer among PPO's defaults. */
    core::PpoSettings Settings() const noexcept
    {
        core::PpoSettings settings = ppo.Settings();
        if (Dqn())
        {
            settings.gamma = dqn[core::DqnParameter::Gamma];
            settings.seed = static_cast<decltype(settings.seed)>(dqn[core::DqnParameter::Seed]);
        }
        if (Sac())
        {
            settings.gamma = sac[core::SacParameter::Gamma];
            settings.seed = static_cast<decltype(settings.seed)>(sac[core::SacParameter::Seed]);
        }
        if (Imitates())
        {
            settings.seed = static_cast<decltype(settings.seed)>(imitation[core::ImitationParameter::Seed]);
        }
        return settings;
    }
};

/** @brief The names "algorithm" accepts. */
inline constexpr char const* TrainingAlgorithms[] = {"ppo", "mappo", "dqn", "sac", "imitation"};

/** @brief Whether update `update` (counted from 1) is probed with probes every `every` updates. */
constexpr bool ProbesDue(std::size_t every, std::uint64_t update) noexcept
{
    return every != 0 && update % every == 0;
}

/**
 * @brief Reads only the "ppo" section of a train.json text (no task needed).
 * @throws SchemaError naming the faulty key, e.g.
 *         "train.json: ppo.gama: unknown PPO parameter (did you mean 'gamma'?)".
 */
core::PpoParameterValues ParsePpoParameters(std::string_view text, std::string_view sourceName);

/**
 * @brief Reads only the "probes" section of a train.json text (no task needed).
 * @return Updates between two probed updates, 0 when the section is absent.
 */
std::size_t ParseProbeEvery(std::string_view text, std::string_view sourceName);

/**
 * @brief Parses and validates a training plan.
 * @throws SchemaError naming the faulty key, e.g.
 *         "train.json: ppo.gama: unknown PPO parameter (did you mean 'gamma'?)".
 */
TrainingPlan ParseTrainingPlan(std::string_view text, std::string_view sourceName);

/** @brief Reads and parses a training plan file. */
TrainingPlan LoadTrainingPlan(std::filesystem::path const& path);

} // namespace ppokit::schema
