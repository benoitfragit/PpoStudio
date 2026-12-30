// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/algorithms/collectors.hpp
 * @brief The collectors of PPO and MAPPO: the algorithm itself, which plays and never updates.
 * @details An algorithm whose rollouts can be shared (Sharing) has a line in the table at the end.
 */
#pragma once

#include "ppokit/algorithms/algorithm.hpp"
#include "ppokit/algorithms/mappo_algorithm.hpp"
#include "ppokit/algorithms/ppo_algorithm.hpp"
#include "ppokit/collection/collection.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ppokit::algorithms {

/** @brief Plays environments of a PPO rollout: as the host of a learner of one agent does, with one Value per step. */
class PpoCollector final : public collection::Collector
{
public:
    explicit PpoCollector(AlgorithmSetup const& setup)
        : algorithm_(setup), observations_(setup.collects * setup.task.observation.size),
          actions_(setup.collects * setup.task.actionSize), actionRows_(setup.collects),
          logProbabilities_(setup.collects), values_(setup.collects), valued_(setup.collects),
          valuedRows_(setup.collects), nextValues_(setup.collects), observationSize_(setup.task.observation.size),
          actionSize_(setup.task.actionSize)
    {
        for (std::size_t environment = 0; environment < setup.collects; ++environment)
        {
            actionRows_[environment] = actions_.data() + environment * actionSize_;
        }
    }

    std::size_t Environments() const noexcept override { return algorithm_.Environments(); }

protected:
    void LoadSnapshot(std::string_view snapshot) override { algorithm_.Exchange()->Load(snapshot); }
    void StartEpisodes() override { algorithm_.StartEpisodes(); }

    void Decide(float const* const* observations, std::uint8_t const* const*, float* const* actions) override
    {
        algorithm_.DecideAll(observations, actionRows_.data(), logProbabilities_.data(), values_.data());
        for (std::size_t environment = 0; environment < Environments(); ++environment)
        {
            // The host may change its buffers before the step is recorded.
            std::copy_n(observations[environment], observationSize_, observations_.data() + environment * observationSize_);
            std::copy_n(actionRows_[environment], actionSize_, actions[environment]);
        }
    }

    bool Record(float const* const* observations, std::uint8_t const* const*, double const* const* rewards,
        runtime::StepEnd const* ends) override
    {
        std::size_t valued = 0;
        for (std::size_t environment = 0; environment < Environments(); ++environment)
        {
            if (ends[environment] != runtime::StepEnd::Terminated)
            {
                valued_[valued] = static_cast<std::uint32_t>(environment);
                valuedRows_[valued] = observations[environment];
                ++valued;
            }
        }
        algorithm_.ValueAll(valued_.data(), valuedRows_.data(), nextValues_.data(), valued);
        std::size_t next = 0;
        for (std::size_t environment = 0; environment < Environments(); ++environment)
        {
            AlgorithmStep step;
            step.observation = observations_.data() + environment * observationSize_;
            step.action = actionRows_[environment];
            step.logProbability = logProbabilities_[environment];
            step.value = values_[environment];
            step.reward = rewards[environment][0];
            step.nextValue = ends[environment] != runtime::StepEnd::Terminated ? nextValues_[next++] : 0.0;
            step.end = ends[environment];
            algorithm_.Append(step, environment);
        }
        return algorithm_.Full();
    }

    void WriteSegment(std::string& out) override { algorithm_.Exchange()->WriteSegment(out); }

private:
    PpoAlgorithm algorithm_;
    /** @brief The decision whose step is awaited, per environment. */
    std::vector<float> observations_;
    std::vector<float> actions_;
    std::vector<float*> actionRows_;
    std::vector<double> logProbabilities_;
    std::vector<double> values_;
    /** @brief The environments whose next state is valued, their observations and their values. */
    std::vector<std::uint32_t> valued_;
    std::vector<float const*> valuedRows_;
    std::vector<double> nextValues_;
    std::size_t observationSize_;
    std::size_t actionSize_;
};

/** @brief Plays environments of a MAPPO rollout. */
class MappoCollector final : public collection::Collector
{
public:
    explicit MappoCollector(AlgorithmSetup const& setup) : algorithm_(setup) { algorithm_.HoldRollout(); }

    std::size_t Environments() const noexcept override { return algorithm_.Environments(); }

protected:
    void LoadSnapshot(std::string_view snapshot) override { algorithm_.Exchange()->Load(snapshot); }
    void StartEpisodes() override { algorithm_.RestartEpisode(); }

    void Decide(float const* const* observations, std::uint8_t const* const* available, float* const* actions) override
    {
        algorithm_.Exchange()->BeforeAct();
        algorithm_.Act(observations, available, actions, false);
    }

    bool Record(float const* const* observations, std::uint8_t const* const* available, double const* const* rewards,
        runtime::StepEnd const* ends) override
    {
        algorithm_.Observe(observations, available, rewards, ends);
        algorithm_.Exchange()->AfterObserve();
        return algorithm_.RolloutFull();
    }

    void WriteSegment(std::string& out) override { algorithm_.Exchange()->WriteSegment(out); }

private:
    MappoAlgorithm algorithm_;
};

/**
 * @brief The collector of the algorithm of a project.
 * @param setup The project; `collects` environments, 1 at least.
 * @throws std::invalid_argument for an algorithm whose rollouts cannot be shared, a project that does not ask
 *         for one generator per environment, and no environment, or more than the plan has.
 */
inline std::unique_ptr<collection::Collector> MakeCollector(AlgorithmSetup const& setup)
{
    struct Entry final
    {
        char const* name;
        std::unique_ptr<collection::Collector> (*make)(AlgorithmSetup const&);
    };
    constexpr Entry Collectors[] = {
        {"ppo", [](AlgorithmSetup const& of) -> std::unique_ptr<collection::Collector> { return std::make_unique<PpoCollector>(of); }},
        {"mappo", [](AlgorithmSetup const& of) -> std::unique_ptr<collection::Collector> { return std::make_unique<MappoCollector>(of); }},
    };
    if (setup.collects == 0 || setup.collects > setup.plan.Environments())
    {
        throw std::invalid_argument("training.json: a collector of " + std::to_string(setup.collects) + " environments for a training of "
            + std::to_string(setup.plan.Environments()));
    }
    std::string const name = setup.plan.AlgorithmFor(setup.task.maximumAgents > 1);
    for (Entry const& entry : Collectors)
    {
        if (name != entry.name) continue;
        if (!setup.plan.randomPerEnvironment)
        {
            throw std::invalid_argument("training.json: sharing the environments between collectors needs \"random\": \"per_environment\"");
        }
        return entry.make(setup);
    }
    throw std::invalid_argument("training.json: the steps of \"" + name + "\" cannot be collected apart: only those of \"ppo\" and \"mappo\"");
}

} // namespace ppokit::algorithms
