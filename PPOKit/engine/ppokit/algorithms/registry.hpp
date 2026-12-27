// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/algorithms/registry.hpp
 * @brief The algorithms training.json can name. Adding one: a class, and a line in a table below.
 * @details Its name and its parameters are declared with the schema of training.json
 * (schema::TrainingAlgorithms, ppokit/schema/train_schema.hpp).
 */
#pragma once

#include "ppokit/algorithms/algorithm.hpp"
#include "ppokit/algorithms/dqn_algorithm.hpp"
#include "ppokit/algorithms/imitation_algorithm.hpp"
#include "ppokit/algorithms/mappo_algorithm.hpp"
#include "ppokit/algorithms/ppo_algorithm.hpp"
#include "ppokit/algorithms/sac_algorithm.hpp"

#include <memory>
#include <stdexcept>
#include <string>

namespace ppokit::algorithms {

namespace detail {

template<typename Interface>
struct Entry final
{
    char const* name;
    std::unique_ptr<Interface> (*make)(AlgorithmSetup const&);
};

template<typename Interface, typename Algorithm>
std::unique_ptr<Interface> Make(AlgorithmSetup const& setup)
{
    return std::make_unique<Algorithm>(setup);
}

inline constexpr Entry<SingleAgentAlgorithm> SingleAgent[] = {
    {"ppo", &Make<SingleAgentAlgorithm, PpoAlgorithm>},
    {"dqn", &Make<SingleAgentAlgorithm, DqnAlgorithm>},
    {"sac", &Make<SingleAgentAlgorithm, SacAlgorithm>},
    {"imitation", &Make<SingleAgentAlgorithm, ImitationAlgorithm>},
};

inline constexpr Entry<TeamAlgorithm> Team[] = {
    {"mappo", &Make<TeamAlgorithm, MappoAlgorithm>},
};

template<typename Interface, std::size_t Count>
std::unique_ptr<Interface> Find(Entry<Interface> const (&entries)[Count], AlgorithmSetup const& setup, bool team)
{
    std::string const name = setup.plan.AlgorithmFor(team);
    std::string known;
    for (Entry<Interface> const& entry : entries)
    {
        if (name == entry.name) return entry.make(setup);
        known += std::string(known.empty() ? "" : ", ") + "\"" + entry.name + "\"";
    }
    throw std::invalid_argument("training.json: algorithm \"" + name + "\" does not learn "
        + (team ? "a team" : "one agent") + ": use " + known);
}

} // namespace detail

/** @throws std::invalid_argument when the plan names an algorithm that does not learn one agent, or cannot learn this task. */
inline std::unique_ptr<SingleAgentAlgorithm> MakeSingleAgent(AlgorithmSetup const& setup)
{
    return detail::Find(detail::SingleAgent, setup, false);
}

/** @throws std::invalid_argument when the plan names an algorithm that does not learn a team, or cannot learn this task. */
inline std::unique_ptr<TeamAlgorithm> MakeTeam(AlgorithmSetup const& setup)
{
    // Without "algorithm" the file does not say that the project is a team: ParseTrainingPlan could not refuse it.
    if (setup.plan.improvement.Asked()) throw std::invalid_argument("training.json: improve: a team does not go on from a copy: remove this section");
    return detail::Find(detail::Team, setup, true);
}

} // namespace ppokit::algorithms
