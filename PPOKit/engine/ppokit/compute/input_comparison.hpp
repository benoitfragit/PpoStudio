// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/compute/input_comparison.hpp
 * @brief Whether a computation gives the values the game writes, on the states met, and what those states leave out.
 * @details It proves nothing about a state that was not met. Unseen says which sides of the choices and of the bounds of
 *          the computation were never played; a case the game's own code has and the computation forgot stays invisible.
 */
#pragma once

#include "ppokit/compute/project_task.hpp"
#include "ppokit/compute/recipe.hpp"

#include <cstddef>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

namespace ppokit::compute {

class Runner;

/** @brief Given to OpenEnvironment; one environment at a time. */
class InputComparison final
{
public:
    /** @throws std::runtime_error when a computed group does not replace one of the game: there is nothing to compare. */
    explicit InputComparison(ProjectTask const& task);

    /** @brief Another game writes the observation: Add only follows the sides, and never reads `written`. */
    static InputComparison SidesOnly(ProjectTask const& task);

    /**
     * @brief One state of one agent.
     * @param signals The row the computation read. @param written The row of the game. @param computed The computed values.
     * @throws std::runtime_error at the first value whose bits differ, naming it, with both values.
     */
    void Add(double const* signals, float const* written, std::vector<float> const& computed, Runner const& runner);

    std::uint64_t States() const noexcept { return states_; }
    /** @brief "goal.climb_error: 'climb' never took its \"else\"": empty when every side was played. */
    std::vector<std::string> Unseen() const;

private:
    InputComparison(ProjectTask const& task, bool compares);
    /** @brief One line for each of `missing`, unless it was said. */
    void Say(Output const& output, Term const& term, std::vector<char const*> const& missing, std::set<std::string>& said,
        std::vector<std::string>& unseen) const;

    Recipe recipe_;
    /** @brief For each output, its place in the row of the game. */
    std::vector<std::size_t> places_;
    std::vector<std::size_t> firstOfSignal_;
    std::uint64_t states_ = 0;
    std::vector<double> values_;
    std::vector<std::uint8_t> reached_;
    /** @brief Which sides of each term were played: a bit per side, those of every entity with those of the first. */
    std::vector<std::uint8_t> sides_;
};

} // namespace ppokit::compute
