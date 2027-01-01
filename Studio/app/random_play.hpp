// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The random play that measures the points of each reward (`ppokit-run rewards --probe`), for the Rewards page.
 */
#pragma once

#include "ppokit/editor/process.hpp"
#include "ppokit/editor/reward_estimate.hpp"
#include "ppokit/schema/project.hpp"

#include <chrono>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::studio {

/** @brief A short game played in the background, again when what it depends on changed. */
class RandomPlay final
{
public:
    /** @brief What it measured; empty before, or when the game could not be played. */
    std::optional<editor::RewardProbe> const& Result() const noexcept { return result_; }
    /** @brief Whether the game was played and measured nothing. */
    bool Refused() const noexcept { return !result_ && !runs_ && !game_.empty(); }

    /** @brief Whether it is time to look at the game again: it does not play, and was not looked at a moment ago. */
    bool Due();
    /** @brief Starts playing the game at random, when it changed since the last time. */
    void Measure(schema::Project const& project, std::vector<std::filesystem::path> const& programs);
    /** @brief Takes what that measured once it is over, true then; ends a game that does not answer. */
    bool Poll();
    /** @brief Forgets the game and what it measured: it is played again once it is asked. */
    void ForgetResult();
    /** @brief The same, and ends the game that plays. */
    void Forget();

private:
    editor::Process process_;
    std::chrono::steady_clock::time_point started_{};
    std::vector<std::string> lines_;
    bool runs_ = false;
    std::optional<editor::RewardProbe> result_;
    /** @brief The game it measured: its task without the weights, its files and when each was written. */
    std::string game_;
    std::optional<std::chrono::steady_clock::time_point> checkedAt_;
};

} // namespace ppokit::studio
