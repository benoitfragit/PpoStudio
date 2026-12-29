// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file reward_probe.hpp
 * @brief `ppokit-run rewards --probe`: what the game gives for each reward, seen by playing it at random.
 */
#pragma once

#include "ppokit/editor/environment_check.hpp"
#include "ppokit/editor/reward_estimate.hpp"
#include "ppokit/schema/project.hpp"

#include <filesystem>

namespace ppokit::tools {

/**
 * @brief Plays the environment of `project` at random, for about two seconds, and counts the
 *        points of each reward without its weight. No network is needed; the project is not written.
 * @details The episodes are those of the first stage of the curriculum the project runs, if any.
 * An action is held for a while, a time drawn for each episode: play that changes its mind at
 * every step goes nowhere and sees few rewards.
 * @throws std::runtime_error when the project is not built, or its library and task.json differ.
 */
editor::RewardProbe ProbeRewards(schema::Project const& project);

/** @brief Random play with a second instance for same-seed and changed-action checks. */
editor::EnvironmentReport CheckEnvironment(schema::Project const& project, std::filesystem::path const& playingMarker);

} // namespace ppokit::tools
