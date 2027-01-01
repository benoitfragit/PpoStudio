// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief What a training and its measures (`train`, `bench`, `computers estimate`) ask of a project before they start: its
 *        environments and their threads.
 */
#pragma once

#include "run_options.hpp"
#include "run_setup.hpp"
#include "trainee.hpp"

#include <cstddef>
#include <string>

namespace ppokit::tools {

/**
 * @brief Refuses a run whose learner does not collect from the environments training.json asks for.
 * @details The PPOKit graph networks read "environments" themselves; a native network library
 * follows a single environment.
 */
void RequireEnvironments(RunSetup const& setup, Trainee const& trainee);

/**
 * @brief Threads that step the environments of a training run.
 * @details Environments that may share state (a library that does not declare parallel
 * instances) take turns on the main thread, whatever --threads says.
 */
std::size_t CollectionThreads(RunSetup const& setup, Options const& options);

/**
 * @brief Gives the learner the threads of --threads for its updates (auto: one per processor).
 * @details The threads change the time of an update and nothing it computes; a learner takes
 * them only for the passes large enough to pay, and creates none before. A network library
 * without the option keeps its updates as they are.
 * @return The threads the updates may use.
 */
std::size_t GiveUpdateThreads(Trainee& trainee, Options const& options);

/**
 * @brief Why the environments of this project cannot be shared between computers; empty when they can.
 * @param keyToCome The key they need is not asked for: it is about to be added.
 */
std::string WhyNotShared(RunSetup const& setup, bool keyToCome = false);

/** @brief Refuses a training with a generator per environment that its network library cannot play apart. */
void RequireCollectionApart(RunSetup const& setup);

/** @brief Updates of this session that only fill the replay memory. */
std::size_t FillingUpdates(RunSetup const& setup, bool resumed);

} // namespace ppokit::tools
