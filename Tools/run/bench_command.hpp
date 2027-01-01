// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief `ppokit-run bench`.
 */
#pragma once

#include "run_options.hpp"
#include "run_setup.hpp"

#include <filesystem>

namespace ppokit::tools {

/** @brief What bench prints on standard error when the first stop signal arrives. */
inline constexpr char BenchStopNotice[] = "Stopping the bench after this update (Ctrl+C again to kill)...\n";

#if PPOSTUDIO_DISTRIBUTED
/** @brief bench --computers: the same training by one computer, then by one more each time. */
int BenchShared(RunSetup const& setup, Options const& options);
#endif

/**
 * @brief bench: a fixed measure of the project's speed (collection, update, inference).
 * @details A new learner with the seed of training.json collects and updates `--updates`
 * times as train does (with its learner or apart from it, on the same threads, the curriculum's first stage when the project
 * runs one; an algorithm that fills a replay memory first does so before, untimed), without observers, journal, evaluation nor save; then the policy it reached is
 * saved once and timed through the network library's policy, as play calls it. `setup` is a
 * copy of the project (ProjectCopy): nothing is written into the project itself. Every
 * figure is the median over the updates, so that one slow update (another program on the
 * machine) does not move it.
 */
int Bench(RunSetup const& setup, Options const& options, std::filesystem::path const& source);

} // namespace ppokit::tools
