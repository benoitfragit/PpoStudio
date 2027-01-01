// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief `ppokit-run timeline`.
 */
#pragma once

#include "run_options.hpp"
#include "run_setup.hpp"
#include "ppokit/ipc/control.hpp"

namespace ppokit::tools {

/**
 * @brief Plays the suites (or the one of --suite) with every snapshot of the learning history
 *        and writes checkpoints/timeline/<suite>/: one replay per snapshot and timeline.json.
 * @details The same seeded episodes for every snapshot, each in the context it was saved
 * with. Writes no evaluation report and promotes no BEST.
 * A training run thins its history while it trains: timeline holds the project as a
 * training does (the same writer lock) for the time it reads the snapshots, so the two never
 * run together; the one that comes second is refused.
 * @return 0.
 * @throws std::runtime_error without a suite or without a history, or while a training run
 *         holds the project.
 */
int Timeline(RunSetup const& setup, Options const& options, ipc::Worker* control);

} // namespace ppokit::tools
