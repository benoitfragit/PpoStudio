// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief `ppokit-run demonstrate`.
 */
#pragma once

#include "run_options.hpp"
#include "run_setup.hpp"
#include "ppokit/ipc/control.hpp"

namespace ppokit::tools {

/**
 * @brief demonstrate: plays episodes with the teacher, or with a trained policy, and records every decision.
 * @details The episodes are those a training meets (Reset), from a seed that no suite uses: a copy is never scored on
 * what it learned from.
 */
int Demonstrate(RunSetup const& setup, Options const& options, ipc::Worker* control);

} // namespace ppokit::tools
