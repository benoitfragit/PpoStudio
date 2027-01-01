// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief `ppokit-run play`.
 */
#pragma once

#include "run_options.hpp"
#include "run_setup.hpp"
#include "ppokit/ipc/control.hpp"

namespace ppokit::tools {

/** @brief Plays the policy: deterministic actions, observers called each step. */
int Play(RunSetup const& setup, Options const& options, ipc::Worker* control);

} // namespace ppokit::tools
