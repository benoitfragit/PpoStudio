// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief `ppokit-run train`.
 */
#pragma once

#include "run_options.hpp"
#include "run_setup.hpp"
#include "ppokit/ipc/control.hpp"

namespace ppokit::tools {

/**
 * @brief Trains the project from its checkpoint, or from nothing, until its budget ends.
 * @param control Null without the Studio.
 * @return The exit code.
 */
int Train(RunSetup const& setup, Options const& options, ipc::Worker* control);

} // namespace ppokit::tools
