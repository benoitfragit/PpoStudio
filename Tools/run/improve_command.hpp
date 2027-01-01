// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief `ppokit-run improve`.
 */
#pragma once

#include "run_options.hpp"
#include "run_setup.hpp"
#include "ppokit/ipc/control.hpp"

namespace ppokit::tools {

/** @brief improve: makes the copy of a teacher the start of a training that goes further. */
int Improve(RunSetup const& setup, Options const& options, ipc::Worker* control);

} // namespace ppokit::tools
