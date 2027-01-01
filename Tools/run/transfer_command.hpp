// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief `ppokit-run transfer`.
 */
#pragma once

#include "run_options.hpp"
#include "run_setup.hpp"

namespace ppokit::tools {

/**
 * @brief Makes a checkpoint of another environment this project's starting point, on
 *        purpose: copied under this project's contract, then loaded to check it fits.
 */
int Transfer(RunSetup const& setup, Options const& options);

} // namespace ppokit::tools
