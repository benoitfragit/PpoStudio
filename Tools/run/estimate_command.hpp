// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief `ppokit-run computers estimate`.
 */
#pragma once

#include "run_options.hpp"

namespace ppokit::tools {

/** @brief computers estimate: what the other computers would bring to a training of this project, measured on a copy. */
int Estimate(Options options);

} // namespace ppokit::tools
