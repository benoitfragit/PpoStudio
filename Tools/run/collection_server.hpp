// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/collection_server.hpp
 * @brief `ppokit-run serve-collection`: plays some environments of a training that learns on another computer.
 */
#pragma once

#include "run_setup.hpp"
#include "ppokit/distributed/program_messages.hpp"
#include <cstddef>

namespace ppokit::tools {

/**
 * @brief Does what the training asks (collection_messages.hpp) until it is gone.
 * @details It also plays the evaluations of the training (campaign_messages.hpp): a computer runs one program at a time.
 * A new order, or the end of the training, interrupts the rollout in progress at its next step.
 * @param setup The project, copied on this computer.
 * @param threads Threads that play.
 * @return The exit code.
 */
int ServeCollection(RunSetup const& setup, std::size_t threads, distributed::ProgramMessages& messages);

} // namespace ppokit::tools
