// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/worker/terminal.hpp
 * @brief ppokit-worker in a terminal, or with no screen at all.
 */
#pragma once

#include "worker/service.hpp"

namespace ppokit::distributed::worker {

/** @brief Whether a person can type here. */
bool TerminalIsInteractive() noexcept;

/** @brief Prints the code and each change, asks the questions, until Ctrl+C or SIGTERM. */
void RunTerminal(Service& service, Desk& desk);

} // namespace ppokit::distributed::worker
