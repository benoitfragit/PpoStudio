// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/worker/window.hpp
 * @brief The window of ppokit-worker on Windows. What it says is in view.hpp.
 */
#pragma once

#include "worker/service.hpp"

namespace ppokit::distributed::worker {

/** @brief Shows the window until its user closes it. @throws std::runtime_error when it cannot be made. */
void RunWindow(Service& service, Desk& desk);

/** @brief Tells a problem before there is a window. */
void ShowProblem(std::string const& text) noexcept;

/** @brief Whether this program was started by itself, with a console of its own that nobody asked for: it is then closed. */
bool LeaveOwnConsole() noexcept;

} // namespace ppokit::distributed::worker
