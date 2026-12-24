// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file desktop_window.hpp
 * @brief The monitor under a raylib window: its work area, which raylib does not give.
 */
#pragma once

#include "window_fit.hpp"

namespace ppokit::viewer {

/** @brief Work area of the primary monitor (without the taskbar); zero when it is unknown. */
DesktopArea PrimaryWorkArea() noexcept;

/** @brief Title bar and borders of the current raylib window; zero when they are unknown. */
WindowFrame CurrentWindowFrame() noexcept;

/** @brief Moves and resizes the client area of the current raylib window. */
void PlaceWindow(DesktopArea const& client) noexcept;

} // namespace ppokit::viewer
