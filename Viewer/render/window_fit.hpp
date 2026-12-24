// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file window_fit.hpp
 * @brief Where a new desktop window goes, so that no part of it is off the screen.
 * @details Used by ppokit-studio. Everything is in the pixels of the
 * desktop: the caller has already multiplied the size it wants by the scale of the monitor.
 */
#pragma once

#include <algorithm>

namespace ppokit::viewer {

/** @brief A rectangle of the desktop, in pixels. */
struct DesktopArea final
{
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
};

/** @brief What the title bar and the borders add around the client area of a window. */
struct WindowFrame final
{
    int left = 0;
    int top = 0;
    int right = 0;
    int bottom = 0;
};

/**
 * @brief The client area of a window of the size wanted, centred in the work area of the
 *        monitor (without its taskbar) and never larger than it, title bar included.
 * @return The size wanted at the origin of `work` when the work area is unknown (zero).
 */
constexpr DesktopArea FitWindow(int width, int height, DesktopArea const& work, WindowFrame const& frame) noexcept
{
    if (work.width <= 0 || work.height <= 0)
    {
        return {work.x, work.y, width, height};
    }
    int const sides = frame.left + frame.right;
    int const ends = frame.top + frame.bottom;
    int const fittedWidth = std::max(1, std::min(width, work.width - sides));
    int const fittedHeight = std::max(1, std::min(height, work.height - ends));
    return {work.x + (work.width - fittedWidth - sides) / 2 + frame.left,
        work.y + (work.height - fittedHeight - ends) / 2 + frame.top, fittedWidth, fittedHeight};
}

} // namespace ppokit::viewer
