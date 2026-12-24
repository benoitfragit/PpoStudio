// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/** @file viewer_metrics.hpp
 *  @brief Logical coordinates shared by the visualiser, overlay and camera input.
 */
#pragma once

#include <cmath>

namespace ppokit::viewer {

/** @brief A client area filling either monitor dimension leaves no room for decorations. */
constexpr bool NeedsMaximize(int width, int height, int monitorWidth, int monitorHeight) noexcept
{
    return monitorWidth > 0 && monitorHeight > 0 && (width >= monitorWidth || height >= monitorHeight);
}

struct ViewerMetrics
{
    float width = 1280.F;
    float height = 720.F;
    float scaleX = 1.F;
    float scaleY = 1.F;

    /** @brief Keep the last usable viewport while minimised or between monitor callbacks. */
    void Update(int pixelWidth, int pixelHeight, float dpiX, float dpiY) noexcept
    {
        scaleChanged = false;
        if (pixelWidth <= 0 || pixelHeight <= 0) return;
        if (std::isfinite(dpiX) && std::isfinite(dpiY) && dpiX > 0.F && dpiY > 0.F)
        {
            scaleChanged = dpiX != scaleX || dpiY != scaleY;
            scaleX = dpiX;
            scaleY = dpiY;
        }
        width = static_cast<float>(pixelWidth) / scaleX;
        height = static_cast<float>(pixelHeight) / scaleY;
    }

    // A delta across monitors spans two coordinate systems. Resume on the next frame.
    float DragX(float delta) const noexcept { return scaleChanged ? 0.F : delta / scaleX; }
    float DragY(float delta) const noexcept { return scaleChanged ? 0.F : delta / scaleY; }

private:
    bool scaleChanged = false;
};

} // namespace ppokit::viewer
