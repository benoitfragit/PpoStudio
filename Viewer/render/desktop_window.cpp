// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file desktop_window.cpp
 * @brief The work area and the frame of a window, asked to the GLFW inside raylib.
 */
#include "desktop_window.hpp"

#include <raylib.h>

// raylib links its own GLFW 3.4 and installs no header for it: the four functions used here.
extern "C" {
struct GLFWmonitor;
struct GLFWwindow;
GLFWmonitor* glfwGetPrimaryMonitor(void);
void glfwGetMonitorWorkarea(GLFWmonitor* monitor, int* x, int* y, int* width, int* height);
GLFWwindow* glfwGetCurrentContext(void);
void glfwGetWindowFrameSize(GLFWwindow* window, int* left, int* top, int* right, int* bottom);
}

namespace ppokit::viewer {

DesktopArea PrimaryWorkArea() noexcept
{
    DesktopArea area;
    if (GLFWmonitor* const monitor = glfwGetPrimaryMonitor())
    {
        glfwGetMonitorWorkarea(monitor, &area.x, &area.y, &area.width, &area.height);
    }
    return area;
}

WindowFrame CurrentWindowFrame() noexcept
{
    WindowFrame frame;
    if (GLFWwindow* const window = glfwGetCurrentContext())
    {
        glfwGetWindowFrameSize(window, &frame.left, &frame.top, &frame.right, &frame.bottom);
    }
    return frame;
}

void PlaceWindow(DesktopArea const& client) noexcept
{
    // On its monitor first: Windows resizes a window that arrives on a monitor of another scale.
    SetWindowPosition(client.x, client.y);
    SetWindowSize(client.width, client.height);
    SetWindowPosition(client.x, client.y);
}

} // namespace ppokit::viewer
