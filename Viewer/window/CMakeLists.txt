# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# window_fit.hpp and viewer_metrics.hpp: the place and the coordinates of a window, computed without one.
add_library(ppokit_window_fit INTERFACE)
add_library(PPOStudio::WindowFit ALIAS ppokit_window_fit)
target_include_directories(ppokit_window_fit INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}")

if (PPOSTUDIO_BUILD_DESKTOP)
    # The window of ppokit-studio and of ppokit-viewer.
    add_library(ppokit_desktop_window STATIC desktop_window.cpp)
    add_library(PPOStudio::DesktopWindow ALIAS ppokit_desktop_window)
    target_link_libraries(ppokit_desktop_window PUBLIC PPOStudio::WindowFit PRIVATE raylib)
endif()
