# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# The drawing of ppokit-viewer, with raylib.
add_library(ppokit_viewer_render STATIC raylib_draw.cpp xray_panel_draw.cpp)
add_library(PPOStudio::ViewerRender ALIAS ppokit_viewer_render)
target_include_directories(ppokit_viewer_render PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(ppokit_viewer_render PUBLIC PPOKit::View PPOStudio::ViewerXray raylib)
