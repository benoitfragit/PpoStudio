# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# What the X-ray panel shows, without drawing it.
add_library(ppokit_viewer_xray STATIC xray_panel.cpp shift_controller.cpp)
add_library(PPOStudio::ViewerXray ALIAS ppokit_viewer_xray)
target_include_directories(ppokit_viewer_xray PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(ppokit_viewer_xray PUBLIC PPOStudio::ViewerPlayback PPOKit::XrayProbe nlohmann_json::nlohmann_json)
