# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# The command line of ppokit-viewer and the change of replay.
add_library(ppokit_viewer_playback STATIC viewer_options.cpp replay_switch.cpp)
add_library(PPOStudio::ViewerPlayback ALIAS ppokit_viewer_playback)
target_include_directories(ppokit_viewer_playback PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(ppokit_viewer_playback PUBLIC PPOKit::View PPOKit::Engine)
