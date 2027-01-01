# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Ctrl+C and its equals, for the programs that end cleanly: ppokit-run and ppokit-worker.
add_library(ppokit_stop_request STATIC stop_request.cpp)
add_library(PPOKit::StopRequest ALIAS ppokit_stop_request)
target_include_directories(ppokit_stop_request PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_features(ppokit_stop_request PUBLIC cxx_std_17)
