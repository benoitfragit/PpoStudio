# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# include/ holds the public headers (cmake/PublicHeaders.cmake), the only ones PPOKit:: targets show and
# the only ones installed. engine/ holds the others: networks, PPO, learners, run files. No library that is
# installed holds code of the engine, except ppokit_graph_network, which shows C functions only.
set(PPOKIT_INCLUDE_DIRS "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
set(PPOKIT_ENGINE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/engine")

# --- ppokit::core : the public headers alone, for a game (header-only) ------
add_library(ppokit_core INTERFACE)
add_library(PPOKit::Core ALIAS ppokit_core)
target_include_directories(ppokit_core INTERFACE ${PPOKIT_INCLUDE_DIRS})
target_compile_features(ppokit_core INTERFACE cxx_std_17)

add_subdirectory(src)
if (PPOSTUDIO_BUILD_TESTS)
    add_subdirectory(tests)
endif()
