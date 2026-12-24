# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# The lander, built against an installed PPOStudio:
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=<where PPOStudio is installed>
#   cmake --build build --config Release
cmake_minimum_required(VERSION 3.21)
project(Lander LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(PPOStudio CONFIG REQUIRED)

# The game: a library that ppokit-run loads. It knows nothing about PPO.
add_library(lander_environment SHARED environment.cpp)
target_link_libraries(lander_environment PRIVATE PPOKit::Core)
set_target_properties(lander_environment PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
# Writes lander_layout.hpp from task.json, again whenever task.json changes.
ppokit_bind_task_contract(TARGET lander_environment TASK task.json HEADER lander_layout.hpp)

# The picture: optional, only to watch the agent play.
add_library(lander_visualiser MODULE visualiser.cpp)
target_link_libraries(lander_visualiser PRIVATE PPOKit::ComponentSdk PPOKit::Live)
set_target_properties(lander_visualiser PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON PREFIX "")

# ppokit-run and Studio look for the libraries beside project.json.
add_custom_target(lander_libraries ALL
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "$<TARGET_FILE:lander_environment>"
        "$<TARGET_FILE:lander_visualiser>" "$<TARGET_FILE:ppokit_graph_network>" "${CMAKE_CURRENT_SOURCE_DIR}"
    DEPENDS lander_environment lander_visualiser
    COMMENT "Copying the libraries beside project.json"
    VERBATIM)
