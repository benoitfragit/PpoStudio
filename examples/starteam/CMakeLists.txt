# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
cmake_minimum_required(VERSION 3.21)
project(Starteam LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(PPOStudio CONFIG REQUIRED)

# The game.
add_library(starteam_environment SHARED environment.cpp)
target_link_libraries(starteam_environment PRIVATE PPOKit::Core nlohmann_json::nlohmann_json)
set_target_properties(starteam_environment PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
ppokit_bind_task_contract(TARGET starteam_environment TASK task.json HEADER starteam_layout.hpp)

# The picture.
add_library(starteam_visualiser MODULE visualiser.cpp)
target_link_libraries(starteam_visualiser PRIVATE PPOKit::ComponentSdk PPOKit::Live)
set_target_properties(starteam_visualiser PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON PREFIX "")

# Copy the libraries beside project.json, where PPOStudio looks for them.
add_custom_target(starteam_libraries ALL
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "$<TARGET_FILE:starteam_environment>" "$<TARGET_FILE:starteam_visualiser>"
        "$<TARGET_FILE:ppokit_graph_network>" "${CMAKE_CURRENT_SOURCE_DIR}"
    DEPENDS starteam_environment starteam_visualiser
    VERBATIM)
