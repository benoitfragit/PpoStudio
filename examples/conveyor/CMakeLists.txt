# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
cmake_minimum_required(VERSION 3.21)
project(Conveyor LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(PPOStudio CONFIG REQUIRED)

# The line: the belt, the parts and the camera.
add_library(conveyor_environment SHARED environment.cpp)
target_link_libraries(conveyor_environment PRIVATE PPOKit::Core nlohmann_json::nlohmann_json)
set_target_properties(conveyor_environment PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
ppokit_bind_task_contract(TARGET conveyor_environment TASK task.json HEADER conveyor_layout.hpp)

# The picture.
add_library(conveyor_visualiser MODULE visualiser.cpp)
target_link_libraries(conveyor_visualiser PRIVATE PPOKit::ComponentSdk PPOKit::Live)
set_target_properties(conveyor_visualiser PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON PREFIX "")

# Copy the libraries beside project.json, where PPOStudio looks for them.
add_custom_target(conveyor_libraries ALL
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "$<TARGET_FILE:conveyor_environment>" "$<TARGET_FILE:conveyor_visualiser>"
        "$<TARGET_FILE:ppokit_graph_network>" "${CMAKE_CURRENT_SOURCE_DIR}"
    DEPENDS conveyor_environment conveyor_visualiser
    VERBATIM)
