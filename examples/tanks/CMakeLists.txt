# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
cmake_minimum_required(VERSION 3.21)
project(Tanks LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(PPOStudio CONFIG REQUIRED)

# The plant: the four tanks, the two pumps, the level transmitters.
add_library(tanks_environment SHARED environment.cpp)
target_link_libraries(tanks_environment PRIVATE PPOKit::Core)
set_target_properties(tanks_environment PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
ppokit_bind_task_contract(TARGET tanks_environment TASK task.json HEADER tanks_layout.hpp)

# The picture.
add_library(tanks_visualiser MODULE visualiser.cpp)
target_link_libraries(tanks_visualiser PRIVATE PPOKit::ComponentSdk PPOKit::Live)
set_target_properties(tanks_visualiser PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON PREFIX "")

# The opponent of the AI: a tuned PI controller that plays the same plant library.
add_executable(pi_controller pi_controller.cpp)
target_link_libraries(pi_controller PRIVATE PPOKit::Network)

# Copy the libraries beside project.json, where PPOStudio looks for them.
add_custom_target(tanks_libraries ALL
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "$<TARGET_FILE:tanks_environment>" "$<TARGET_FILE:tanks_visualiser>"
        "$<TARGET_FILE:ppokit_graph_network>" "${CMAKE_CURRENT_SOURCE_DIR}"
    DEPENDS tanks_environment tanks_visualiser
    VERBATIM)
