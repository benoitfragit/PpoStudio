# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
cmake_minimum_required(VERSION 3.21)
project(Booster LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(PPOStudio CONFIG REQUIRED)

# The game.
add_library(booster_environment SHARED environment.cpp)
target_link_libraries(booster_environment PRIVATE PPOKit::Core nlohmann_json::nlohmann_json)
set_target_properties(booster_environment PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
ppokit_bind_task_contract(TARGET booster_environment TASK task.json HEADER booster_layout.hpp)

# The picture.
add_library(booster_visualiser MODULE visualiser.cpp)
target_link_libraries(booster_visualiser PRIVATE PPOKit::ComponentSdk PPOKit::Live)
set_target_properties(booster_visualiser PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON PREFIX "")

# Copy the libraries beside project.json, where PPOStudio looks for them.
add_custom_target(booster_libraries ALL
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "$<TARGET_FILE:booster_environment>" "$<TARGET_FILE:booster_visualiser>"
        "$<TARGET_FILE:ppokit_graph_network>" "${CMAKE_CURRENT_SOURCE_DIR}"
    DEPENDS booster_environment booster_visualiser
    VERBATIM)
