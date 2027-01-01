# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
cmake_minimum_required(VERSION 3.21)
project(Plates LANGUAGES CXX)
find_package(PPOStudio CONFIG REQUIRED)

add_library(plates_environment SHARED environment.cpp)
target_link_libraries(plates_environment PRIVATE PPOKit::Core)
ppokit_bind_task_contract(TARGET plates_environment TASK task.json HEADER plates_layout.hpp)

add_library(plates_visualiser MODULE visualiser.cpp)
target_link_libraries(plates_visualiser PRIVATE PPOKit::ComponentSdk PPOKit::Live)
foreach(target plates_environment plates_visualiser)
    target_compile_features(${target} PRIVATE cxx_std_17)
    set_target_properties(${target} PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON PREFIX "")
endforeach()

add_custom_target(plates_libraries ALL
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "$<TARGET_FILE:plates_environment>" "$<TARGET_FILE:plates_visualiser>"
        "$<TARGET_FILE:ppokit_graph_network>" "${CMAKE_CURRENT_SOURCE_DIR}"
    DEPENDS plates_environment plates_visualiser
    VERBATIM)
