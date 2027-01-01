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
    COMMENT "Preparing Plates for Studio. Train defaults to PPO alone. For imitation then PPO on generated plates, see plates_train in README.md."
    VERBATIM)

# Explicit only. A regular build and the project's Train command keep their existing behaviour.
set(PLATES_DEMOS 8192 CACHE STRING "Generated plates to record for imitation")
set(PLATES_IMITATION_UPDATES 44 CACHE STRING "Imitation updates before switching to PPO")
set(PLATES_PPO_UPDATES 20 CACHE STRING "PPO updates starting from the imitation policy")
add_custom_target(plates_train
    COMMAND "${CMAKE_COMMAND}"
        "-DRUNNER=$<TARGET_FILE:ppokit-run>" "-DNETWORK=$<TARGET_FILE:ppokit_graph_network>"
        "-DENVIRONMENT=$<TARGET_FILE:plates_environment>" "-DVIEW=$<TARGET_FILE:plates_visualiser>"
        "-DDEMOS=${PLATES_DEMOS}" "-DIMITATION_UPDATES=${PLATES_IMITATION_UPDATES}"
        "-DPPO_UPDATES=${PLATES_PPO_UPDATES}" -P "${CMAKE_CURRENT_SOURCE_DIR}/train.cmake"
    DEPENDS ppokit-run ppokit_graph_network plates_environment plates_visualiser
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
    USES_TERMINAL VERBATIM)

# Only this target looks for Python and the locally imported training images.
set(PLATES_PHOTO_SEED 7 CACHE STRING "Seed for the photo learner and its three augmentation passes")
set(PLATES_PHOTO_ROWS 20000 CACHE STRING "Augmented training examples per pass (up to 20000)")
set(PLATES_PHOTO_UPDATES 110 CACHE STRING "Imitation updates per photo pass")
option(PLATES_PHOTO_MIX "Replace one in four font drawings with a generated plate" OFF)
add_custom_target(plates_train_photos
    COMMAND "${CMAKE_COMMAND}"
        "-DRUNNER=$<TARGET_FILE:ppokit-run>" "-DNETWORK=$<TARGET_FILE:ppokit_graph_network>"
        "-DENVIRONMENT=$<TARGET_FILE:plates_environment>" "-DVIEW=$<TARGET_FILE:plates_visualiser>"
        "-DPython3_EXECUTABLE=${Python3_EXECUTABLE}" "-DSEED=${PLATES_PHOTO_SEED}"
        "-DMIX=${PLATES_PHOTO_MIX}" "-DROWS=${PLATES_PHOTO_ROWS}" "-DUPDATES=${PLATES_PHOTO_UPDATES}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/train_photos.cmake"
    DEPENDS ppokit-run ppokit_graph_network plates_environment plates_visualiser
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
    USES_TERMINAL VERBATIM)
