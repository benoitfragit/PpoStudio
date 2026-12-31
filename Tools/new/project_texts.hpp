// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The files that a project has whatever its game is: written the same way by the default template
 *        (scaffold.cpp) and around a task of one's own (task_project.cpp).
 */
#pragma once

namespace ppokit::tools::detail {

// The profile recommended for a new project (guides/training-stability.md on the website).
inline constexpr char TrainingJson[] = R"({
  "schema": "ppokit.train/1",
  "ppo": {
    "rollout_steps": 512,
    "minibatch": 64,
    "epochs": 4,
    "clip": 0.2,
    "lambda": 0.95,
    "actor_learning_rate": 0.0003,
    "critic_learning_rate": 0.0003,
    "target_kl": 0.01,
    "max_gradient_norm": 0.5,
    "entropy_coefficient": 0.01,
    "seed": 1
  }
}
)";

/** @brief \@SOURCES\@: the C++ files of the game. */
inline constexpr char CMakeListsTxt[] = R"(# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# The @NAME@ project, built from this folder against an installed PPOStudio:
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="@PREFIX@"
#   cmake --build build --config Release
cmake_minimum_required(VERSION 3.21)
project(@TYPE@ LANGUAGES CXX)
# Built alone, the project finds PPOStudio itself. A CMakeLists.txt of the folder above that
# has add_subdirectory(@NAME@) provides PPOStudio and chooses the C++ standard instead.
if (PROJECT_IS_TOP_LEVEL)
    set(CMAKE_CXX_STANDARD 17)
    find_package(PPOStudio CONFIG REQUIRED)
endif()

# The game: a library that ppokit-run loads. It contains the simulation only; ppokit-run owns PPO.
add_library(@NAME@_environment SHARED @SOURCES@)
target_link_libraries(@NAME@_environment PRIVATE PPOKit::Core nlohmann_json::nlohmann_json)
set_target_properties(@NAME@_environment PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
# Sizes, channel and scenario names of task.json, regenerated whenever task.json changes.
ppokit_bind_task_contract(TARGET @NAME@_environment TASK task.json HEADER @NAME@_layout.hpp)
ppokit_register_program(@NAME@_environment)

# The installed ppokit-run and ppokit-studio look for the two libraries of the project beside
# project.json. Built against an installed PPOStudio (find_package(PPOStudio)), every build
# copies them there: also one that has nothing to compile, when a copy is missing.
get_target_property(_@NAME@_installed_sdk PPOKit::Core IMPORTED)
if (_@NAME@_installed_sdk)
    add_custom_target(@NAME@_libraries ALL
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "$<TARGET_FILE:@NAME@_environment>" "$<TARGET_FILE:ppokit_graph_network>" "${CMAKE_CURRENT_SOURCE_DIR}"
        DEPENDS @NAME@_environment
        COMMENT "Copying the libraries of @NAME@ beside project.json"
        VERBATIM)
endif()
)";

/** @brief \@CURRICULUM\@: the keys of a curriculum, or nothing. */
inline constexpr char ProjectJson[] = R"({
  "schema": "ppokit.project/1",
  "name": "@NAME@",
  "controlProtocol": "udp/1",
  "program": {
    "executable": "ppokit-run",
    "train": ["train", "--project", "{project}", "--probe-every", "10"],
    "evaluate": ["eval", "--project", "{project}"],
    "inference": ["play", "--project", "{project}"]
  },
  "libraries": {
    "environment": "@NAME@_environment",
    "network": "ppokit_graph_network"
  }@CURRICULUM@
}
)";

inline constexpr char ComponentsReadme[] = R"(# Components

Put here the component DLLs the network uses (`.dll`, `.so`, `.dylib`): the studio lists
their blocks in the palette, ready to wire. See include/ppokit/component/sdk.hpp to
write one.
)";

inline constexpr char GitIgnore[] = R"(# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Training output of this project.
checkpoints/
# Build folder of "cmake -S . -B build".
build/
# Libraries copied beside project.json by a build against an installed PPOStudio.
*.so
*.dll
*.dylib
)";

} // namespace ppokit::tools::detail
