# Use PPOStudio from your CMake project

[Documentation](../README.md) › Reference

Your game is a CMake project of its own. It finds PPOStudio with `find_package`, installed or built from source.
`ppokit-new <name>` writes all of this for you: read this page to do it by hand.

- [With an installed PPOStudio](#with-an-installed-ppostudio)
- [Built from source, at a fixed version](#built-from-source-at-a-fixed-version)
- [What the package provides](#what-the-package-provides)

## With an installed PPOStudio

```cmake
cmake_minimum_required(VERSION 3.21)
project(MyGame LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(PPOStudio CONFIG REQUIRED)

add_library(my_game_environment SHARED environment.cpp)
target_link_libraries(my_game_environment PRIVATE PPOKit::Core nlohmann_json::nlohmann_json)
set_target_properties(my_game_environment PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
ppokit_bind_task_contract(TARGET my_game_environment TASK task.json HEADER my_game_layout.hpp)

# ppokit-run and ppokit-studio look for the libraries beside project.json: every build copies them there.
add_custom_target(my_game_libraries ALL
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "$<TARGET_FILE:my_game_environment>" "$<TARGET_FILE:ppokit_graph_network>" "${CMAKE_CURRENT_SOURCE_DIR}"
    DEPENDS my_game_environment
    VERBATIM)
```

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="<where PPOStudio is installed>"
cmake --build build --config Release
```

`ppokit-new` writes this file, and prints the two commands with the path of your installation.

## Built from source, at a fixed version

With CMake 3.24 or newer, replace the `find_package` line above with the
following block to build PPOStudio from source.
`GIT_TAG` selects the version: name a tag, not `main`, so that the same sources build every time.

```cmake
include(FetchContent)
set(PPOSTUDIO_BUILD_DESKTOP OFF CACHE BOOL "")
set(PPOSTUDIO_BUILD_GAMES OFF CACHE BOOL "")
FetchContent_Declare(PPOStudio
    GIT_REPOSITORY https://github.com/benoitfragit/PpoStudio.git
    GIT_TAG v2.0.1 # the version you validated, from the Releases page of GitHub
    GIT_SHALLOW TRUE
    OVERRIDE_FIND_PACKAGE)
find_package(PPOStudio CONFIG REQUIRED)
```

Both modes use the same targets and functions. Your project supplies its own
environment and `task.json`. The SDK generates the layout and the implementation
of `ppokit_task_semantic_hash()` in your build directory through
`ppokit_bind_task_contract`. All paths to SDK internals stay inside PPOStudio.

## What the package provides

- libraries: `PPOKit::Core`, `PPOKit::ComponentSdk`, `PPOKit::Component`,
  `PPOKit::Artifacts`, `PPOKit::Schema` (alias `PPOKit::Evaluation`), `PPOKit::Training`,
  `PPOKit::Network`, `PPOKit::Live`, `PPOKit::Host`, `PPOKit::View`. `PPOKit::Host` needs the library
  `ppokit_graph_network` when the program runs ([Your own loop](../tutorials/your-own-loop.md) says where to put it);
- imported programs: `ppokit-run`, `ppokit-new`, `ppokit-codegen`, `ppokit-artifact`,
  `ppokit_graph_network`, `ppokit-studio`, `ppokit-viewer`;
- functions of `PPOKitTask.cmake`: `ppokit_bind_task_contract`,
  `ppokit_generate_task_layout`, `ppokit_generate_networks`, `ppokit_embed_files`,
  `ppokit_register_program`, `ppokit_write_program_registry`.

The package accepts a request for the same major version: `find_package(PPOStudio 2.0)`
finds every 2.x and refuses 1.x. Without a number, it accepts any version.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
