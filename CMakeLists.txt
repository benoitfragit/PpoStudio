# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
cmake_minimum_required(VERSION 3.21)
project(PPOStudio VERSION 2.12.0 LANGUAGES C CXX)

# A build without a type is not optimised, and trains several times slower. Visual Studio chooses when it builds.
get_property(_several_configurations GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if (PROJECT_IS_TOP_LEVEL AND NOT _several_configurations AND NOT CMAKE_BUILD_TYPE)
    message(STATUS "No CMAKE_BUILD_TYPE: Release")
    set(CMAKE_BUILD_TYPE Release)
endif()

option(PPOSTUDIO_BUILD_DESKTOP "Build the desktop programs (ppokit-studio, ppokit-viewer: ImGui, raylib)" ON)
option(PPOSTUDIO_BUILD_TESTS "Build the unit and integration tests (CTest)" OFF)
option(PPOSTUDIO_BUILD_FUZZERS "Build ppokit-fuzz, with the tests: libFuzzer, so Clang (docs/reference/fuzzing.md)" OFF)
option(PPOSTUDIO_BUILD_GAMES "Build the mini-games (examples/): environment DLLs trained by ppokit-run" ON)
option(PPOSTUDIO_BUILD_DISTRIBUTED "Build ppokit-worker and the work on several computers (Distributed/, libsodium)" ON)
option(PPOSTUDIO_BUILD_DOCS "Build the HTML documentation (Doxygen), installed in share/doc/PPOStudio/html" OFF)
set(PPOSTUDIO_PPOTRIAL_DIR "" CACHE PATH
    "Optional PPOTrial checkout: the studio tests then also open its shipped projects")

if (PPOSTUDIO_BUILD_TESTS)
    enable_testing()
endif()

include(GNUInstallDirs)
include(cmake/CompilerOptions.cmake)
include(cmake/Package.cmake)
include(cmake/Dependencies.cmake)
include(cmake/Warnings.cmake)
include(cmake/Coverage.cmake)
include(cmake/Targets.cmake)
include(PPOKit/cmake/PPOKitTask.cmake)
find_package(Threads REQUIRED)
if (PPOSTUDIO_BUILD_TESTS)
    include(tests/cmake/TestSupport.cmake)
endif()

# Each product builds itself, one CMakeLists.txt per folder of sources, and its own tests (AGENTS.md, CMake).
add_subdirectory(PPOKit)
# Without the desktop, its editor alone: ppokit-run uses it.
add_subdirectory(Studio studio)
if (PPOSTUDIO_BUILD_DISTRIBUTED)
    add_subdirectory(Distributed)
endif()
add_subdirectory(Tools)
if (PPOSTUDIO_BUILD_DESKTOP OR PPOSTUDIO_BUILD_TESTS)
    add_subdirectory(Viewer viewer)
endif()
if (PPOSTUDIO_BUILD_GAMES OR PPOSTUDIO_BUILD_TESTS)
    add_subdirectory(examples)
endif()
if (PPOSTUDIO_BUILD_TESTS)
    add_subdirectory(tests)
endif()
if (PPOSTUDIO_BUILD_DOCS)
    set(PPOSTUDIO_DOCS_OUTPUT "${CMAKE_BINARY_DIR}/docs")
    add_subdirectory(docs docs-build)
endif()

include(cmake/Install.cmake)

# Where ppokit-studio and ppokit-run find the programs of this build.
ppokit_write_program_registry()
