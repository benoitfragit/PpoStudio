# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
cmake_minimum_required(VERSION 3.21)
project(PPOStudio VERSION 2.10.0 LANGUAGES C CXX)

option(PPOSTUDIO_BUILD_DESKTOP "Build the desktop programs (ppokit-studio, ppokit-viewer: ImGui, raylib)" ON)
option(PPOSTUDIO_BUILD_TESTS "Build the unit and integration tests (CTest)" OFF)
option(PPOSTUDIO_BUILD_FUZZERS "Build ppokit-fuzz, with the tests: libFuzzer, so Clang (docs/reference/fuzzing.md)" OFF)
option(PPOSTUDIO_BUILD_GAMES "Build the mini-games (examples/): environment DLLs trained by ppokit-run" ON)
option(PPOSTUDIO_BUILD_DISTRIBUTED "Build ppokit-worker and the work on several computers (Distributed/, libsodium)" ON)
option(PPOSTUDIO_BUILD_DOCS "Build the HTML documentation (Doxygen), installed in share/doc/PPOStudio/html" OFF)
set(PPOSTUDIO_PPOTRIAL_DIR "" CACHE PATH
    "Optional PPOTrial checkout: the studio tests then also open its shipped projects")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# The libraries also go into DLLs (network, environment and view libraries): position-independent code.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if (MSVC)
    add_compile_options(/Zc:__cplusplus)
endif()
# Floating point as written: GNU mode lets GCC and Clang fuse a multiply and an add into one
# FMA (-ffp-contract=fast) wherever the target has FMA, differently in each copy of a formula.
# Bit-for-bit checks (GAE, Adam, the team update on the graph backend) then fail on an FMA
# runner only. MSVC does not contract by default; GCC and Clang must not either.
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-ffp-contract=off)
endif()
if (PPOSTUDIO_BUILD_TESTS)
    enable_testing()
endif()

include(GNUInstallDirs)
include(cmake/Package.cmake)
include(cmake/Dependencies.cmake)
include(cmake/Utf8Paths.cmake)
find_package(Threads REQUIRED)

# Studio also builds the headless editor used by ppokit-run.
include(PPOKit/cmake/PPOKitTask.cmake)
add_subdirectory(PPOKit)
add_subdirectory(Studio studio)
# Before Tools: ppokit-run links it when it is there.
if (PPOSTUDIO_BUILD_DISTRIBUTED)
    add_subdirectory(Distributed)
endif()
add_subdirectory(Tools)
if (PPOSTUDIO_BUILD_DESKTOP)
    add_subdirectory(Viewer viewer)
endif()
if (PPOSTUDIO_BUILD_GAMES)
    add_subdirectory(examples/pong)
    add_subdirectory(examples/duel)
    # The reader builds these (tutorials/write-your-own-game.md, from-scratch.md, from-scratch-team.md,
    # storm-lstm.md, sort-parts.md, your-own-loop.md, walking-robot.md, catch-a-booster.md), or runs them as they are (python-games.md, car-racing.md): sources only, never built with PPOStudio.
    install(DIRECTORY examples/lander examples/cart examples/catch examples/walker examples/starbot examples/starteam examples/storm examples/conveyor examples/flappy examples/flappyteam examples/apex examples/tanks examples/booster
        DESTINATION "${CMAKE_INSTALL_DATAROOTDIR}/PPOStudio/examples" COMPONENT examples
        PATTERN "build" EXCLUDE PATTERN "checkpoints" EXCLUDE
        REGEX "/(catch/catch|walker/walker)(\\.exe)?$" EXCLUDE
        PATTERN ".venv" EXCLUDE PATTERN "__pycache__" EXCLUDE PATTERN "agent*" EXCLUDE
        PATTERN "*.so" EXCLUDE PATTERN "*.dll" EXCLUDE)
endif()
if (PPOSTUDIO_BUILD_TESTS)
    add_subdirectory(tests)
endif()

# --- Documentation (Doxygen): technical pages and the reference of the installed headers ---
if (PPOSTUDIO_BUILD_DOCS)
    find_package(Doxygen REQUIRED)
    set(PPOSTUDIO_DOCS_OUTPUT "${CMAKE_BINARY_DIR}/docs")
    configure_file(docs/Doxyfile.in "${CMAKE_BINARY_DIR}/Doxyfile" @ONLY)
    add_custom_target(docs ALL
        COMMAND Doxygen::doxygen "${CMAKE_BINARY_DIR}/Doxyfile"
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
        COMMENT "Generating the HTML documentation"
        VERBATIM)
endif()

include(cmake/Install.cmake)

# Where ppokit-studio and ppokit-run find the programs of this build.
ppokit_write_program_registry()
