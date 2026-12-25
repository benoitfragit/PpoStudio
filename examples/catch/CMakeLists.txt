# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# A game that keeps its own loop, built against an installed PPOStudio:
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=<where PPOStudio is installed>
#   cmake --build build --config Release
cmake_minimum_required(VERSION 3.21)
project(Catch LANGUAGES CXX)
find_package(PPOStudio CONFIG REQUIRED)

add_executable(catch main.cpp)
target_link_libraries(catch PRIVATE PPOKit::Host)
# Beside project.json, where the Studio looks for it.
set_target_properties(catch PROPERTIES RUNTIME_OUTPUT_DIRECTORY "$<1:${CMAKE_CURRENT_SOURCE_DIR}>")
if (WIN32)
    # The DLLs the program needs, beside it.
    add_custom_command(TARGET catch POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different $<TARGET_RUNTIME_DLLS:catch> $<TARGET_FILE_DIR:catch> COMMAND_EXPAND_LISTS)
endif()
