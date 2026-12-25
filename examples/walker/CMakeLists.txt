# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# The walking robot, built against an installed PPOStudio:
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=<where PPOStudio is installed>
#   cmake --build build --config Release
# MuJoCo (Apache 2.0, ready built) and GLFW (zlib) are downloaded here, for this example alone.
cmake_minimum_required(VERSION 3.21)
project(Walker LANGUAGES C CXX)
if (POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()
option(WALKER_WINDOW "Build the window of --watch (GLFW; on Linux it needs the X11 headers)" ON)
find_package(PPOStudio CONFIG REQUIRED)

include(FetchContent)
set(_mujoco https://github.com/google-deepmind/mujoco/releases/download/3.3.7/mujoco-3.3.7)
if (WIN32)
    FetchContent_Declare(mujoco URL ${_mujoco}-windows-x86_64.zip
        URL_HASH SHA256=1108ad01f6a1e63d42725188404c9af50b81902c368ef026d20d5148c115a08b)
elseif (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR STREQUAL "x86_64")
    FetchContent_Declare(mujoco URL ${_mujoco}-linux-x86_64.tar.gz
        URL_HASH SHA256=1895a2f71e86d9a6026703ebdc1fae32af07792805ac56f9a73abceca30dbe1c)
else()
    message(FATAL_ERROR "walker: MuJoCo is downloaded for Windows and Linux on x86-64 only")
endif()
FetchContent_MakeAvailable(mujoco)
add_library(mujoco SHARED IMPORTED)
target_include_directories(mujoco INTERFACE "${mujoco_SOURCE_DIR}/include")
if (WIN32)
    set_target_properties(mujoco PROPERTIES IMPORTED_LOCATION "${mujoco_SOURCE_DIR}/bin/mujoco.dll"
        IMPORTED_IMPLIB "${mujoco_SOURCE_DIR}/lib/mujoco.lib")
else()
    set_target_properties(mujoco PROPERTIES IMPORTED_LOCATION "${mujoco_SOURCE_DIR}/lib/libmujoco.so.3.3.7"
        IMPORTED_SONAME libmujoco.so.3.3.7)
endif()

add_executable(walker main.cpp)
target_link_libraries(walker PRIVATE PPOKit::Host mujoco)
if (WALKER_WINDOW)
    set(GLFW_BUILD_WAYLAND OFF CACHE BOOL "" FORCE)
    set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(glfw URL https://github.com/glfw/glfw/releases/download/3.4/glfw-3.4.zip
        URL_HASH SHA256=b5ec004b2712fd08e8861dc271428f048775200a2df719ccf575143ba749a3e9)
    FetchContent_MakeAvailable(glfw)
    target_link_libraries(walker PRIVATE glfw)
    target_compile_definitions(walker PRIVATE WALKER_WINDOW)
endif()
# Beside project.json, where the Studio looks for it.
set_target_properties(walker PROPERTIES RUNTIME_OUTPUT_DIRECTORY "$<1:${CMAKE_CURRENT_SOURCE_DIR}>")
if (WIN32)
    # The DLLs the program needs, beside it.
    add_custom_command(TARGET walker POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different $<TARGET_RUNTIME_DLLS:walker> $<TARGET_FILE_DIR:walker> COMMAND_EXPAND_LISTS)
endif()
