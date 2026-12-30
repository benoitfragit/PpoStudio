# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Third-party dependencies of PPOStudio, fetched at configure time and pinned.
#
#   Always:  nlohmann_json (MIT).
#   Several computers (PPOSTUDIO_BUILD_DISTRIBUTED): libsodium (ISC), used by one source file of Distributed/protection.
#   Tests:   rl_tools (MIT, header-only, CPU backend), the reference the learner is compared with.
#   Desktop: Dear ImGui (MIT), ImPlot (MIT), imnodes (MIT), raylib (zlib, with GLFW: zlib), rlImGui (zlib).
#
# Each dependency records its license file in PPOSTUDIO_THIRD_PARTY_LICENSES
# ("<name>|<file>" entries); cmake/Install.cmake ships them beside THIRD_PARTY_NOTICES.md.
include(FetchContent)

set(PPOSTUDIO_THIRD_PARTY_LICENSES "" CACHE INTERNAL "License files of the fetched dependencies")

# ppostudio_record_license(<name> <license file>)
function(ppostudio_record_license name file)
    if (NOT EXISTS "${file}")
        message(FATAL_ERROR "License file of ${name} not found: ${file}")
    endif()
    set(entries ${PPOSTUDIO_THIRD_PARTY_LICENSES})
    list(APPEND entries "${name}|${file}")
    list(REMOVE_DUPLICATES entries)
    set(PPOSTUDIO_THIRD_PARTY_LICENSES "${entries}" CACHE INTERNAL "License files of the fetched dependencies")
endfunction()

# --- nlohmann_json: JSON files of every tool ------------------------------------
# Installed with PPOStudio (headers and CMake package): the SDK's static libraries use it.
set(JSON_Install ON CACHE BOOL "Install nlohmann_json with PPOStudio" FORCE)
FetchContent_Declare(json GIT_REPOSITORY https://github.com/nlohmann/json.git GIT_TAG v3.12.0 GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(json)
ppostudio_record_license(nlohmann_json "${json_SOURCE_DIR}/LICENSE.MIT")

# --- libsodium: the secrecy of what two computers say to each other ---------------
if (PPOSTUDIO_BUILD_DISTRIBUTED)
    # The files of the archive get the time they are extracted: another version is compiled again.
    if (POLICY CMP0135)
        cmake_policy(SET CMP0135 NEW)
    endif()
    # The archive of the release, whose minisign signature was checked with the key of its author when it was chosen.
    # SOURCE_SUBDIR: see rl_tools.
    FetchContent_Declare(sodium
        URL https://github.com/jedisct1/libsodium/releases/download/1.0.22-RELEASE/libsodium-1.0.22.tar.gz
        URL_HASH SHA256=adbdd8f16149e81ac6078a03aca6fc03b592b89ef7b5ed83841c086191be3349
        SOURCE_SUBDIR sources-only)
    FetchContent_MakeAvailable(sodium)
    include("${CMAKE_CURRENT_LIST_DIR}/Libsodium.cmake")
    ppostudio_add_libsodium("${sodium_SOURCE_DIR}")
    ppostudio_record_license(libsodium "${sodium_SOURCE_DIR}/LICENSE")
endif()

# --- rl_tools: PPOKitBackendLearnerTests only, never installed -------------------
if (PPOSTUDIO_BUILD_TESTS)
    # Header-only: SOURCE_SUBDIR names a folder without CMakeLists.txt, so its own project, with
    # its install rules and its options, is not added. Its submodules name unavailable commits.
    FetchContent_Declare(rltools
        GIT_REPOSITORY https://github.com/rl-tools/rl-tools.git
        GIT_TAG 63a7520b2d0d967920ff14c7336ce4f7d682c21c
        GIT_SUBMODULES ""
        GIT_SUBMODULES_RECURSE FALSE
        SOURCE_SUBDIR sources-only)
    FetchContent_MakeAvailable(rltools)
    add_library(rl_tools_reference INTERFACE)
    target_include_directories(rl_tools_reference SYSTEM INTERFACE "${rltools_SOURCE_DIR}/include")
endif()

if (NOT PPOSTUDIO_BUILD_DESKTOP)
    return()
endif()

# --- Dear ImGui, ImPlot, imnodes: the studio's widgets --------------------------
FetchContent_Declare(imgui GIT_REPOSITORY https://github.com/ocornut/imgui.git GIT_TAG v1.92.1-docking GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(imgui)
file(GLOB PPOSTUDIO_IMGUI_SOURCES "${imgui_SOURCE_DIR}/*.cpp")
add_library(imgui STATIC ${PPOSTUDIO_IMGUI_SOURCES})
target_include_directories(imgui PUBLIC "${imgui_SOURCE_DIR}")
# rlImGui draws a list from its first vertex on: 16-bit indices would wrap in a page of more than 65536 vertices.
target_compile_definitions(imgui PUBLIC "ImDrawIdx=unsigned int")
# The first frame of a table whose columns are still empty divides 0 by 0 (imgui_tables.cpp, StretchWeight), then converts
# the result to an integer. It lasts one frame and it is not our code: robustness.yml looks for this kind in ours only.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(imgui PRIVATE -fno-sanitize=float-cast-overflow)
endif()
ppostudio_record_license("Dear ImGui" "${imgui_SOURCE_DIR}/LICENSE.txt")

FetchContent_Declare(implot GIT_REPOSITORY https://github.com/epezent/implot.git GIT_TAG v0.17 GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(implot)
add_library(implot STATIC "${implot_SOURCE_DIR}/implot.cpp" "${implot_SOURCE_DIR}/implot_items.cpp")
target_include_directories(implot PUBLIC "${implot_SOURCE_DIR}")
target_link_libraries(implot PUBLIC imgui)
ppostudio_record_license(ImPlot "${implot_SOURCE_DIR}/LICENSE")

# Pinned commit: it compiles against Dear ImGui 1.92.1. Only the sources are used: SOURCE_SUBDIR
# names a folder without CMakeLists.txt, so imnodes' own project (other ImGui targets) is not added.
FetchContent_Declare(imnodes
    GIT_REPOSITORY https://github.com/Nelarius/imnodes.git
    GIT_TAG 2d0c280b07b2f62b120034811cc6e41251673961
    SOURCE_SUBDIR sources-only)
FetchContent_MakeAvailable(imnodes)
add_library(imnodes STATIC "${imnodes_SOURCE_DIR}/imnodes.cpp")
target_include_directories(imnodes PUBLIC "${imnodes_SOURCE_DIR}")
target_link_libraries(imnodes PUBLIC imgui)
ppostudio_record_license(imnodes "${imnodes_SOURCE_DIR}/LICENSE.md")

# --- raylib and rlImGui: the window of ppokit-studio and ppokit-viewer ----------
set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(BUILD_GAMES OFF CACHE BOOL "" FORCE)
# raylib is linked statically into the programs; it is not installed on its own.
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
FetchContent_Declare(raylib GIT_REPOSITORY https://github.com/raysan5/raylib.git GIT_TAG 5.5 GIT_SHALLOW TRUE
    # Linked into the programs only: its install rules (headers, library) stay out of PPOStudio.
    EXCLUDE_FROM_ALL)
if (CMAKE_VERSION VERSION_LESS 3.28)
    # EXCLUDE_FROM_ALL above means nothing to it: said here instead.
    FetchContent_GetProperties(raylib)
    if (NOT raylib_POPULATED)
        FetchContent_Populate(raylib)
        add_subdirectory("${raylib_SOURCE_DIR}" "${raylib_BINARY_DIR}" EXCLUDE_FROM_ALL)
    endif()
else()
    FetchContent_MakeAvailable(raylib)
endif()
ppostudio_record_license(raylib "${raylib_SOURCE_DIR}/LICENSE")
ppostudio_record_license(GLFW "${raylib_SOURCE_DIR}/src/external/glfw/LICENSE.md")

# Frozen at the rlImGui implementation for Dear ImGui 1.92.1. Do not follow main: it now
# requires newer ImFontConfig APIs.
FetchContent_Declare(rlimgui
    GIT_REPOSITORY https://github.com/raylib-extras/rlImGui.git
    GIT_TAG 4d8a61842903978bc42adf3347cd34f4e6524efc)
FetchContent_MakeAvailable(rlimgui)
add_library(rlImGui STATIC "${rlimgui_SOURCE_DIR}/rlImGui.cpp")
target_include_directories(rlImGui PUBLIC "${rlimgui_SOURCE_DIR}" "${imgui_SOURCE_DIR}")
target_compile_definitions(rlImGui PUBLIC NO_FONT_AWESOME)
# raylib brings its OpenGL and windowing libraries with it on every platform.
target_link_libraries(rlImGui PUBLIC imgui raylib)
ppostudio_record_license(rlImGui "${rlimgui_SOURCE_DIR}/LICENSE")
