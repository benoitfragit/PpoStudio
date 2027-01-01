# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Third-party dependencies of PPOStudio, fetched at configure time and pinned: by the SHA-256 of an archive, or by the
# commit of a Git repository. A tag can be moved, so none is used. Each archive says its version in a comment, which
# packaging/sbom.py reads.
#
#   Always:  nlohmann_json (MIT).
#   Several computers (PPOSTUDIO_BUILD_DISTRIBUTED): libsodium (ISC), used by one source file of Distributed/protection.
#   Tests:   rl_tools (MIT, header-only, CPU backend), the reference the learner is compared with.
#   Desktop: Dear ImGui (MIT), ImPlot (MIT), imnodes (MIT), raylib (zlib, with GLFW: zlib), rlImGui (zlib).
#
# Each dependency records its license file in PPOSTUDIO_THIRD_PARTY_LICENSES
# ("<name>|<file>" entries); cmake/Install.cmake ships them beside THIRD_PARTY_NOTICES.md.
include(FetchContent)

# The files of an archive get the time they are extracted: another version is compiled again.
if (POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()
# The options of a dependency are variables of this folder (set() below), not entries of the cache of the user.
set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)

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
set(JSON_Install ON)
FetchContent_Declare(json # v3.12.0
    URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
    URL_HASH SHA256=42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa)
FetchContent_MakeAvailable(json)
ppostudio_record_license(nlohmann_json "${json_SOURCE_DIR}/LICENSE.MIT")

# --- libsodium: the secrecy of what two computers say to each other ---------------
if (PPOSTUDIO_BUILD_DISTRIBUTED)
    # The archive of the release, whose minisign signature was checked with the key of its author when it was chosen.
    # SOURCE_SUBDIR: see rl_tools.
    FetchContent_Declare(sodium # 1.0.22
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
FetchContent_Declare(imgui # v1.92.1-docking
    URL https://github.com/ocornut/imgui/archive/44aa9a4b3a6f27d09a4eb5770d095cbd376dfc4b.tar.gz
    URL_HASH SHA256=5edeab51222d83b950db7637395a97a515806496e79af60d17f4e6644548845d)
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

FetchContent_Declare(implot # v0.17
    URL https://github.com/epezent/implot/archive/4707b245fbcd69075b1a8a74fa8d2435561b3134.tar.gz
    URL_HASH SHA256=f5228da176a03d9b179e2f58438b7f69d9e8555d2008243095dfab2a80c5e886)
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
set(BUILD_EXAMPLES OFF)
set(BUILD_GAMES OFF)
# raylib is linked statically into the programs; it is not installed on its own.
set(BUILD_SHARED_LIBS OFF)
FetchContent_Declare(raylib # 5.5
    URL https://github.com/raysan5/raylib/archive/c1ab645ca298a2801097931d1079b10ff7eb9df8.tar.gz
    URL_HASH SHA256=be3443c3fb97f7cbd18ae3f0ea2a73e6c1486128df33b639dce7e44070fc285d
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
