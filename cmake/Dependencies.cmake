# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Third-party dependencies of PPOStudio, fetched at configure time and pinned.
#
#   Always:  nlohmann_json (MIT).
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

# --- rl_tools: PPOKitBackendLearnerTests only, never installed -------------------
if (PPOSTUDIO_BUILD_TESTS)
    set(RL_TOOLS_ENABLE_TARGETS OFF CACHE BOOL "Build upstream RLtools examples" FORCE)
    set(RL_TOOLS_ENABLE_TESTS OFF CACHE BOOL "Build upstream RLtools tests" FORCE)
    set(RL_TOOLS_ENABLE_HDF5 OFF CACHE BOOL "Use RLtools HDF5" FORCE)
    set(RL_TOOLS_ENABLE_TENSORBOARD OFF CACHE BOOL "Use RLtools TensorBoard" FORCE)
    set(RL_TOOLS_BACKEND_ENABLE_CUDA OFF CACHE BOOL "Use RLtools CUDA" FORCE)
    FetchContent_Declare(rltools
        GIT_REPOSITORY https://github.com/rl-tools/rl-tools.git
        GIT_TAG 63a7520b2d0d967920ff14c7336ce4f7d682c21c
        # RLtools::Core is header-only. The upstream optional submodules include
        # unavailable commits; do not fetch them (CMP0097 NEW, CMake >= 3.16).
        GIT_SUBMODULES ""
        GIT_SUBMODULES_RECURSE FALSE
        EXCLUDE_FROM_ALL)
    FetchContent_MakeAvailable(rltools)
    if (NOT TARGET RLtools::Core)
        message(FATAL_ERROR "RLtools::Core is missing after FetchContent")
    endif()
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
FetchContent_MakeAvailable(raylib)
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
