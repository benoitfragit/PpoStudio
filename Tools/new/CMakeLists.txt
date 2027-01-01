# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# ppokit-new <name> [--into DIR] and the start page of the studio: a project from a template, which already trains
# (scaffold.cpp), or one around a task of one's own, whose game is still to write (task_project.cpp); and the
# lines that build it (project_build.cpp).
add_library(ppokit_scaffold STATIC scaffold.cpp task_project.cpp project_files.cpp project_build.cpp)
add_library(PPOKit::Scaffold ALIAS ppokit_scaffold)
target_include_directories(ppokit_scaffold PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(ppokit_scaffold PUBLIC cxx_std_17)
target_compile_definitions(ppokit_scaffold PRIVATE ${PPOSTUDIO_PROJECT_DEFINITIONS})
target_link_libraries(ppokit_scaffold PRIVATE PPOKit::Engine PPOKit::Schema nlohmann_json::nlohmann_json)
include(Templates.cmake)

add_executable(ppokit-new main.cpp)
target_link_libraries(ppokit-new PRIVATE PPOKit::Scaffold PPOKit::Schema)
target_compile_definitions(ppokit-new PRIVATE PPOSTUDIO_VERSION="${PROJECT_VERSION}")
ppostudio_program(ppokit-new)
