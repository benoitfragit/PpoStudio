# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# --- ppokit::editor : editable block graphs behind the network editor (no GUI) ---
# One library for several folders, which include each other: each folder adds its own sources.
add_library(ppokit_editor STATIC)
add_library(PPOKit::Editor ALIAS ppokit_editor)
target_include_directories(ppokit_editor PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
# The report of a run names the version that wrote it.
target_compile_definitions(ppokit_editor PRIVATE PPOSTUDIO_VERSION="${PROJECT_VERSION}")
target_link_libraries(ppokit_editor PUBLIC PPOKit::Engine PPOKit::Schema PPOKit::Training PPOKit::Artifacts nlohmann_json::nlohmann_json
    Threads::Threads)

add_subdirectory(project)
add_subdirectory(documents)
add_subdirectory(training)
add_subdirectory(analysis)
