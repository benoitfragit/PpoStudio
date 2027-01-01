# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# --- The engine : for the programs, the tests and ppokit_graph_network. Not installed ---
# One library for several folders, which include each other: each folder adds its own sources.
add_library(ppokit_engine STATIC)
add_library(PPOKit::Engine ALIAS ppokit_engine)
target_include_directories(ppokit_engine PUBLIC "${PPOKIT_ENGINE_DIR}")
target_link_libraries(ppokit_engine PUBLIC PPOKit::Core PPOKit::Schema PPOKit::Training PPOKit::Artifacts PPOKit::Live
    Threads::Threads PRIVATE nlohmann_json::nlohmann_json)
# The options of ppokit_graph_network (network/), which trainings run in: nothing reads errno after a square root (the
# results are the same bytes), and nothing of the engine leaves the DLL it is linked into.
set_target_properties(ppokit_engine PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(ppokit_engine PRIVATE -fno-math-errno)
endif()

add_subdirectory(artifacts)
add_subdirectory(component)
add_subdirectory(schema)
add_subdirectory(eval)
add_subdirectory(runtime)
add_subdirectory(environment)
add_subdirectory(graph)
add_subdirectory(live)
add_subdirectory(demonstrations)
add_subdirectory(ipc)
add_subdirectory(kernels)
add_subdirectory(algorithms)
add_subdirectory(collection)
add_subdirectory(network)
add_subdirectory(host)
add_subdirectory(view)
