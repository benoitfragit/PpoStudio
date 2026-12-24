# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Only installed SDK headers are visible through PPOKit targets.
set(PPOKIT_INCLUDE_DIRS "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")

# --- ppokit::core and ppokit::heads : algorithmic building blocks (header-only)
add_library(ppokit_core INTERFACE)
add_library(PPOKit::Core ALIAS ppokit_core)
target_include_directories(ppokit_core INTERFACE ${PPOKIT_INCLUDE_DIRS})
target_compile_features(ppokit_core INTERFACE cxx_std_17)

# --- ppokit::artifacts : transactional artifact files ------------------------
add_library(ppokit_artifacts STATIC src/artifacts/atomic_file.cpp src/artifacts/artifact.cpp src/artifacts/sha256.cpp)
add_library(PPOKit::Artifacts ALIAS ppokit_artifacts)
target_include_directories(ppokit_artifacts PUBLIC ${PPOKIT_INCLUDE_DIRS})
target_compile_features(ppokit_artifacts PUBLIC cxx_std_17)
target_link_libraries(ppokit_artifacts PRIVATE nlohmann_json::nlohmann_json)

# --- ppokit::component : black-box component DLLs (C ABI, loader, graph node) ---
add_library(ppokit_component STATIC src/component/library.cpp src/component/native_module.cpp)
add_library(PPOKit::Component ALIAS ppokit_component)
target_include_directories(ppokit_component PUBLIC ${PPOKIT_INCLUDE_DIRS})
target_compile_features(ppokit_component PUBLIC cxx_std_17)
target_link_libraries(ppokit_component PUBLIC ${CMAKE_DL_LIBS} PRIVATE nlohmann_json::nlohmann_json)
# Component DLLs only need the C ABI and the header-only SDK.
add_library(ppokit_component_sdk INTERFACE)
add_library(PPOKit::ComponentSdk ALIAS ppokit_component_sdk)
target_include_directories(ppokit_component_sdk INTERFACE ${PPOKIT_INCLUDE_DIRS})
target_compile_features(ppokit_component_sdk INTERFACE cxx_std_17)

# --- ppokit::schema and ppokit::eval : task, graph and evaluation files ------
add_library(ppokit_schema STATIC src/schema/json_validation.cpp src/schema/task_schema.cpp
    src/schema/task_codegen.cpp src/schema/network_schema.cpp src/schema/train_schema.cpp
    src/schema/block_graph_schema.cpp src/schema/project.cpp src/schema/policy_reference.cpp
    src/eval/evaluation.cpp src/eval/best_store.cpp)
add_library(PPOKit::Schema ALIAS ppokit_schema)
# Evaluation suites share the JSON validation of the schema files.
add_library(PPOKit::Evaluation ALIAS ppokit_schema)
target_include_directories(ppokit_schema PUBLIC ${PPOKIT_INCLUDE_DIRS})
target_compile_features(ppokit_schema PUBLIC cxx_std_17)
target_link_libraries(ppokit_schema PUBLIC PPOKit::Component PPOKit::Artifacts PRIVATE nlohmann_json::nlohmann_json)

# --- ppokit::runtime : curriculum (stages, promotion, persistence) -----------
add_library(ppokit_training STATIC src/runtime/curriculum.cpp src/runtime/run_log.cpp src/runtime/run_state.cpp src/runtime/writer_lock.cpp
    src/runtime/observers.cpp src/runtime/publication.cpp src/runtime/step_pool.cpp src/runtime/history.cpp)
add_library(PPOKit::Training ALIAS ppokit_training)
target_link_libraries(ppokit_training PUBLIC PPOKit::Schema PPOKit::Core
    PRIVATE PPOKit::Artifacts nlohmann_json::nlohmann_json Threads::Threads)

# --- ppokit::network : clients of the network and environment DLLs (stable C APIs) ---
add_library(ppokit_network STATIC src/network/network_library.cpp src/environment/environment_library.cpp
    src/environment/python_environment.cpp src/environment/python_process.cpp)
add_library(PPOKit::Network ALIAS ppokit_network)
target_include_directories(ppokit_network PUBLIC ${PPOKIT_INCLUDE_DIRS})
target_compile_features(ppokit_network PUBLIC cxx_std_17)
target_link_libraries(ppokit_network PUBLIC PPOKit::Component PRIVATE PPOKit::Schema nlohmann_json::nlohmann_json)
# The Python side of the games written in Python travels inside the library.
ppokit_embed_files(TARGET ppokit_network HEADER python_worker.hpp NAMESPACE ppokit::environment::detail::python
    FILES Worker src/environment/python_worker.py)

# One graph backend for all declarative single-agent projects.
add_library(ppokit_graph_network SHARED src/network/graph_network_library.cpp)
target_compile_definitions(ppokit_graph_network PRIVATE PPOKIT_DYNAMIC_GRAPH=1
    PPOKIT_PROGRAM_REGISTRY="${CMAKE_BINARY_DIR}/ppokit_programs_$<CONFIG>.txt")
target_link_libraries(ppokit_graph_network PRIVATE PPOKit::Core PPOKit::Schema PPOKit::Training Threads::Threads)
set_target_properties(ppokit_graph_network PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON PREFIX "")
set_target_properties(ppokit_graph_network PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}" RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
ppokit_register_program(ppokit_graph_network)

# --- ppokit::live : the studio watches and commands a run (loopback socket) ---
add_library(ppokit_live STATIC src/ipc/control.cpp src/live/datagram.cpp)
add_library(PPOKit::Live ALIAS ppokit_live)
target_include_directories(ppokit_live PUBLIC ${PPOKIT_INCLUDE_DIRS})
target_compile_features(ppokit_live PUBLIC cxx_std_17)
target_link_libraries(ppokit_live PUBLIC PPOKit::Training PRIVATE nlohmann_json::nlohmann_json Threads::Threads)
if (WIN32)
    target_link_libraries(ppokit_live PRIVATE ws2_32)
endif()

# --- ppokit::host : an agent that learns inside a program that keeps its own loop ---
add_library(ppokit_host STATIC src/host/agent.cpp)
add_library(PPOKit::Host ALIAS ppokit_host)
target_include_directories(ppokit_host PUBLIC ${PPOKIT_INCLUDE_DIRS})
target_compile_features(ppokit_host PUBLIC cxx_std_17)
target_link_libraries(ppokit_host PUBLIC PPOKit::Core PRIVATE PPOKit::Live PPOKit::Training PPOKit::Schema
    nlohmann_json::nlohmann_json)

# --- ppokit::view : Visualiseur views fed in UDP, for ppokit-viewer (no graphics library) ---
add_library(ppokit_view STATIC src/view/view_library.cpp)
add_library(PPOKit::View ALIAS ppokit_view)
target_include_directories(ppokit_view PUBLIC ${PPOKIT_INCLUDE_DIRS})
target_compile_features(ppokit_view PUBLIC cxx_std_17)
target_link_libraries(ppokit_view PUBLIC PPOKit::Live PPOKit::Component)

# --- ppokit::backend::rltools : learner on generated networks ---------------
# rl_tools (header-only) comes from cmake/Dependencies.cmake.
add_library(ppokit_backend_rltools INTERFACE)
add_library(PPOKit::BackendRltools ALIAS ppokit_backend_rltools)
target_link_libraries(ppokit_backend_rltools INTERFACE PPOKit::Core RLtools::Core)

# Source-build helper for the fixed-contract graph adapter. Installed projects use ppokit_graph_network.
function(ppokit_add_network_library)
    cmake_parse_arguments(PARSE_ARGV 0 ARG "" "TARGET;TASK" "")
    if (NOT ARG_TARGET OR NOT ARG_TASK)
        message(FATAL_ERROR "ppokit_add_network_library: TARGET and TASK are required")
    endif()
    set(backend "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/src/network/graph_network_library.cpp")
    add_library(${ARG_TARGET} SHARED "${backend}")
    ppokit_bind_task_contract(TARGET ${ARG_TARGET} TASK "${ARG_TASK}")
    target_compile_definitions(${ARG_TARGET} PRIVATE PPOKIT_PROGRAM_REGISTRY="${CMAKE_BINARY_DIR}/ppokit_programs_$<CONFIG>.txt")
    target_link_libraries(${ARG_TARGET} PRIVATE PPOKit::Core PPOKit::Schema PPOKit::Training Threads::Threads)
    # Only the C API is exported; "lib" is not prepended, so the file is named like the target.
    set_target_properties(${ARG_TARGET} PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON PREFIX "")
    ppokit_register_program(${ARG_TARGET})
endfunction()
