# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# include/ holds the public headers (cmake/PublicHeaders.cmake), the only ones PPOKit:: targets show and
# the only ones installed. engine/ holds the others: networks, PPO, learners, run files. No library that is
# installed holds code of the engine, except ppokit_graph_network, which shows C functions only.
set(PPOKIT_INCLUDE_DIRS "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
set(PPOKIT_ENGINE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/engine")

# --- ppokit::core : the public headers alone, for a game (header-only) ------
add_library(ppokit_core INTERFACE)
add_library(PPOKit::Core ALIAS ppokit_core)
target_include_directories(ppokit_core INTERFACE ${PPOKIT_INCLUDE_DIRS})
target_compile_features(ppokit_core INTERFACE cxx_std_17)

# --- ppokit::artifacts : transactional artifact files ------------------------
add_library(ppokit_artifacts STATIC src/artifacts/atomic_file.cpp src/artifacts/artifact.cpp src/artifacts/sha256.cpp)
add_library(PPOKit::Artifacts ALIAS ppokit_artifacts)
target_include_directories(ppokit_artifacts PUBLIC ${PPOKIT_INCLUDE_DIRS} PRIVATE "${PPOKIT_ENGINE_DIR}")
target_compile_features(ppokit_artifacts PUBLIC cxx_std_17)
target_link_libraries(ppokit_artifacts PRIVATE nlohmann_json::nlohmann_json)

# --- ppokit::component : black-box component DLLs (C ABI, loader, C++ client) ---
add_library(ppokit_component STATIC src/component/library.cpp src/component/native_module.cpp)
add_library(PPOKit::Component ALIAS ppokit_component)
target_include_directories(ppokit_component PUBLIC ${PPOKIT_INCLUDE_DIRS} PRIVATE "${PPOKIT_ENGINE_DIR}")
target_compile_features(ppokit_component PUBLIC cxx_std_17)
target_link_libraries(ppokit_component PUBLIC ${CMAKE_DL_LIBS} PRIVATE nlohmann_json::nlohmann_json)
# Component DLLs only need the C ABI and the header-only SDK.
add_library(ppokit_component_sdk INTERFACE)
add_library(PPOKit::ComponentSdk ALIAS ppokit_component_sdk)
target_include_directories(ppokit_component_sdk INTERFACE ${PPOKIT_INCLUDE_DIRS})
target_compile_features(ppokit_component_sdk INTERFACE cxx_std_17)

# --- ppokit::schema and ppokit::eval : task, graph and evaluation files ------
add_library(ppokit_schema STATIC src/schema/json_validation.cpp src/schema/task_schema.cpp
    src/schema/project.cpp src/schema/policy_reference.cpp
    src/eval/evaluation.cpp src/eval/best_store.cpp)
add_library(PPOKit::Schema ALIAS ppokit_schema)
# Evaluation suites share the JSON validation of the schema files.
add_library(PPOKit::Evaluation ALIAS ppokit_schema)
target_include_directories(ppokit_schema PUBLIC ${PPOKIT_INCLUDE_DIRS} PRIVATE "${PPOKIT_ENGINE_DIR}")
target_compile_features(ppokit_schema PUBLIC cxx_std_17)
target_link_libraries(ppokit_schema PUBLIC PPOKit::Component PPOKit::Artifacts PRIVATE nlohmann_json::nlohmann_json)

# --- ppokit::runtime : curriculum (stages, promotion, persistence) -----------
add_library(ppokit_training STATIC src/runtime/curriculum.cpp)
add_library(PPOKit::Training ALIAS ppokit_training)
target_include_directories(ppokit_training PRIVATE "${PPOKIT_ENGINE_DIR}")
target_link_libraries(ppokit_training PUBLIC PPOKit::Schema PPOKit::Core
    PRIVATE PPOKit::Artifacts nlohmann_json::nlohmann_json)

# --- ppokit::network : clients of the network and environment DLLs (stable C APIs) ---
add_library(ppokit_network STATIC src/network/network_library.cpp src/environment/environment_library.cpp
    src/environment/python_environment.cpp src/environment/python_process.cpp)
add_library(PPOKit::Network ALIAS ppokit_network)
target_include_directories(ppokit_network PUBLIC ${PPOKIT_INCLUDE_DIRS})
target_compile_features(ppokit_network PUBLIC cxx_std_17)
# Private observation phases and the functions that ppokit-run alone calls.
target_include_directories(ppokit_network PRIVATE "${PPOKIT_ENGINE_DIR}")
target_link_libraries(ppokit_network PUBLIC PPOKit::Component PRIVATE PPOKit::Schema nlohmann_json::nlohmann_json)
# The Python side of the games written in Python travels inside the library.
ppokit_embed_files(TARGET ppokit_network HEADER python_worker.hpp NAMESPACE ppokit::environment::detail::python
    FILES Worker src/environment/python_worker.py)

# --- ppokit::live : the frames of a running game, for whoever watches (loopback socket) ---
add_library(ppokit_live STATIC src/live/datagram.cpp)
add_library(PPOKit::Live ALIAS ppokit_live)
target_include_directories(ppokit_live PUBLIC ${PPOKIT_INCLUDE_DIRS})
target_compile_features(ppokit_live PUBLIC cxx_std_17)
target_link_libraries(ppokit_live PUBLIC PPOKit::Training PRIVATE nlohmann_json::nlohmann_json Threads::Threads)
if (WIN32)
    target_link_libraries(ppokit_live PRIVATE ws2_32)
endif()

# --- The engine : for the programs, the tests and ppokit_graph_network. Not installed ---
add_library(ppokit_engine STATIC src/schema/task_codegen.cpp src/schema/network_schema.cpp src/schema/train_schema.cpp
    src/schema/block_graph_schema.cpp src/runtime/run_log.cpp src/runtime/run_state.cpp src/runtime/writer_lock.cpp
    src/runtime/observers.cpp src/runtime/publication.cpp src/runtime/step_pool.cpp src/runtime/history.cpp
    src/demonstrations/demonstrations.cpp
    src/schema/signal_catalog.cpp src/schema/compute_schema.cpp
    src/compute/signal_row.cpp src/compute/recipe.cpp src/compute/plan.cpp src/compute/project_task.cpp
    src/compute/input_comparison.cpp src/compute/block_values.cpp src/compute/frozen_policy.cpp src/compute/policy_actor.cpp
    src/view/value_trace.cpp
    src/ipc/control.cpp src/kernels/kernels.cpp src/kernels/kernels_baseline.cpp src/kernels/kernels_avx2.cpp
    src/kernels/kernels_avx512.cpp)
# The loops of the blocks, once per vector length; the processor picks one when a program starts. MSVC
# compiles these instructions without an option. Another processor than x86 uses the baseline alone.
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86)$")
    set_source_files_properties(src/kernels/kernels_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2")
    set_source_files_properties(src/kernels/kernels_avx512.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f")
endif()
target_include_directories(ppokit_engine PUBLIC "${PPOKIT_ENGINE_DIR}")
target_link_libraries(ppokit_engine PUBLIC PPOKit::Core PPOKit::Schema PPOKit::Training PPOKit::Artifacts PPOKit::Live
    Threads::Threads PRIVATE nlohmann_json::nlohmann_json)

# The environment of a project that computes its observation: for the programs, not for the network library.
add_library(ppokit_computed_environment STATIC src/compute/computed_environment.cpp)
target_link_libraries(ppokit_computed_environment PUBLIC ppokit_engine PPOKit::Network)

# --- ppokit_graph_network : the compiled engine, behind C functions ----------
# One graph backend for all declarative projects, and the agent of PPOKit::Host.
add_library(ppokit_graph_network SHARED src/network/graph_network_library.cpp src/host/agent_engine.cpp)
target_compile_definitions(ppokit_graph_network PRIVATE PPOKIT_DYNAMIC_GRAPH=1
    PPOKIT_PROGRAM_REGISTRY="${PPOSTUDIO_PROGRAM_REGISTRY}")
target_link_libraries(ppokit_graph_network PRIVATE ppokit_engine nlohmann_json::nlohmann_json)
# Nothing reads errno after a square root: without it a loop with one can be vectorized. Only for this library,
# which training runs in. IEEE square roots: the results are the same bytes. The step of Adam is in src/kernels/.
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(ppokit_graph_network PRIVATE -fno-math-errno)
endif()
set_target_properties(ppokit_graph_network PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON PREFIX "")
set_target_properties(ppokit_graph_network PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}" RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
# hidden leaves out the symbols of the static libraries and of the C++ library: only the C interface leaves.
if (UNIX AND NOT APPLE)
    set(_exports "${CMAKE_CURRENT_SOURCE_DIR}/src/network/graph_network_library.map")
    target_link_options(ppokit_graph_network PRIVATE "LINKER:--version-script=${_exports}")
    set_target_properties(ppokit_graph_network PROPERTIES LINK_DEPENDS "${_exports}")
endif()
ppokit_register_program(ppokit_graph_network)

# --- ppokit::host : an agent that learns inside a program that keeps its own loop ---
# The C++ class over the C functions of ppokit_graph_network, where the agent is.
add_library(ppokit_host STATIC src/host/agent.cpp)
add_library(PPOKit::Host ALIAS ppokit_host)
target_include_directories(ppokit_host PUBLIC ${PPOKIT_INCLUDE_DIRS})
target_compile_features(ppokit_host PUBLIC cxx_std_17)
target_link_libraries(ppokit_host PUBLIC PPOKit::Core PRIVATE ppokit_graph_network)

# --- ppokit::view : Visualiseur views fed in UDP, for ppokit-viewer (no graphics library) ---
add_library(ppokit_view STATIC src/view/view_library.cpp)
add_library(PPOKit::View ALIAS ppokit_view)
target_include_directories(ppokit_view PUBLIC ${PPOKIT_INCLUDE_DIRS})
target_compile_features(ppokit_view PUBLIC cxx_std_17)
target_link_libraries(ppokit_view PUBLIC PPOKit::Live PPOKit::Component)
