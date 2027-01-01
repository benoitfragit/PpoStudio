# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
target_sources(ppokit_network PRIVATE network_library.cpp)

# --- ppokit_graph_network : the compiled engine, behind C functions ----------
# One graph backend for all declarative projects, and the agent of PPOKit::Host (../host adds it).
add_library(ppokit_graph_network SHARED graph_network_library.cpp)
target_compile_definitions(ppokit_graph_network PRIVATE PPOKIT_DYNAMIC_GRAPH=1
    PPOKIT_PROGRAM_REGISTRY="${PPOSTUDIO_PROGRAM_REGISTRY}")
target_link_libraries(ppokit_graph_network PRIVATE PPOKit::Engine nlohmann_json::nlohmann_json)
# As the engine (../CMakeLists.txt): nothing reads errno after a square root, so a loop with one can be vectorized in the code of the
# headers that training runs in. IEEE square roots: the results are the same bytes. The step of Adam is in ../kernels/.
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(ppokit_graph_network PRIVATE -fno-math-errno)
endif()
ppostudio_plugin(ppokit_graph_network)
set_target_properties(ppokit_graph_network PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}" RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
# hidden leaves out the symbols of the static libraries and of the C++ library: only the C interface leaves.
if (UNIX AND NOT APPLE)
    set(_exports "${CMAKE_CURRENT_SOURCE_DIR}/graph_network_library.map")
    target_link_options(ppokit_graph_network PRIVATE "LINKER:--version-script=${_exports}")
    set_target_properties(ppokit_graph_network PROPERTIES LINK_DEPENDS "${_exports}")
endif()
ppokit_register_program(ppokit_graph_network)

if (PPOSTUDIO_BUILD_TESTS)
    # The backend built for one task, as a project could before ppokit_graph_network served them all: the network
    # DLL of the reach project, which the tests compare with the in-process learner.
    add_library(reach_network SHARED graph_network_library.cpp)
    ppokit_bind_task_contract(TARGET reach_network TASK "${PPOKIT_TEST_REACH_TASK}")
    target_compile_definitions(reach_network PRIVATE PPOKIT_PROGRAM_REGISTRY="${PPOSTUDIO_BUILD_REGISTRY}")
    target_link_libraries(reach_network PRIVATE PPOKit::Engine PPOKit::Core PPOKit::Schema PPOKit::Training Threads::Threads)
    ppostudio_plugin(reach_network)
    ppokit_register_program(reach_network)
endif()
