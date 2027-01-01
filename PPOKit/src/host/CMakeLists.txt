# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# The agent is in ppokit_graph_network, with the engine.
target_sources(ppokit_graph_network PRIVATE agent_engine.cpp)

# --- ppokit::host : an agent that learns inside a program that keeps its own loop ---
# The C++ class over the C functions of ppokit_graph_network.
add_library(ppokit_host STATIC agent.cpp)
add_library(PPOKit::Host ALIAS ppokit_host)
target_include_directories(ppokit_host PUBLIC ${PPOKIT_INCLUDE_DIRS})
target_compile_features(ppokit_host PUBLIC cxx_std_17)
target_link_libraries(ppokit_host PUBLIC PPOKit::Core PRIVATE ppokit_graph_network)
