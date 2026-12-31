# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
add_executable(PPOKitKernelsTests graph/kernels_tests.cpp)
target_link_libraries(PPOKitKernelsTests PRIVATE PPOKit::Core)
add_test(NAME PPOKitKernelsTests COMMAND PPOKitKernelsTests)

add_executable(PPOKitDqnTests graph/dqn_tests.cpp)
target_link_libraries(PPOKitDqnTests PRIVATE PPOKit::Schema PPOKit::Core PPOKit::Artifacts)
add_test(NAME PPOKitDqnTests COMMAND PPOKitDqnTests)

add_executable(PPOKitSacTests graph/sac_tests.cpp)
target_link_libraries(PPOKitSacTests PRIVATE PPOKit::Schema PPOKit::Core PPOKit::Artifacts Threads::Threads)
add_test(NAME PPOKitSacTests COMMAND PPOKitSacTests)

add_executable(PPOKitImitationTests graph/imitation_tests.cpp)
target_link_libraries(PPOKitImitationTests PRIVATE PPOKit::Schema PPOKit::Core PPOKit::Artifacts Threads::Threads)
add_test(NAME PPOKitImitationTests COMMAND PPOKitImitationTests)

add_executable(PPOKitGraphBlocksTests graph/graph_blocks_tests.cpp)
target_link_libraries(PPOKitGraphBlocksTests PRIVATE PPOKit::Core Threads::Threads)
add_test(NAME PPOKitGraphBlocksTests COMMAND PPOKitGraphBlocksTests)

add_executable(PPOKitGraphEngineTests graph/graph_engine_tests.cpp)
target_link_libraries(PPOKitGraphEngineTests PRIVATE PPOKit::Core)
# As ppokit_graph_network: the step of Adam under test is the one training runs.
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(PPOKitGraphEngineTests PRIVATE -fno-math-errno)
endif()
add_test(NAME PPOKitGraphEngineTests COMMAND PPOKitGraphEngineTests)

add_executable(PPOKitCheckpointIoTests graph/checkpoint_io_tests.cpp)
target_link_libraries(PPOKitCheckpointIoTests PRIVATE PPOKit::Core PPOKit::Artifacts)
add_test(NAME PPOKitCheckpointIoTests COMMAND PPOKitCheckpointIoTests)

# The blocks and activations of graph/blocks_extra.hpp, engine and schema together.
add_executable(PPOKitGraphBlocksExtraTests graph/graph_blocks_extra_tests.cpp)
target_link_libraries(PPOKitGraphBlocksExtraTests PRIVATE PPOKit::Editor PPOKit::Schema PPOKit::Core)
target_compile_definitions(PPOKitGraphBlocksExtraTests PRIVATE
    PPOKIT_BLUE_TASK="${_fixtures}/blue_patrol/task.json")
add_test(NAME PPOKitGraphBlocksExtraTests COMMAND PPOKitGraphBlocksExtraTests)

add_executable(PPOKitGraphLearnerTests graph/graph_learner_tests.cpp)
target_link_libraries(PPOKitGraphLearnerTests PRIVATE PPOKit::Schema PPOKit::Evaluation PPOKit::Core)
target_compile_definitions(PPOKitGraphLearnerTests PRIVATE
    PPOKIT_CORRIDOR_TASK="${_fixtures}/corridor/task.json"
    PPOKIT_CORRIDOR_BLOCKS="${_fixtures}/corridor/graph_blocks.json"
    PPOKIT_CORRIDOR_SMOKE_SUITE="${_fixtures}/corridor/eval/smoke.json"
    PPOKIT_SWITCH_TASK="${_fixtures}/switch/task.json"
    PPOKIT_SWITCH_GRAPH="${_fixtures}/switch/graph.json"
    PPOKIT_SWITCH_SHARED_GRAPH="${_fixtures}/switch/shared_graph.json"
    PPOKIT_BLUE_TASK="${_fixtures}/blue_patrol/task.json"
    PPOKIT_BLUE_ATTENTION_GRAPH="${_fixtures}/blue_attention/graph.json")
add_test(NAME PPOKitGraphLearnerTests COMMAND PPOKitGraphLearnerTests)

# No environment or training campaign: two scalar graph configurations and one KL rejection each.
add_executable(PPOKitGraphKlGuardTests graph/graph_kl_guard_tests.cpp)
target_link_libraries(PPOKitGraphKlGuardTests PRIVATE PPOKit::Core PPOKit::Artifacts Threads::Threads)
add_test(NAME PPOKitGraphKlGuardTests COMMAND PPOKitGraphKlGuardTests)

# Networks with a memory (gru block): states, sequences, checkpoints and inference.
add_executable(PPOKitGraphMemoryTests graph/graph_memory_tests.cpp)
target_link_libraries(PPOKitGraphMemoryTests PRIVATE PPOKit::Schema PPOKit::Core)
target_compile_definitions(PPOKitGraphMemoryTests PRIVATE
    PPOKIT_SWITCH_TASK="${_fixtures}/switch/task.json"
    PPOKIT_TEAM_LINE_GRAPH_PROJECT="${_fixtures}/team_line_graph")
add_test(NAME PPOKitGraphMemoryTests COMMAND PPOKitGraphMemoryTests)

# The same tests with an lstm block as the memory: learners, checkpoints and policy do not know which it is.
add_executable(PPOKitGraphMemoryLstmTests graph/graph_memory_tests.cpp)
target_link_libraries(PPOKitGraphMemoryLstmTests PRIVATE PPOKit::Schema PPOKit::Core)
target_compile_definitions(PPOKitGraphMemoryLstmTests PRIVATE
    PPOKIT_MEMORY_BLOCK="lstm"
    PPOKIT_SWITCH_TASK="${_fixtures}/switch/task.json"
    PPOKIT_TEAM_LINE_GRAPH_PROJECT="${_fixtures}/team_line_graph")
add_test(NAME PPOKitGraphMemoryLstmTests COMMAND PPOKitGraphMemoryLstmTests)

# Rollouts shared between a learner and collectors on several threads: the learner is the one that plays alone.
add_executable(PPOKitCollectionTests graph/collection_tests.cpp)
ppokit_use_utf8_paths(PPOKitCollectionTests)
target_link_libraries(PPOKitCollectionTests PRIVATE PPOKit::Schema PPOKit::Core PPOKit::Training nlohmann_json::nlohmann_json
    Threads::Threads)
target_compile_definitions(PPOKitCollectionTests PRIVATE PPOKIT_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
add_test(NAME PPOKitCollectionTests COMMAND PPOKitCollectionTests)

# The same through the shared network library.
add_executable(PPOKitCollectionLibraryTests graph/collection_library_tests.cpp)
ppokit_use_utf8_paths(PPOKitCollectionLibraryTests)
target_link_libraries(PPOKitCollectionLibraryTests PRIVATE PPOKit::Network PPOKit::Schema PPOKit::Core Threads::Threads)
add_dependencies(PPOKitCollectionLibraryTests ppokit_graph_network)
target_compile_definitions(PPOKitCollectionLibraryTests PRIVATE PPOKIT_SHARED_GRAPH_NETWORK="$<TARGET_FILE:ppokit_graph_network>")
add_test(NAME PPOKitCollectionLibraryTests COMMAND PPOKitCollectionLibraryTests)

# The team learner of the shared graph backend on a declarative team project.
add_executable(PPOKitTeamGraphLearnerTests graph/team_graph_learner_tests.cpp)
target_link_libraries(PPOKitTeamGraphLearnerTests PRIVATE PPOKit::Network PPOKit::Core PPOKit::Schema
    PPOKit::Training nlohmann_json::nlohmann_json)
add_dependencies(PPOKitTeamGraphLearnerTests ppokit_graph_network)
target_compile_definitions(PPOKitTeamGraphLearnerTests PRIVATE
    PPOKIT_SHARED_GRAPH_NETWORK="$<TARGET_FILE:ppokit_graph_network>"
    PPOKIT_TEAM_GRAPH_PROJECT="${_fixtures}/team_graph")
add_test(NAME PPOKitTeamGraphLearnerTests COMMAND PPOKitTeamGraphLearnerTests)

add_executable(PPOKitTeamDiagnosticsTests graph/team_diagnostics_tests.cpp)
target_link_libraries(PPOKitTeamDiagnosticsTests PRIVATE nlohmann_json::nlohmann_json)
target_compile_definitions(PPOKitTeamDiagnosticsTests PRIVATE PPOKIT_TEAM_GRAPH_PROJECT="${_fixtures}/team_graph")
add_test(NAME PPOKitTeamDiagnosticsTests COMMAND PPOKitTeamDiagnosticsTests)
