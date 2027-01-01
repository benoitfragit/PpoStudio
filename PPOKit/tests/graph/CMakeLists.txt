# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
ppokit_add_test(PPOKitKernelsTests SOURCES kernels_tests.cpp LIBRARIES PPOKit::Core PPOKit::Engine)

ppokit_add_test(PPOKitDqnTests
    SOURCES dqn_tests.cpp
    LIBRARIES PPOKit::Schema PPOKit::Core PPOKit::Artifacts PPOKit::Engine)

ppokit_add_test(PPOKitSacTests
    SOURCES sac_tests.cpp
    LIBRARIES PPOKit::Schema PPOKit::Core PPOKit::Artifacts Threads::Threads PPOKit::Engine)
ppokit_counts_allocations(PPOKitSacTests)
if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    # GCC does not see that the sizes of the replay memory are those of its constructor.
    target_compile_options(PPOKitDqnTests PRIVATE -Wno-stringop-overread -Wno-array-bounds)
    target_compile_options(PPOKitSacTests PRIVATE -Wno-stringop-overread -Wno-array-bounds)
endif()

ppokit_add_test(PPOKitImitationTests
    SOURCES imitation_tests.cpp
    LIBRARIES PPOKit::Schema PPOKit::Core PPOKit::Artifacts Threads::Threads PPOKit::Engine)
ppokit_counts_allocations(PPOKitImitationTests)

ppokit_add_test(PPOKitGraphBlocksTests
    SOURCES graph_blocks_tests.cpp
    LIBRARIES PPOKit::Core Threads::Threads PPOKit::Engine)

ppokit_add_test(PPOKitGraphEngineTests SOURCES graph_engine_tests.cpp LIBRARIES PPOKit::Core PPOKit::Engine)

# As ppokit_graph_network: the step of Adam under test is the one training runs.
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(PPOKitGraphEngineTests PRIVATE -fno-math-errno)
endif()

ppokit_add_test(PPOKitCheckpointIoTests
    SOURCES checkpoint_io_tests.cpp
    LIBRARIES PPOKit::Core PPOKit::Artifacts PPOKit::Engine)

# The blocks and activations of graph/blocks_extra.hpp, engine and schema together.
ppokit_add_test(PPOKitGraphBlocksExtraTests
    SOURCES graph_blocks_extra_tests.cpp
    LIBRARIES PPOKit::Editor PPOKit::Schema PPOKit::Core
    DEFINITIONS PPOKIT_BLUE_TASK="${PPOKIT_TEST_FIXTURES}/blue_patrol/task.json")
ppokit_counts_allocations(PPOKitGraphBlocksExtraTests)

# A measure between two limits that move with it: the block, its schema and the learners that train it.
ppokit_add_test(PPOKitDynamicRangeTests
    SOURCES dynamic_range_tests.cpp
    LIBRARIES PPOKit::Schema PPOKit::Core PPOKit::Training nlohmann_json::nlohmann_json PPOKit::Engine
    DEFINITIONS
        PPOKIT_DYNAMIC_RANGE_PROJECT="${PPOKIT_TEST_FIXTURES}/dynamic_range"
        PPOKIT_TEAM_LINE_GRAPH_PROJECT="${PPOKIT_TEST_FIXTURES}/team_line_graph")
ppokit_counts_allocations(PPOKitDynamicRangeTests)

ppokit_add_test(PPOKitGraphLearnerTests
    SOURCES graph_learner_tests.cpp
    LIBRARIES PPOKit::Schema PPOKit::Evaluation PPOKit::Core PPOKit::Engine
    DEFINITIONS
        PPOKIT_CORRIDOR_TASK="${PPOKIT_TEST_FIXTURES}/corridor/task.json"
        PPOKIT_CORRIDOR_BLOCKS="${PPOKIT_TEST_FIXTURES}/corridor/graph_blocks.json"
        PPOKIT_CORRIDOR_SMOKE_SUITE="${PPOKIT_TEST_FIXTURES}/corridor/eval/smoke.json"
        PPOKIT_SWITCH_TASK="${PPOKIT_TEST_FIXTURES}/switch/task.json"
        PPOKIT_SWITCH_GRAPH="${PPOKIT_TEST_FIXTURES}/switch/graph.json"
        PPOKIT_SWITCH_SHARED_GRAPH="${PPOKIT_TEST_FIXTURES}/switch/shared_graph.json"
        PPOKIT_BLUE_TASK="${PPOKIT_TEST_FIXTURES}/blue_patrol/task.json"
        PPOKIT_BLUE_ATTENTION_GRAPH="${PPOKIT_TEST_FIXTURES}/blue_attention/graph.json")

# No environment or training campaign: two scalar graph configurations and one KL rejection each.
ppokit_add_test(PPOKitGraphKlGuardTests
    SOURCES graph_kl_guard_tests.cpp
    LIBRARIES PPOKit::Core PPOKit::Artifacts Threads::Threads PPOKit::Engine)

# Networks with a memory (gru block): states, sequences, checkpoints and inference.
ppokit_add_test(PPOKitGraphMemoryTests
    SOURCES graph_memory_tests.cpp
    LIBRARIES PPOKit::Schema PPOKit::Core PPOKit::Engine
    DEFINITIONS
        PPOKIT_SWITCH_TASK="${PPOKIT_TEST_FIXTURES}/switch/task.json"
        PPOKIT_TEAM_LINE_GRAPH_PROJECT="${PPOKIT_TEST_FIXTURES}/team_line_graph")

# The same tests with an lstm block as the memory: learners, checkpoints and policy do not know which it is.
ppokit_add_test(PPOKitGraphMemoryLstmTests
    SOURCES graph_memory_tests.cpp
    LIBRARIES PPOKit::Schema PPOKit::Core PPOKit::Engine
    DEFINITIONS
        PPOKIT_MEMORY_BLOCK="lstm"
        PPOKIT_SWITCH_TASK="${PPOKIT_TEST_FIXTURES}/switch/task.json"
        PPOKIT_TEAM_LINE_GRAPH_PROJECT="${PPOKIT_TEST_FIXTURES}/team_line_graph")

# Rollouts shared between a learner and collectors on several threads: the learner is the one that plays alone.
ppokit_add_test(PPOKitCollectionTests
    SOURCES collection_tests.cpp
    LIBRARIES
        PPOKit::Schema PPOKit::Core PPOKit::Training nlohmann_json::nlohmann_json Threads::Threads PPOKit::Engine
    DEFINITIONS PPOKIT_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
    UTF8_PATHS)

# The same through the shared network library.
ppokit_add_test(PPOKitCollectionLibraryTests
    SOURCES collection_library_tests.cpp
    LIBRARIES PPOKit::Network PPOKit::Schema PPOKit::Core Threads::Threads PPOKit::Engine
    DEFINITIONS PPOKIT_SHARED_GRAPH_NETWORK="$<TARGET_FILE:ppokit_graph_network>"
    DEPENDS ppokit_graph_network
    UTF8_PATHS)

# The team learner of the shared graph backend on a declarative team project.
ppokit_add_test(PPOKitTeamGraphLearnerTests
    SOURCES team_graph_learner_tests.cpp
    LIBRARIES PPOKit::Network PPOKit::Core PPOKit::Schema PPOKit::Training nlohmann_json::nlohmann_json PPOKit::Engine
    DEFINITIONS
        PPOKIT_SHARED_GRAPH_NETWORK="$<TARGET_FILE:ppokit_graph_network>"
        PPOKIT_TEAM_GRAPH_PROJECT="${PPOKIT_TEST_FIXTURES}/team_graph"
    DEPENDS ppokit_graph_network)

ppokit_add_test(PPOKitTeamDiagnosticsTests
    SOURCES team_diagnostics_tests.cpp
    LIBRARIES nlohmann_json::nlohmann_json PPOKit::Engine
    DEFINITIONS PPOKIT_TEAM_GRAPH_PROJECT="${PPOKIT_TEST_FIXTURES}/team_graph")
