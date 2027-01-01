# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
ppokit_add_test(PPOKitAtomicFileTests SOURCES atomic_file_tests.cpp LIBRARIES PPOKit::Artifacts Threads::Threads)

ppokit_add_test(PPOKitArtifactTests
    SOURCES artifact_tests.cpp
    LIBRARIES PPOKit::Schema PPOKit::Core PPOKit::Engine
    DEFINITIONS
        PPOKIT_CORRIDOR_TASK="${PPOKIT_TEST_FIXTURES}/corridor/task.json"
        PPOKIT_CORRIDOR_BLOCKS="${PPOKIT_TEST_FIXTURES}/corridor/graph_blocks.json"
        PPOKIT_CORRIDOR_CHECKPOINT="${PPOKIT_TEST_FIXTURES}/corridor/training.ppokit")

# The command line tool on the committed checkpoint.
ppokit_add_command_test(PPOKitArtifactInspect
    COMMAND ppokit-artifact inspect "${PPOKIT_TEST_FIXTURES}/corridor/training.ppokit"
    PASS "training checkpoint")

ppokit_add_command_test(PPOKitArtifactCheck
    COMMAND ppokit-artifact check "${PPOKIT_TEST_FIXTURES}/corridor/training.ppokit"
        "${PPOKIT_TEST_FIXTURES}/corridor/task.json" "${PPOKIT_TEST_FIXTURES}/corridor/graph_blocks.json"
    PASS "fits task.json and graph_blocks.json")

ppokit_add_test(PPOKitBestStoreTests
    SOURCES best_store_tests.cpp
    LIBRARIES PPOKit::Evaluation PPOKit::Artifacts Threads::Threads)
