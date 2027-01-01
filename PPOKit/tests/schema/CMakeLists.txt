# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
ppokit_add_test(PPOKitTaskSchemaTests
    SOURCES task_schema_tests.cpp
    LIBRARIES PPOKit::Schema PPOKit::Engine
    DEFINITIONS PPOKIT_SAMPLE_TASK="${PPOKIT_TEST_FIXTURES}/tasks/sample_task.json")
ppokit_generate_task_layout(TARGET PPOKitTaskSchemaTests
    TASK "${PPOKIT_TEST_FIXTURES}/tasks/sample_task.json" HEADER sample_task_layout.hpp)

ppokit_add_test(PPOKitEvaluationTests
    SOURCES evaluation_tests.cpp
    LIBRARIES PPOKit::Evaluation PPOKit::Core PPOKit::Engine)

ppokit_add_test(PPOKitProjectTests SOURCES project_tests.cpp LIBRARIES PPOKit::Schema PPOKit::Scaffold)

ppokit_add_test(PPOKitNetworkSchemaTests SOURCES network_schema_tests.cpp LIBRARIES PPOKit::Schema PPOKit::Engine)

# Block graphs are checked against the real example tasks they must cover.
ppokit_add_test(PPOKitBlockGraphSchemaTests
    SOURCES block_graph_schema_tests.cpp
    LIBRARIES PPOKit::Schema PPOKit::Engine
    DEFINITIONS
        PPOKIT_BLUE_TASK="${PPOKIT_TEST_FIXTURES}/blue_patrol/task.json"
        PPOKIT_FLIGHT_TASK="${PPOKIT_TEST_FIXTURES}/flight/task.json"
        PPOKIT_BLUE_ATTENTION_GRAPH="${PPOKIT_TEST_FIXTURES}/blue_attention/graph.json")
