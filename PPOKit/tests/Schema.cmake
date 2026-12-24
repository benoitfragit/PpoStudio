# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
add_executable(PPOKitTaskSchemaTests schema/task_schema_tests.cpp)
target_link_libraries(PPOKitTaskSchemaTests PRIVATE PPOKit::Schema)
target_compile_definitions(PPOKitTaskSchemaTests PRIVATE
    PPOKIT_SAMPLE_TASK="${_fixtures}/tasks/sample_task.json")
ppokit_generate_task_layout(TARGET PPOKitTaskSchemaTests
    TASK "${_fixtures}/tasks/sample_task.json" HEADER sample_task_layout.hpp)
add_test(NAME PPOKitTaskSchemaTests COMMAND PPOKitTaskSchemaTests)

add_executable(PPOKitEvaluationTests schema/evaluation_tests.cpp)
target_link_libraries(PPOKitEvaluationTests PRIVATE PPOKit::Evaluation PPOKit::Core)
add_test(NAME PPOKitEvaluationTests COMMAND PPOKitEvaluationTests)

add_executable(PPOKitBestStoreTests artifacts/best_store_tests.cpp)
target_link_libraries(PPOKitBestStoreTests PRIVATE PPOKit::Evaluation PPOKit::Artifacts Threads::Threads)
add_test(NAME PPOKitBestStoreTests COMMAND PPOKitBestStoreTests)

add_executable(PPOKitProjectTests schema/project_tests.cpp)
target_link_libraries(PPOKitProjectTests PRIVATE PPOKit::Schema PPOKit::Scaffold)
add_test(NAME PPOKitProjectTests COMMAND PPOKitProjectTests)

add_executable(PPOKitNetworkSchemaTests schema/network_schema_tests.cpp)
target_link_libraries(PPOKitNetworkSchemaTests PRIVATE PPOKit::Schema)
add_test(NAME PPOKitNetworkSchemaTests COMMAND PPOKitNetworkSchemaTests)

# Block graphs are checked against the real example tasks they must cover.
add_executable(PPOKitBlockGraphSchemaTests schema/block_graph_schema_tests.cpp)
target_link_libraries(PPOKitBlockGraphSchemaTests PRIVATE PPOKit::Schema)
target_compile_definitions(PPOKitBlockGraphSchemaTests PRIVATE
    PPOKIT_BLUE_TASK="${_fixtures}/blue_patrol/task.json"
    PPOKIT_FLIGHT_TASK="${_fixtures}/flight/task.json"
    PPOKIT_BLUE_ATTENTION_GRAPH="${_fixtures}/blue_attention/graph.json")
add_test(NAME PPOKitBlockGraphSchemaTests COMMAND PPOKitBlockGraphSchemaTests)
