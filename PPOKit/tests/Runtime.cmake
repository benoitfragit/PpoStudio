# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
add_executable(PPOKitTeamRolloutTests runtime/team_rollout_tests.cpp)
target_link_libraries(PPOKitTeamRolloutTests PRIVATE PPOKit::Core)
add_test(NAME PPOKitTeamRolloutTests COMMAND PPOKitTeamRolloutTests)

add_executable(PPOKitHostedTrainerTests runtime/hosted_trainer_tests.cpp)
target_link_libraries(PPOKitHostedTrainerTests PRIVATE PPOKit::Schema PPOKit::Core)
target_compile_definitions(PPOKitHostedTrainerTests PRIVATE
    PPOKIT_TEAM_REACH_TASK="${_fixtures}/team_reach/task.json"
    PPOKIT_TEAM_REACH_GRAPH="${_fixtures}/team_reach/graph.json")
add_test(NAME PPOKitHostedTrainerTests COMMAND PPOKitHostedTrainerTests)

add_executable(PPOKitRuntimeTests runtime/runtime_tests.cpp)
target_link_libraries(PPOKitRuntimeTests PRIVATE PPOKit::Core)
add_test(NAME PPOKitRuntimeTests COMMAND PPOKitRuntimeTests)

add_executable(PPOKitStepPoolTests runtime/step_pool_tests.cpp)
target_link_libraries(PPOKitStepPoolTests PRIVATE PPOKit::Training)
add_test(NAME PPOKitStepPoolTests COMMAND PPOKitStepPoolTests)

add_executable(PPOKitCurriculumTests runtime/curriculum_tests.cpp)
target_link_libraries(PPOKitCurriculumTests PRIVATE PPOKit::Training)
target_compile_definitions(PPOKitCurriculumTests PRIVATE
    PPOKIT_SAMPLE_TASK="${_fixtures}/tasks/sample_task.json")
ppokit_generate_task_layout(TARGET PPOKitCurriculumTests
    TASK "${_fixtures}/tasks/sample_task.json" HEADER sample_task_layout.hpp)
add_test(NAME PPOKitCurriculumTests COMMAND PPOKitCurriculumTests)

add_executable(PPOKitPublicationTests runtime/publication_tests.cpp)
target_link_libraries(PPOKitPublicationTests PRIVATE PPOKit::Training Threads::Threads)
add_test(NAME PPOKitPublicationTests COMMAND PPOKitPublicationTests)

add_executable(PPOKitHistoryTests runtime/history_tests.cpp)
target_link_libraries(PPOKitHistoryTests PRIVATE PPOKit::Training nlohmann_json::nlohmann_json)
add_test(NAME PPOKitHistoryTests COMMAND PPOKitHistoryTests)

add_executable(PPOKitRunLogTests runtime/run_log_tests.cpp)
target_link_libraries(PPOKitRunLogTests PRIVATE PPOKit::Training)
add_test(NAME PPOKitRunLogTests COMMAND PPOKitRunLogTests)

# Optional stabilizations: normalizations, schedules, value clipping, in PPO and MAPPO.
add_executable(PPOKitStabilizationTests runtime/stabilization_tests.cpp)
target_link_libraries(PPOKitStabilizationTests PRIVATE PPOKit::Schema PPOKit::Core PPOKit::Editor
    nlohmann_json::nlohmann_json)
target_compile_definitions(PPOKitStabilizationTests PRIVATE
    PPOKIT_CORRIDOR_TASK="${_fixtures}/corridor/task.json"
    PPOKIT_CORRIDOR_BLOCKS="${_fixtures}/corridor/graph_blocks.json"
    PPOKIT_TEAM_GRAPH_PROJECT="${_fixtures}/team_graph")
add_test(NAME PPOKitStabilizationTests COMMAND PPOKitStabilizationTests)

add_executable(PPOKitRandomStateTests runtime/random_state_tests.cpp)
target_link_libraries(PPOKitRandomStateTests PRIVATE PPOKit::Core)
add_test(NAME PPOKitRandomStateTests COMMAND PPOKitRandomStateTests)

add_executable(PPOKitProbesTests runtime/probes_tests.cpp)
target_link_libraries(PPOKitProbesTests PRIVATE PPOKit::Editor)
target_compile_definitions(PPOKitProbesTests PRIVATE
    PPOKIT_CORRIDOR_TASK="${_fixtures}/corridor/task.json"
    PPOKIT_CORRIDOR_BLOCKS="${_fixtures}/corridor/graph_blocks.json")
add_test(NAME PPOKitProbesTests COMMAND PPOKitProbesTests)

add_executable(PPOKitSessionControlTests live/session_control_tests.cpp)
target_link_libraries(PPOKitSessionControlTests PRIVATE PPOKit::Live)
add_test(NAME PPOKitSessionControlTests COMMAND PPOKitSessionControlTests)

add_executable(PPOKitHostAgentTests host/agent_tests.cpp)
target_link_libraries(PPOKitHostAgentTests PRIVATE PPOKit::Host PPOKit::Live PPOKit::Schema PPOKit::Training)
if (WIN32)
    # The agent is in ppokit_graph_network.dll.
    add_custom_command(TARGET PPOKitHostAgentTests POST_BUILD COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        $<TARGET_RUNTIME_DLLS:PPOKitHostAgentTests> $<TARGET_FILE_DIR:PPOKitHostAgentTests> COMMAND_EXPAND_LISTS)
endif()
add_test(NAME PPOKitHostAgentTests COMMAND PPOKitHostAgentTests)
