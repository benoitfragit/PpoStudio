# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# A team's network DLL (three agents) for the team API and ppokit-run's team loop.
add_library(team_line_network SHARED team_line_network.cpp)
target_link_libraries(team_line_network PRIVATE PPOKit::Core)
ppokit_bind_task_contract(TARGET team_line_network TASK "${PPOKIT_TEST_FIXTURES}/tasks/team_line_task.json")
ppostudio_plugin(team_line_network)

# Reach networks that write down the learner calls of ppokit-run: a library without the
# optional batch functions (as written before them), and one with them.
add_library(recording_network SHARED recording_network.cpp)
add_library(recording_batch_network SHARED recording_network.cpp)
target_compile_definitions(recording_batch_network PRIVATE PPOKIT_TEST_BATCH_FUNCTIONS=1)
foreach (network recording_network recording_batch_network)
    target_link_libraries(${network} PRIVATE PPOKit::Core)
    ppokit_bind_task_contract(TARGET ${network} TASK "${PPOKIT_TEST_REACH_TASK}")
    ppostudio_plugin(${network})
endforeach()
