# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# ppokit_add_test_environment(<name> TASK <task.json> SOURCES <file>... [HEADER <layout.hpp>] [DEFINITIONS <definition>...]
#                             [REACH] [JSON])
#     An environment DLL for the tests. REACH: it plays the game that ppokit-new wrote. JSON: it reads JSON.
function(ppokit_add_test_environment name)
    cmake_parse_arguments(PARSE_ARGV 1 ARG "REACH;JSON" "TASK;HEADER" "SOURCES;DEFINITIONS")
    add_library(${name} SHARED ${ARG_SOURCES})
    target_link_libraries(${name} PRIVATE PPOKit::Core)
    target_compile_definitions(${name} PRIVATE ${ARG_DEFINITIONS})
    if (ARG_JSON)
        target_link_libraries(${name} PRIVATE nlohmann_json::nlohmann_json)
    endif()
    if (ARG_REACH)
        add_dependencies(${name} generate_reach)
        target_include_directories(${name} PRIVATE "${PPOKIT_TEST_REACH_DIR}")
        set(ARG_TASK "${PPOKIT_TEST_REACH_TASK}")
        set(ARG_HEADER reach_layout.hpp)
    endif()
    set(header)
    if (ARG_HEADER)
        set(header HEADER "${ARG_HEADER}")
    endif()
    ppokit_bind_task_contract(TARGET ${name} TASK "${ARG_TASK}" ${header})
    ppostudio_plugin(${name})
endfunction()

# ppokit-run on the reach environment DLL and network DLL, with an observer.
ppokit_add_test_environment(reach_test_environment REACH SOURCES reach_environment.cpp)
# The same environment without the declaration of parallel instances: its environments take turns.
ppokit_add_test_environment(reach_serial_environment REACH
    SOURCES reach_environment.cpp DEFINITIONS PPOKIT_TEST_SERIAL_INSTANCES=1)
# And one that lets the settings of its simulation be changed from the Studio.
ppokit_add_test_environment(reach_scenario_environment REACH JSON SOURCES reach_environment.cpp scenario_editor.cpp)
# And with a world too large for a frame of the live view.
ppokit_add_test_environment(reach_wide_environment REACH
    SOURCES reach_environment.cpp DEFINITIONS PPOKIT_TEST_WIDE_WORLD=1)

# A game that refuses to be played wrongly, for `ppokit-run rewards --probe`.
ppokit_add_test_environment(strict_game_environment
    SOURCES strict_game_environment.cpp TASK "${PPOKIT_TEST_FIXTURES}/tasks/strict_game_task.json")
# The check runs against real DLL calls, including a game that exits in Step.
ppokit_add_test_environment(check_game_environment
    SOURCES check_game_environment.cpp TASK "${PPOKIT_TEST_FIXTURES}/tasks/check_game_task.json")

# A team environment (three agent rows, two agents present) for ppokit-run's team loop.
set(_team_line "${PPOKIT_TEST_FIXTURES}/tasks/team_line_task.json")
set(_team_line_graph "${PPOKIT_TEST_FIXTURES}/team_line_graph/task.json")
ppokit_add_test_environment(team_line_environment JSON SOURCES team_line_environment.cpp TASK "${_team_line}")
# The same team with a centralized critic input: the task of the PPOKit graph networks (MAPPO).
ppokit_add_test_environment(team_line_graph_environment JSON
    SOURCES team_line_environment.cpp TASK "${_team_line_graph}")
# The same team with a world (each agent's position): a team's evaluation that can be replayed.
ppokit_add_test_environment(team_line_world_environment JSON
    SOURCES team_line_environment.cpp TASK "${_team_line_graph}" DEFINITIONS PPOKIT_TEST_TEAM_WORLD=1)
# And the team of the native test network with that world: a replay whose networks have no X-ray.
ppokit_add_test_environment(team_line_native_world_environment JSON
    SOURCES team_line_environment.cpp TASK "${_team_line}" DEFINITIONS PPOKIT_TEST_TEAM_WORLD=1)
# An aircraft whose speed limits move during the episode, for the dynamic range block.
ppokit_add_test_environment(speed_range_environment
    SOURCES speed_range_environment.cpp TASK "${PPOKIT_TEST_FIXTURES}/dynamic_range/task.json")
# The team on a line, each agent between two limits that move.
ppokit_add_test_environment(team_range_environment JSON
    SOURCES team_line_environment.cpp TASK "${PPOKIT_TEST_FIXTURES}/dynamic_range/team_task.json"
    DEFINITIONS PPOKIT_TEST_TEAM_LIMITS=1)
