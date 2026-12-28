# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Component DLLs built with the SDK, loaded by the component tests.
add_library(ppokit_test_components MODULE support/components/test_components.cpp)
target_link_libraries(ppokit_test_components PRIVATE PPOKit::ComponentSdk)
add_library(ppokit_not_a_component MODULE support/components/not_a_component.cpp)
target_link_libraries(ppokit_not_a_component PRIVATE PPOKit::ComponentSdk)

# A Visualiseur DLL (observer + view) and the viewer session, without a window.
add_library(ppokit_test_view MODULE support/components/test_view.cpp)
target_link_libraries(ppokit_test_view PRIVATE PPOKit::ComponentSdk PPOKit::Live)

# The graph backend built for one task, as a project could before ppokit_graph_network served them all.
function(ppokit_add_network_library)
    cmake_parse_arguments(PARSE_ARGV 0 ARG "" "TARGET;TASK" "")
    if (NOT ARG_TARGET OR NOT ARG_TASK)
        message(FATAL_ERROR "ppokit_add_network_library: TARGET and TASK are required")
    endif()
    set(backend "${PROJECT_SOURCE_DIR}/PPOKit/src/network/graph_network_library.cpp")
    add_library(${ARG_TARGET} SHARED "${backend}")
    ppokit_bind_task_contract(TARGET ${ARG_TARGET} TASK "${ARG_TASK}")
    target_compile_definitions(${ARG_TARGET} PRIVATE PPOKIT_PROGRAM_REGISTRY="${CMAKE_BINARY_DIR}/ppokit_programs_$<CONFIG>.txt")
    target_link_libraries(${ARG_TARGET} PRIVATE ppokit_engine PPOKit::Core PPOKit::Schema PPOKit::Training Threads::Threads)
    # Only the C API is exported; "lib" is not prepended, so the file is named like the target.
    set_target_properties(${ARG_TARGET} PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON PREFIX "")
    ppokit_register_program(${ARG_TARGET})
endfunction()
# The reach project's network DLL against the in-process learner.
ppokit_add_network_library(TARGET reach_network TASK "${_reach_task}")

# A team's network DLL (three agents) for the team API and ppokit-run's team loop.
add_library(team_line_network SHARED support/networks/team_line_network.cpp)
target_link_libraries(team_line_network PRIVATE PPOKit::Core)
ppokit_bind_task_contract(TARGET team_line_network TASK fixtures/tasks/team_line_task.json)
set_target_properties(team_line_network PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")

# Reach networks that write down the learner calls of ppokit-run: a library without the
# optional batch functions (as written before them), and one with them.
add_library(recording_network SHARED support/networks/recording_network.cpp)
add_library(recording_batch_network SHARED support/networks/recording_network.cpp)
target_compile_definitions(recording_batch_network PRIVATE PPOKIT_TEST_BATCH_FUNCTIONS=1)
foreach(_recording recording_network recording_batch_network)
    target_link_libraries(${_recording} PRIVATE PPOKit::Core)
    ppokit_bind_task_contract(TARGET ${_recording} TASK "${_reach_task}")
    set_target_properties(${_recording} PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
endforeach()

# ppokit-run on the reach environment DLL and network DLL, with an observer.
add_library(reach_test_environment SHARED support/environments/reach_environment.cpp)
add_dependencies(reach_test_environment generate_reach)
target_include_directories(reach_test_environment PRIVATE "${_ppokit_reach}")
target_link_libraries(reach_test_environment PRIVATE PPOKit::Core)
ppokit_bind_task_contract(TARGET reach_test_environment TASK "${_reach_task}" HEADER reach_layout.hpp)
set_target_properties(reach_test_environment PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
# The same environment without the declaration of parallel instances: its environments take turns.
add_library(reach_serial_environment SHARED support/environments/reach_environment.cpp)
add_dependencies(reach_serial_environment generate_reach)
target_include_directories(reach_serial_environment PRIVATE "${_ppokit_reach}")
target_link_libraries(reach_serial_environment PRIVATE PPOKit::Core)
target_compile_definitions(reach_serial_environment PRIVATE PPOKIT_TEST_SERIAL_INSTANCES=1)
ppokit_bind_task_contract(TARGET reach_serial_environment TASK "${_reach_task}" HEADER reach_layout.hpp)
set_target_properties(reach_serial_environment PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
# A game that refuses to be played wrongly, for `ppokit-run rewards --probe`.
add_library(strict_game_environment SHARED support/environments/strict_game_environment.cpp)
target_link_libraries(strict_game_environment PRIVATE PPOKit::Core)
ppokit_bind_task_contract(TARGET strict_game_environment TASK fixtures/tasks/strict_game_task.json)
set_target_properties(strict_game_environment PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
# A game that describes signals; a library written without the SDK, which has none; and one with a part of the functions.
add_library(signal_game_environment SHARED support/environments/signal_game_environment.cpp)
add_library(plain_c_environment SHARED support/environments/plain_c_environment.cpp)
add_library(partial_signals_environment SHARED support/environments/plain_c_environment.cpp)
target_compile_definitions(partial_signals_environment PRIVATE PPOKIT_TEST_PARTIAL_SIGNALS=1)
foreach(_game signal_game_environment plain_c_environment partial_signals_environment)
    target_link_libraries(${_game} PRIVATE PPOKit::Core)
    set_target_properties(${_game} PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
endforeach()
# A game whose observation tests/fixtures/computed/compute.json computes again from its signals.
add_library(beacon_environment SHARED support/environments/beacon_environment.cpp)
target_link_libraries(beacon_environment PRIVATE PPOKit::Core)
ppokit_bind_task_contract(TARGET beacon_environment TASK fixtures/computed/task.json)
set_target_properties(beacon_environment PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
# The same game, which leaves the whole observation to compute.json.
add_library(quiet_beacon_environment SHARED support/environments/beacon_environment.cpp)
target_link_libraries(quiet_beacon_environment PRIVATE PPOKit::Core)
target_compile_definitions(quiet_beacon_environment PRIVATE PPOKIT_BEACON_QUIET)
ppokit_bind_task_contract(TARGET quiet_beacon_environment TASK fixtures/computed/quiet/task.json)
set_target_properties(quiet_beacon_environment PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
# A team whose observation and rewards tests/fixtures/computed_team/compute.json makes again; and the same, which writes neither.
foreach(_quiet "" quiet_)
    set(_shoal "${_quiet}shoal_environment")
    add_library(${_shoal} SHARED support/environments/shoal_environment.cpp)
    target_link_libraries(${_shoal} PRIVATE PPOKit::Core)
    set_target_properties(${_shoal} PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
endforeach()
ppokit_bind_task_contract(TARGET shoal_environment TASK fixtures/computed_team/task.json)
target_compile_definitions(quiet_shoal_environment PRIVATE PPOKIT_SHOAL_QUIET)
ppokit_bind_task_contract(TARGET quiet_shoal_environment TASK fixtures/computed_team/quiet/task.json)
# A team environment (three agent rows, two agents present) for ppokit-run's team loop.
add_library(team_line_environment SHARED support/environments/team_line_environment.cpp)
target_link_libraries(team_line_environment PRIVATE PPOKit::Core nlohmann_json::nlohmann_json)
ppokit_bind_task_contract(TARGET team_line_environment TASK fixtures/tasks/team_line_task.json)
set_target_properties(team_line_environment PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
# The same team with a centralized critic input: the task of the PPOKit graph networks (MAPPO).
add_library(team_line_graph_environment SHARED support/environments/team_line_environment.cpp)
target_link_libraries(team_line_graph_environment PRIVATE PPOKit::Core nlohmann_json::nlohmann_json)
ppokit_bind_task_contract(TARGET team_line_graph_environment TASK fixtures/team_line_graph/task.json)
set_target_properties(team_line_graph_environment PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
# The same team with a world (each agent's position): a team's evaluation that can be replayed.
add_library(team_line_world_environment SHARED support/environments/team_line_environment.cpp)
target_link_libraries(team_line_world_environment PRIVATE PPOKit::Core nlohmann_json::nlohmann_json)
target_compile_definitions(team_line_world_environment PRIVATE PPOKIT_TEST_TEAM_WORLD=1)
ppokit_bind_task_contract(TARGET team_line_world_environment TASK fixtures/team_line_graph/task.json)
set_target_properties(team_line_world_environment PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
# And the team of the native test network with that world: a replay whose networks have no X-ray.
add_library(team_line_native_world_environment SHARED support/environments/team_line_environment.cpp)
target_link_libraries(team_line_native_world_environment PRIVATE PPOKit::Core nlohmann_json::nlohmann_json)
target_compile_definitions(team_line_native_world_environment PRIVATE PPOKIT_TEST_TEAM_WORLD=1)
ppokit_bind_task_contract(TARGET team_line_native_world_environment TASK fixtures/tasks/team_line_task.json)
set_target_properties(team_line_native_world_environment PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
# The pong game (a categorical action) with a world, for the same reason. The tests give the
# project the world of PONG_TEST_WORLD (the observation), so they start from the game's
# files without its own observers, which read the game's own world (ball, paddle, score).
set(_ppokit_pong_plain "${CMAKE_CURRENT_BINARY_DIR}/pong_without_observers")
file(READ "${_pong}/network.json" _ppokit_pong_network)
string(JSON _ppokit_pong_network REMOVE "${_ppokit_pong_network}" observers)
string(JSON _ppokit_pong_network REMOVE "${_ppokit_pong_network}" components)
file(WRITE "${_ppokit_pong_plain}/network.json" "${_ppokit_pong_network}\n")
configure_file("${_pong}/task.json" "${_ppokit_pong_plain}/task.json" COPYONLY)
configure_file("${_pong}/training.json" "${_ppokit_pong_plain}/training.json" COPYONLY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_pong}/network.json")
if (NOT PPOSTUDIO_BUILD_GAMES)
    # The tests read "${_pong}/network.json", which names the game's Visualiseur.
    add_library(pong_visualiser MODULE "${_pong_src}/visualiser.cpp")
    target_link_libraries(pong_visualiser PRIVATE PPOKit::ComponentSdk PPOKit::Live)
    set_target_properties(pong_visualiser PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
endif()
add_library(pong_world_test_environment SHARED "${_pong_src}/environment.cpp")
target_link_libraries(pong_world_test_environment PRIVATE PPOKit::Core nlohmann_json::nlohmann_json)
target_compile_definitions(pong_world_test_environment PRIVATE PONG_TEST_WORLD=1)
ppokit_bind_task_contract(TARGET pong_world_test_environment TASK "${_pong}/task.json" HEADER pong_layout.hpp)
set_target_properties(pong_world_test_environment PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
