# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# The pong game (a categorical action) with a world, for the same reason. The tests give the
# project the world of PONG_TEST_WORLD (the observation), so they start from the game's
# files without its own observers, which read the game's own world (ball, paddle, score).
set(_pong_plain "${CMAKE_CURRENT_BINARY_DIR}/pong_without_observers")
file(READ "${PPOKIT_TEST_PONG}/network.json" _pong_network)
string(JSON _pong_network REMOVE "${_pong_network}" observers)
string(JSON _pong_network REMOVE "${_pong_network}" components)
file(WRITE "${_pong_plain}/network.json" "${_pong_network}\n")
configure_file("${PPOKIT_TEST_PONG}/task.json" "${_pong_plain}/task.json" COPYONLY)
configure_file("${PPOKIT_TEST_PONG}/training.json" "${_pong_plain}/training.json" COPYONLY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${PPOKIT_TEST_PONG}/network.json")

# PPOKit::Editor: the refusals of ppokit-run are read as the Studio reads them (editor/program_failure.hpp).
ppokit_add_test(PPOKitRunTests
    SOURCES ppokit_run_tests.cpp command_line.cpp curriculum.cpp dynamic_range.cpp environments.cpp inspection.cpp run_state.cpp
        searches.cpp signals.cpp support.cpp
    LIBRARIES PPOKit::Live PPOKit::Editor nlohmann_json::nlohmann_json
    DEFINITIONS
        PPOKIT_RUN="$<TARGET_FILE:ppokit-run>"
        PPOKIT_ARTIFACT="$<TARGET_FILE:ppokit-artifact>"
        PPOKIT_TEAM_LINE_TASK="${PPOKIT_TEST_FIXTURES}/tasks/team_line_task.json"
        PPOKIT_REACH_DIR="${PPOKIT_TEST_REACH_DIR}"
        PPOKIT_REACH_ENVIRONMENT="$<TARGET_FILE:reach_test_environment>"
        PPOKIT_REACH_SERIAL_ENVIRONMENT="$<TARGET_FILE:reach_serial_environment>"
        PPOKIT_REACH_WIDE_ENVIRONMENT="$<TARGET_FILE:reach_wide_environment>"
        PPOKIT_REACH_NETWORK="$<TARGET_FILE:ppokit_graph_network>"
        PPOKIT_RECORDING_NETWORK="$<TARGET_FILE:recording_network>"
        PPOKIT_RECORDING_BATCH_NETWORK="$<TARGET_FILE:recording_batch_network>"
        PPOKIT_TEAM_LINE_ENVIRONMENT="$<TARGET_FILE:team_line_environment>"
        PPOKIT_TEAM_LINE_NETWORK="$<TARGET_FILE:team_line_network>"
        PPOKIT_TEAM_LINE_GRAPH_PROJECT="${PPOKIT_TEST_FIXTURES}/team_line_graph"
        PPOKIT_TEAM_LINE_GRAPH_ENVIRONMENT="$<TARGET_FILE:team_line_graph_environment>"
        PPOKIT_TEAM_LINE_WORLD_ENVIRONMENT="$<TARGET_FILE:team_line_world_environment>"
        PPOKIT_TEAM_LINE_NATIVE_WORLD_ENVIRONMENT="$<TARGET_FILE:team_line_native_world_environment>"
        PPOKIT_DYNAMIC_RANGE_PROJECT="${PPOKIT_TEST_FIXTURES}/dynamic_range"
        PPOKIT_SPEED_RANGE_ENVIRONMENT="$<TARGET_FILE:speed_range_environment>"
        PPOKIT_TEAM_RANGE_ENVIRONMENT="$<TARGET_FILE:team_range_environment>"
        PPOKIT_PONG_DIR="${_pong_plain}"
        PPOKIT_PONG_WORLD_ENVIRONMENT="$<TARGET_FILE:pong_world_test_environment>"
        PPOKIT_TEST_COMPONENTS="$<TARGET_FILE:ppokit_test_components>"
        PPOKIT_TEST_VIEW="$<TARGET_FILE:ppokit_test_view>"
    DEPENDS
        ppokit-run ppokit-artifact reach_test_environment reach_serial_environment reach_wide_environment
        ppokit_graph_network ppokit_test_components ppokit_test_view team_line_environment team_line_graph_environment
        team_line_network team_line_world_environment team_line_native_world_environment pong_world_test_environment
        recording_network recording_batch_network speed_range_environment
        team_range_environment)
