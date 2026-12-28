# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Every source and build file names its licence in its first lines.
add_test(NAME PPOKitLicenseHeaders
    COMMAND "${CMAKE_COMMAND}" -DSOURCE_DIR=${PROJECT_SOURCE_DIR}
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CheckLicenseHeaders.cmake")

# Existing networks keep their identity and their numbers when blocks are added.
add_executable(PPOKitNetworkIdentityTests integration/network_identity_tests.cpp)
target_link_libraries(PPOKitNetworkIdentityTests PRIVATE PPOKit::Schema)
# "${_pong}/network.json" names its Visualiseur (the observer of its world): the test finds it in the build.
# The frozen fingerprints use repository-relative paths. Stage only their JSON
# inputs under the original names alongside the generated Reach project.
file(GLOB _fixture_json CONFIGURE_DEPENDS RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}"
    "fixtures/*/task.json" "fixtures/*/*graph*.json" "fixtures/*/network.json")
foreach(_file IN LISTS _fixture_json)
    configure_file("${_file}" "${_file}" COPYONLY)
endforeach()
foreach(_file task.json network.json)
    configure_file("${_pong}/${_file}" "${PROJECT_BINARY_DIR}/games/pong/${_file}" COPYONLY)
endforeach()
add_dependencies(PPOKitNetworkIdentityTests pong_visualiser generate_reach)
target_compile_definitions(PPOKitNetworkIdentityTests PRIVATE PPOKIT_SOURCE_DIR="${PROJECT_BINARY_DIR}"
    PPOKIT_PONG_VISUALISER="$<TARGET_FILE:pong_visualiser>")
add_test(NAME PPOKitNetworkIdentityTests COMMAND PPOKitNetworkIdentityTests)

add_executable(PPOKitComponentTests integration/component_tests.cpp)
target_link_libraries(PPOKitComponentTests PRIVATE PPOKit::Schema PPOKit::Core PPOKit::Training)
add_dependencies(PPOKitComponentTests ppokit_test_components ppokit_not_a_component)
target_compile_definitions(PPOKitComponentTests PRIVATE
    PPOKIT_TEST_COMPONENTS="$<TARGET_FILE:ppokit_test_components>"
    PPOKIT_TEST_COMPONENTS_NAME="ppokit_test_components"
    PPOKIT_NOT_A_COMPONENT="$<TARGET_FILE:ppokit_not_a_component>"
    PPOKIT_SAMPLE_TASK="${CMAKE_CURRENT_SOURCE_DIR}/fixtures/tasks/sample_task.json"
    PPOKIT_OBSERVER_TASK="${CMAKE_CURRENT_SOURCE_DIR}/fixtures/tasks/observer_task.json"
    PPOKIT_CORRIDOR_TASK="${CMAKE_CURRENT_SOURCE_DIR}/fixtures/corridor/task.json")
add_test(NAME PPOKitComponentTests COMMAND PPOKitComponentTests)

add_executable(PPOKitViewTests integration/view_tests.cpp)
target_link_libraries(PPOKitViewTests PRIVATE PPOKit::View)
add_dependencies(PPOKitViewTests ppokit_test_view)
target_compile_definitions(PPOKitViewTests PRIVATE PPOKIT_TEST_VIEW="$<TARGET_FILE:ppokit_test_view>")
add_test(NAME PPOKitViewTests COMMAND PPOKitViewTests)

add_executable(PPOKitNetworkLibraryTests integration/network_library_tests.cpp)
# The network tests recursively clone their input for destructive checks.
# Give them runtime data only, keeping generated C++ out of the scratch projects.
set(_reach_data "${CMAKE_CURRENT_BINARY_DIR}/reach_data")
add_custom_command(OUTPUT "${_reach_data}/task.json" "${_reach_data}/network.json" "${_reach_data}/training.json"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${_reach_data}"
    COMMAND "${CMAKE_COMMAND}" -E copy "${_ppokit_reach}/task.json" "${_ppokit_reach}/network.json"
        "${_ppokit_reach}/training.json" "${_reach_data}"
    DEPENDS generate_reach "${_ppokit_reach}/task.json" "${_ppokit_reach}/network.json" "${_ppokit_reach}/training.json"
    VERBATIM)
target_sources(PPOKitNetworkLibraryTests PRIVATE "${_reach_data}/task.json")
target_link_libraries(PPOKitNetworkLibraryTests PRIVATE PPOKit::Network PPOKit::Core PPOKit::Schema
    PPOKit::Training PPOKit::Live)
target_include_directories(PPOKitNetworkLibraryTests PRIVATE "${_ppokit_reach}")
ppokit_generate_task_layout(TARGET PPOKitNetworkLibraryTests TASK "${_reach_task}"
    HEADER reach_layout.hpp)

add_dependencies(PPOKitNetworkLibraryTests reach_network ppokit_graph_network ppokit_not_a_component team_line_network)
target_compile_definitions(PPOKitNetworkLibraryTests PRIVATE PPOKIT_SHARED_GRAPH_NETWORK="$<TARGET_FILE:ppokit_graph_network>"
    PPOKIT_REACH_DIR="${_reach_data}"
    PPOKIT_TEAM_LINE_NETWORK="$<TARGET_FILE:team_line_network>"
    PPOKIT_REACH_NETWORK="$<TARGET_FILE:reach_network>"
    PPOKIT_NOT_A_NETWORK="$<TARGET_FILE:ppokit_not_a_component>"
    PPOKIT_SAMPLE_TASK="${CMAKE_CURRENT_SOURCE_DIR}/fixtures/tasks/sample_task.json")
add_test(NAME PPOKitNetworkLibraryTests COMMAND PPOKitNetworkLibraryTests)

add_executable(PPOKitRunTests integration/ppokit_run_tests.cpp)
# PPOKit::Editor: the refusals of ppokit-run are read as the Studio reads them (editor/program_failure.hpp).
target_link_libraries(PPOKitRunTests PRIVATE PPOKit::Live PPOKit::Editor nlohmann_json::nlohmann_json)
add_dependencies(PPOKitRunTests ppokit-run ppokit-artifact reach_test_environment reach_serial_environment ppokit_graph_network
    ppokit_test_components team_line_environment team_line_graph_environment team_line_network
    team_line_world_environment team_line_native_world_environment pong_world_test_environment
    recording_network recording_batch_network)
target_compile_definitions(PPOKitRunTests PRIVATE
    PPOKIT_RUN="$<TARGET_FILE:ppokit-run>"
    PPOKIT_ARTIFACT="$<TARGET_FILE:ppokit-artifact>"
    PPOKIT_TEAM_LINE_TASK="${CMAKE_CURRENT_SOURCE_DIR}/fixtures/tasks/team_line_task.json"
    PPOKIT_REACH_DIR="${_ppokit_reach}"
    PPOKIT_REACH_ENVIRONMENT="$<TARGET_FILE:reach_test_environment>"
    PPOKIT_REACH_SERIAL_ENVIRONMENT="$<TARGET_FILE:reach_serial_environment>"
    PPOKIT_REACH_NETWORK="$<TARGET_FILE:ppokit_graph_network>"
    PPOKIT_RECORDING_NETWORK="$<TARGET_FILE:recording_network>"
    PPOKIT_RECORDING_BATCH_NETWORK="$<TARGET_FILE:recording_batch_network>"
    PPOKIT_TEAM_LINE_ENVIRONMENT="$<TARGET_FILE:team_line_environment>"
    PPOKIT_TEAM_LINE_NETWORK="$<TARGET_FILE:team_line_network>"
    PPOKIT_TEAM_LINE_GRAPH_PROJECT="${CMAKE_CURRENT_SOURCE_DIR}/fixtures/team_line_graph"
    PPOKIT_TEAM_LINE_GRAPH_ENVIRONMENT="$<TARGET_FILE:team_line_graph_environment>"
    PPOKIT_TEAM_LINE_WORLD_ENVIRONMENT="$<TARGET_FILE:team_line_world_environment>"
    PPOKIT_TEAM_LINE_NATIVE_WORLD_ENVIRONMENT="$<TARGET_FILE:team_line_native_world_environment>"
    PPOKIT_PONG_DIR="${_ppokit_pong_plain}"
    PPOKIT_PONG_WORLD_ENVIRONMENT="$<TARGET_FILE:pong_world_test_environment>"
    PPOKIT_TEST_COMPONENTS="$<TARGET_FILE:ppokit_test_components>")
add_test(NAME PPOKitRunTests COMMAND PPOKitRunTests)

add_executable(PPOKitRewardProbeTests integration/reward_probe_tests.cpp)
ppokit_use_utf8_paths(PPOKitRewardProbeTests)
target_link_libraries(PPOKitRewardProbeTests PRIVATE PPOKit::Editor)
add_dependencies(PPOKitRewardProbeTests ppokit-run strict_game_environment)
target_compile_definitions(PPOKitRewardProbeTests PRIVATE
    PPOKIT_RUN="$<TARGET_FILE:ppokit-run>"
    PPOKIT_STRICT_GAME_TASK="${CMAKE_CURRENT_SOURCE_DIR}/fixtures/tasks/strict_game_task.json"
    PPOKIT_STRICT_GAME_ENVIRONMENT="$<TARGET_FILE:strict_game_environment>")
add_test(NAME PPOKitRewardProbeTests COMMAND PPOKitRewardProbeTests)

# --- The signals of a game, from its class to the row a computation reads ----------------
add_executable(PPOKitSignalsTests integration/signals_tests.cpp)
target_link_libraries(PPOKitSignalsTests PRIVATE ppokit_engine PPOKit::Network)
add_dependencies(PPOKitSignalsTests signal_game_environment plain_c_environment partial_signals_environment reach_test_environment)
target_compile_definitions(PPOKitSignalsTests PRIVATE
    PPOKIT_SIGNAL_GAME="$<TARGET_FILE:signal_game_environment>"
    PPOKIT_PLAIN_C_GAME="$<TARGET_FILE:plain_c_environment>"
    PPOKIT_PARTIAL_SIGNALS_GAME="$<TARGET_FILE:partial_signals_environment>"
    PPOKIT_REACH_ENVIRONMENT="$<TARGET_FILE:reach_test_environment>")
add_test(NAME PPOKitSignalsTests COMMAND PPOKitSignalsTests)

# The signals and the block values recorded beside an X-ray are those the training used.
add_executable(PPOKitValueTraceTests integration/value_trace_tests.cpp)
target_link_libraries(PPOKitValueTraceTests PRIVATE PPOKit::XrayProbe ppokit_computed_environment)
add_dependencies(PPOKitValueTraceTests beacon_environment)
target_compile_definitions(PPOKitValueTraceTests PRIVATE
    PPOKIT_COMPUTED_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/fixtures/computed"
    PPOKIT_BEACON_GAME="$<TARGET_FILE:beacon_environment>")
add_test(NAME PPOKitValueTraceTests COMMAND PPOKitValueTraceTests)

# --- A project whose observation is computed: the same rows, the same weights --------------
add_executable(PPOKitComputedProjectTests integration/computed_project_tests.cpp)
ppokit_use_utf8_paths(PPOKitComputedProjectTests)
target_link_libraries(PPOKitComputedProjectTests PRIVATE ppokit_computed_environment nlohmann_json::nlohmann_json)
add_dependencies(PPOKitComputedProjectTests ppokit-run ppokit-artifact ppokit_graph_network beacon_environment quiet_beacon_environment plain_c_environment)
target_compile_definitions(PPOKitComputedProjectTests PRIVATE
    PPOKIT_ARTIFACT="$<TARGET_FILE:ppokit-artifact>"
    PPOKIT_RUN="$<TARGET_FILE:ppokit-run>"
    PPOKIT_GRAPH_NETWORK="$<TARGET_FILE:ppokit_graph_network>"
    PPOKIT_BEACON_GAME="$<TARGET_FILE:beacon_environment>"
    PPOKIT_QUIET_BEACON_GAME="$<TARGET_FILE:quiet_beacon_environment>"
    PPOKIT_PLAIN_C_GAME="$<TARGET_FILE:plain_c_environment>"
    PPOKIT_COMPUTED_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/fixtures/computed")
add_test(NAME PPOKitComputedProjectTests COMMAND PPOKitComputedProjectTests)

# --- The same for a team; --time says what a step costs ------------------------------------
add_executable(PPOKitComputedTeamTests integration/computed_team_tests.cpp)
ppokit_use_utf8_paths(PPOKitComputedTeamTests)
target_link_libraries(PPOKitComputedTeamTests PRIVATE ppokit_computed_environment nlohmann_json::nlohmann_json)
add_dependencies(PPOKitComputedTeamTests ppokit-run ppokit_graph_network shoal_environment quiet_shoal_environment)
target_compile_definitions(PPOKitComputedTeamTests PRIVATE
    PPOKIT_RUN="$<TARGET_FILE:ppokit-run>"
    PPOKIT_GRAPH_NETWORK="$<TARGET_FILE:ppokit_graph_network>"
    PPOKIT_SHOAL_GAME="$<TARGET_FILE:shoal_environment>"
    PPOKIT_QUIET_SHOAL_GAME="$<TARGET_FILE:quiet_shoal_environment>"
    PPOKIT_COMPUTED_TEAM_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/fixtures/computed_team")
add_test(NAME PPOKitComputedTeamTests COMMAND PPOKitComputedTeamTests)

# --- Games written in Python: their test needs a Python with numpy, as those games do ----
find_package(Python3 QUIET COMPONENTS Interpreter)
if (Python3_FOUND)
    execute_process(COMMAND "${Python3_EXECUTABLE}" -c "import numpy" RESULT_VARIABLE _no_numpy OUTPUT_QUIET ERROR_QUIET)
endif()
if (Python3_FOUND AND _no_numpy EQUAL 0)
    add_test(NAME PPOKitPythonGames
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/python_games.py"
            --run "$<TARGET_FILE:ppokit-run>" --network "$<TARGET_FILE:ppokit_graph_network>")
else()
    message(WARNING "PPOKitPythonGames is not tested: no Python 3 with numpy (choose one with -DPython3_EXECUTABLE=...)")
endif()

# --- Projects that can be watched: world, environment, observer and view agree -----------
# ppokit_add_watchable_test(<name> <project folder> <environment target> <Visualiseur target>)
function(ppokit_add_watchable_test name project environment visualiser)
    add_dependencies(PPOKitWatchableTests ${environment} ${visualiser})
    add_test(NAME PPOKitWatchable_${name}
        COMMAND PPOKitWatchableTests "${project}" "$<TARGET_FILE:${environment}>" "$<TARGET_FILE:${visualiser}>")
endfunction()
add_executable(PPOKitWatchableTests integration/watchable_project_tests.cpp)
target_link_libraries(PPOKitWatchableTests PRIVATE PPOKit::Network PPOKit::Schema PPOKit::View PPOKit::Core)
if (PPOSTUDIO_BUILD_GAMES)
    ppokit_add_watchable_test(pong "${_pong}" pong_environment pong_visualiser)
endif()
foreach(_name pong_template team memory)
    ppokit_add_watchable_test(scaffold_${_name} "${CMAKE_CURRENT_BINARY_DIR}/scaffold/${_name}"
        ${_name}_environment ${_name}_visualiser)
endforeach()
