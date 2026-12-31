# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# A copy of the BluePatrol task and graph (tests/fixtures, taken from PPOTrial): a real team graph to edit.
set(_ppokit_blue "${PROJECT_SOURCE_DIR}/tests/fixtures/blue_patrol")
set(_ppokit_blue_task "${_ppokit_blue}/task.json")
# The view runs headless: ImGui and imnodes frames without a renderer.
add_executable(PPOKitStudioViewTests graph_editor_view_tests.cpp)
target_link_libraries(PPOKitStudioViewTests PRIVATE ppokit_studio_view)
target_compile_definitions(PPOKitStudioViewTests PRIVATE
    PPOKIT_BLUE_TASK="${_ppokit_blue_task}"
    PPOKIT_BLUE_GRAPH_BLOCKS="${_ppokit_blue}/graph_blocks.json"
    PPOKIT_CORRIDOR_TASK="${PROJECT_SOURCE_DIR}/tests/fixtures/corridor/task.json"
    PPOKIT_TEAM_GRAPH="${PROJECT_SOURCE_DIR}/tests/fixtures/team_graph"
    PPOKIT_TEST_COMPONENTS="$<TARGET_FILE:ppokit_test_components>")
add_dependencies(PPOKitStudioViewTests ppokit_test_components)
add_test(NAME PPOKitStudioViewTests COMMAND PPOKitStudioViewTests)
# The dashboard runs headless too, on a journal written like a live run.
add_executable(PPOKitStudioDashboardTests training_dashboard_view_tests.cpp)
target_link_libraries(PPOKitStudioDashboardTests PRIVATE ppokit_studio_view)
# A project whose task has a world to replay: only its files are read.
target_compile_definitions(PPOKitStudioDashboardTests PRIVATE PPOKIT_PONG_PROJECT="${PROJECT_SOURCE_DIR}/examples/pong/project")
add_test(NAME PPOKitStudioDashboardTests COMMAND PPOKitStudioDashboardTests)
# The PPO settings editor runs headless as well.
add_executable(PPOKitStudioSettingsTests train_settings_view_tests.cpp)
target_link_libraries(PPOKitStudioSettingsTests PRIVATE ppokit_studio_view)
add_test(NAME PPOKitStudioSettingsTests COMMAND PPOKitStudioSettingsTests)
# "Find good settings", the section of the Training page, headless on a scratch summary.
add_executable(PPOKitStudioTuneTests tune_panel_tests.cpp)
target_link_libraries(PPOKitStudioTuneTests PRIVATE ppokit_studio_view)
add_test(NAME PPOKitStudioTuneTests COMMAND PPOKitStudioTuneTests)
# SAC in the window: refusals, the action map and the repairs, on a copy of the cart example.
add_executable(PPOKitStudioSacTests sac_view_tests.cpp)
target_link_libraries(PPOKitStudioSacTests PRIVATE ppokit_studio_view)
target_compile_definitions(PPOKitStudioSacTests PRIVATE PPOKIT_CART_PROJECT="${PROJECT_SOURCE_DIR}/examples/cart")
add_test(NAME PPOKitStudioSacTests COMMAND PPOKitStudioSacTests)
set_tests_properties(PPOKitStudioSacTests PROPERTIES SKIP_RETURN_CODE 77)
# Copying a teacher in the window: what is missing, the files found, on a copy of the cart example.
add_executable(PPOKitStudioImitationTests imitation_view_tests.cpp)
target_link_libraries(PPOKitStudioImitationTests PRIVATE ppokit_studio_view)
target_compile_definitions(PPOKitStudioImitationTests PRIVATE PPOKIT_CART_PROJECT="${PROJECT_SOURCE_DIR}/examples/cart")
add_test(NAME PPOKitStudioImitationTests COMMAND PPOKitStudioImitationTests)
# "Computers" of the launch settings, with a ppokit-run that has no network.
add_executable(PPOKitStudioComputersTests computers_panel_tests.cpp)
target_link_libraries(PPOKitStudioComputersTests PRIVATE ppokit_studio_view)
target_compile_definitions(PPOKitStudioComputersTests PRIVATE PPOKIT_COMPUTERS_PROGRAM="$<TARGET_FILE:ppokit_computers_program>")
add_dependencies(PPOKitStudioComputersTests ppokit_computers_program)
add_test(NAME PPOKitStudioComputersTests COMMAND PPOKitStudioComputersTests)
# The project window runs headless on short copies of projects: one program per subject, which run at the same time.
function(ppokit_add_project_window_tests name source)
    add_executable(${name} "project_window/${source}")
    target_link_libraries(${name} PRIVATE ppokit_studio_view nlohmann_json::nlohmann_json)
    target_compile_definitions(${name} PRIVATE
        PPOKIT_FIXTURES="${PROJECT_SOURCE_DIR}/tests/fixtures"
        PPOKIT_STUDIO_REGISTRY="${CMAKE_BINARY_DIR}/ppokit_programs_$<CONFIG>.txt"
        PPOKIT_REACH_PROJECT="${PROJECT_BINARY_DIR}/tests/scaffold/reach"
        PPOKIT_FLIGHT_PC7_PROJECT="${PROJECT_SOURCE_DIR}/tests/fixtures/pc7_project"
        PPOKIT_REACH_PROGRAM="$<TARGET_FILE:ppokit-run>"
        PPOKIT_REACH_ENVIRONMENT="$<TARGET_FILE:reach_environment>"
        PPOKIT_REACH_NETWORK="$<TARGET_FILE:reach_network>"
        PPOKIT_RUN_PROGRAM="$<TARGET_FILE:ppokit-run>"
        PPOKIT_COMPUTERS_PROGRAM="$<TARGET_FILE:ppokit_computers_program>"
        PPOKIT_TEST_COMPONENTS="$<TARGET_FILE:ppokit_test_components>"
        PPOKIT_TEST_VIEW="$<TARGET_FILE:ppokit_test_view>")
    add_dependencies(${name} ppokit-run ppokit_computers_program reach_environment reach_network ppokit_test_components ppokit_test_view)
    if (PPOSTUDIO_PPOTRIAL_DIR)
        # With a PPOTrial checkout (optional), its projects are also opened read-only by the navigation tests.
        target_compile_definitions(${name} PRIVATE PPOKIT_REPOSITORY_ROOT="${PPOSTUDIO_PPOTRIAL_DIR}")
    endif()
    if (TARGET flight_environment)
        target_compile_definitions(${name} PRIVATE PPOKIT_FLIGHT_ENVIRONMENT="$<TARGET_FILE:flight_environment>")
        add_dependencies(${name} flight_environment)
    endif()
    if (TARGET blue_environment)
        target_compile_definitions(${name} PRIVATE
            PPOKIT_BLUE_ENVIRONMENT="$<TARGET_FILE:blue_environment>"
            PPOKIT_BLUE_VISUALISER="$<TARGET_FILE:blue_visualiser>")
        add_dependencies(${name} blue_environment blue_visualiser)
    endif()
    if (TARGET pong_environment)
        # A project with a game window (a world and its visualiser), for what Play does when it is closed.
        target_compile_definitions(${name} PRIVATE
            PPOKIT_PONG_PROJECT="${PROJECT_SOURCE_DIR}/examples/pong/project"
            PPOKIT_PONG_ENVIRONMENT="$<TARGET_FILE:pong_environment>"
            PPOKIT_PONG_VISUALISER="$<TARGET_FILE:pong_visualiser>"
            PPOKIT_GRAPH_NETWORK="$<TARGET_FILE:ppokit_graph_network>")
        add_dependencies(${name} pong_environment pong_visualiser ppokit_graph_network)
    endif()
    add_test(NAME ${name} COMMAND ${name})
endfunction()
ppokit_add_project_window_tests(PPOKitStudioProjectShellTests shell_tests.cpp)
ppokit_add_project_window_tests(PPOKitStudioProjectFilesTests files_tests.cpp)
ppokit_add_project_window_tests(PPOKitStudioProjectOverviewTests overview_tests.cpp)
ppokit_add_project_window_tests(PPOKitStudioProjectEnvironmentTests environment_tests.cpp)
ppokit_add_project_window_tests(PPOKitStudioProjectCurriculumTests curriculum_tests.cpp)
ppokit_add_project_window_tests(PPOKitStudioProjectTrainingTests training_tests.cpp)
ppokit_add_project_window_tests(PPOKitStudioProjectNetworkTests network_tests.cpp)
ppokit_add_project_window_tests(PPOKitStudioProjectReplayTests replay_tests.cpp)
# The settings of a simulation, with an environment that lets them be changed.
ppokit_add_project_window_tests(PPOKitStudioProjectSettingsTests settings_tests.cpp)
target_compile_definitions(PPOKitStudioProjectSettingsTests PRIVATE
    PPOKIT_SCENARIO_ENVIRONMENT="$<TARGET_FILE:reach_scenario_environment>")
add_dependencies(PPOKitStudioProjectSettingsTests reach_scenario_environment)

# The start screen, headless: its tiles, the guide of a new project, the templates, and what Create writes for each.
add_executable(PPOKitStudioStartTests start_view_tests.cpp)
target_link_libraries(PPOKitStudioStartTests PRIVATE ppokit_studio_view)
add_test(NAME PPOKitStudioStartTests COMMAND PPOKitStudioStartTests)

# The one-click Pong demo, headless, with the real runner: it learns, then its best agent plays.
if (TARGET pong_environment)
    add_executable(PPOKitStudioDemoTests pong_demo_tests.cpp)
    ppokit_use_utf8_paths(PPOKitStudioDemoTests)
    target_link_libraries(PPOKitStudioDemoTests PRIVATE ppokit_studio_view)
    target_compile_definitions(PPOKitStudioDemoTests PRIVATE
        PPOKIT_RUN_PROGRAM="$<TARGET_FILE:ppokit-run>"
        PPOKIT_GRAPH_NETWORK="$<TARGET_FILE:ppokit_graph_network>"
        PPOKIT_PONG_ENVIRONMENT="$<TARGET_FILE:pong_environment>"
        PPOKIT_PONG_VISUALISER="$<TARGET_FILE:pong_visualiser>")
    add_dependencies(PPOKitStudioDemoTests ppokit-run ppokit_graph_network pong_environment pong_visualiser)
    add_test(NAME PPOKitStudioDemoTests COMMAND PPOKitStudioDemoTests)
    set_tests_properties(PPOKitStudioDemoTests PROPERTIES TIMEOUT 240)
endif()

# The evaluation suites editor, headless, on a scratch eval/ folder.
add_executable(PPOKitStudioEvaluationTests evaluation_view_tests.cpp)
target_link_libraries(PPOKitStudioEvaluationTests PRIVATE ppokit_studio_view)
add_test(NAME PPOKitStudioEvaluationTests COMMAND PPOKitStudioEvaluationTests)

# The Time machine page, headless, on a scratch checkpoints folder.
add_executable(PPOKitStudioTimeMachineTests time_machine_view_tests.cpp)
target_link_libraries(PPOKitStudioTimeMachineTests PRIVATE ppokit_studio_view nlohmann_json::nlohmann_json)
target_compile_definitions(PPOKitStudioTimeMachineTests PRIVATE PPOKIT_PONG_DIR="${PROJECT_SOURCE_DIR}/examples/pong/project")
if (TARGET duel_environment AND TARGET pong_environment)
    target_compile_definitions(PPOKitStudioTimeMachineTests PRIVATE
        PPOKIT_DUEL_ENVIRONMENT="$<TARGET_FILE:duel_environment>"
        PPOKIT_PONG_ENVIRONMENT="$<TARGET_FILE:pong_environment>")
    add_dependencies(PPOKitStudioTimeMachineTests duel_environment pong_environment)
endif()
add_test(NAME PPOKitStudioTimeMachineTests COMMAND PPOKitStudioTimeMachineTests)

# The settings form (scenario, curriculum file), headless, on a sample file.
add_executable(PPOKitStudioFormTests settings_form_tests.cpp)
target_link_libraries(PPOKitStudioFormTests PRIVATE ppokit_studio_view)
add_test(NAME PPOKitStudioFormTests COMMAND PPOKitStudioFormTests)
# The parts shared by the views (header, section, setting, status line, sentence with blanks), headless.
add_executable(PPOKitStudioLayoutTests view_layout_tests.cpp)
target_link_libraries(PPOKitStudioLayoutTests PRIVATE ppokit_studio_view)
add_test(NAME PPOKitStudioLayoutTests COMMAND PPOKitStudioLayoutTests)
# The Console page, headless, over lines written here.
add_executable(PPOKitStudioConsoleTests console_view_tests.cpp)
target_link_libraries(PPOKitStudioConsoleTests PRIVATE ppokit_studio_view)
add_test(NAME PPOKitStudioConsoleTests COMMAND PPOKitStudioConsoleTests)

# The curves of the pages: labels, reading under the pointer, levels, colours.
add_executable(PPOKitStudioCurveTests plot_curve_tests.cpp)
target_link_libraries(PPOKitStudioCurveTests PRIVATE ppokit_studio_view)
add_test(NAME PPOKitStudioCurveTests COMMAND PPOKitStudioCurveTests)

# The self-play section of the launch settings, headless.
add_executable(PPOKitStudioSelfPlayTests competition_panel_tests.cpp)
target_link_libraries(PPOKitStudioSelfPlayTests PRIVATE ppokit_studio_view)
add_test(NAME PPOKitStudioSelfPlayTests COMMAND PPOKitStudioSelfPlayTests)

# The command line check validates a graph without a window.
add_test(NAME PPOKitStudioCheckBlueGraph
    COMMAND ppokit-studio --check "${_ppokit_blue_task}" "${_ppokit_blue}/graph_blocks.json")
set_tests_properties(PPOKitStudioCheckBlueGraph PROPERTIES PASS_REGULAR_EXPRESSION "^valid: ")
