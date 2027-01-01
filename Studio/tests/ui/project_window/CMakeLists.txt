# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# The project window runs headless on short copies of projects: one program per subject, which run at the same time.
function(ppokit_add_project_window_tests name source)
    ppokit_add_test(${name}
        SOURCES ${source}
        LIBRARIES PPOStudio::StudioView nlohmann_json::nlohmann_json
        DEFINITIONS
            PPOKIT_FIXTURES="${PPOKIT_TEST_FIXTURES}"
            PPOKIT_STUDIO_REGISTRY="${PPOSTUDIO_BUILD_REGISTRY}"
            PPOKIT_REACH_PROJECT="${PPOKIT_TEST_REACH_DIR}"
            PPOKIT_FLIGHT_PC7_PROJECT="${PPOKIT_TEST_FIXTURES}/pc7_project"
            PPOKIT_REACH_PROGRAM="$<TARGET_FILE:ppokit-run>"
            PPOKIT_REACH_ENVIRONMENT="$<TARGET_FILE:reach_environment>"
            PPOKIT_REACH_NETWORK="$<TARGET_FILE:reach_network>"
            PPOKIT_RUN_PROGRAM="$<TARGET_FILE:ppokit-run>"
            PPOKIT_COMPUTERS_PROGRAM="$<TARGET_FILE:ppokit_computers_program>"
            PPOKIT_TEST_COMPONENTS="$<TARGET_FILE:ppokit_test_components>"
            PPOKIT_TEST_VIEW="$<TARGET_FILE:ppokit_test_view>"
        DEPENDS ppokit-run ppokit_computers_program reach_environment reach_network ppokit_test_components ppokit_test_view)
    if (PPOSTUDIO_PPOTRIAL_DIR)
        # With a PPOTrial checkout (optional), its projects are also opened read-only by the navigation tests.
        target_compile_definitions(${name} PRIVATE PPOKIT_REPOSITORY_ROOT="${PPOSTUDIO_PPOTRIAL_DIR}")
    endif()
    if (PPOSTUDIO_BUILD_GAMES)
        # A project with a game window (a world and its visualiser), for what Play does when it is closed.
        target_compile_definitions(${name} PRIVATE
            PPOKIT_PONG_PROJECT="${PPOKIT_TEST_PONG}"
            PPOKIT_PONG_ENVIRONMENT="$<TARGET_FILE:pong_environment>"
            PPOKIT_PONG_VISUALISER="$<TARGET_FILE:pong_visualiser>"
            PPOKIT_GRAPH_NETWORK="$<TARGET_FILE:ppokit_graph_network>")
        add_dependencies(${name} pong_environment pong_visualiser ppokit_graph_network)
    endif()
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
