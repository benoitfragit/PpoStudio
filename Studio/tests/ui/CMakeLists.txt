# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# The view runs headless: ImGui and imnodes frames without a renderer. It edits a real team graph: a copy of the one of
# BluePatrol (tests/fixtures, taken from PPOTrial).
ppokit_add_test(PPOKitStudioViewTests
    SOURCES graph_editor_view_tests.cpp
    LIBRARIES PPOStudio::StudioView
    DEFINITIONS
        PPOKIT_BLUE_TASK="${PPOKIT_TEST_FIXTURES}/blue_patrol/task.json"
        PPOKIT_BLUE_GRAPH_BLOCKS="${PPOKIT_TEST_FIXTURES}/blue_patrol/graph_blocks.json"
        PPOKIT_CORRIDOR_TASK="${PPOKIT_TEST_FIXTURES}/corridor/task.json"
        PPOKIT_TEAM_GRAPH="${PPOKIT_TEST_FIXTURES}/team_graph"
        PPOKIT_DYNAMIC_RANGE="${PPOKIT_TEST_FIXTURES}/dynamic_range"
        PPOKIT_TEST_COMPONENTS="$<TARGET_FILE:ppokit_test_components>"
    DEPENDS ppokit_test_components)

# The dashboard runs headless too, on a journal written like a live run.
# A project whose task has a world to replay: only its files are read.
ppokit_add_test(PPOKitStudioDashboardTests
    SOURCES training_dashboard_view_tests.cpp
    LIBRARIES PPOStudio::StudioView
    DEFINITIONS PPOKIT_PONG_PROJECT="${PPOKIT_TEST_PONG}")

# The PPO settings editor runs headless as well.
ppokit_add_test(PPOKitStudioSettingsTests SOURCES train_settings_view_tests.cpp LIBRARIES PPOStudio::StudioView)

# "Find good settings", the section of the Training page, headless on a scratch summary.
ppokit_add_test(PPOKitStudioTuneTests SOURCES tune_panel_tests.cpp LIBRARIES PPOStudio::StudioView)

# SAC in the window: refusals, the action map and the repairs, on a copy of the cart example.
ppokit_add_test(PPOKitStudioSacTests
    SOURCES sac_view_tests.cpp
    LIBRARIES PPOStudio::StudioView
    DEFINITIONS PPOKIT_CART_PROJECT="${PROJECT_SOURCE_DIR}/examples/cart"
    SKIP_CODE 77)

# Copying a teacher in the window: what is missing, the files found, on a copy of the cart example.
ppokit_add_test(PPOKitStudioImitationTests
    SOURCES imitation_view_tests.cpp
    LIBRARIES PPOStudio::StudioView
    DEFINITIONS PPOKIT_CART_PROJECT="${PROJECT_SOURCE_DIR}/examples/cart")

# "Computers" of the launch settings, with a ppokit-run that has no network.
ppokit_add_test(PPOKitStudioComputersTests
    SOURCES computers_panel_tests.cpp
    LIBRARIES PPOStudio::StudioView
    DEFINITIONS PPOKIT_COMPUTERS_PROGRAM="$<TARGET_FILE:ppokit_computers_program>"
    DEPENDS ppokit_computers_program)

add_subdirectory(project_window)

# The start screen, headless: its tiles, the guide of a new project, the templates, and what Create writes for each.
ppokit_add_test(PPOKitStudioStartTests SOURCES start_view_tests.cpp LIBRARIES PPOStudio::StudioView)

# The one-click Pong demo, headless, with the real runner: it learns, then its best agent plays.
if (PPOSTUDIO_BUILD_GAMES)
    ppokit_add_test(PPOKitStudioDemoTests
        SOURCES pong_demo_tests.cpp
        LIBRARIES PPOStudio::StudioView
        DEFINITIONS
            PPOKIT_RUN_PROGRAM="$<TARGET_FILE:ppokit-run>"
            PPOKIT_GRAPH_NETWORK="$<TARGET_FILE:ppokit_graph_network>"
            PPOKIT_PONG_ENVIRONMENT="$<TARGET_FILE:pong_environment>"
            PPOKIT_PONG_VISUALISER="$<TARGET_FILE:pong_visualiser>"
        DEPENDS ppokit-run ppokit_graph_network pong_environment pong_visualiser
        TIMEOUT 240
        UTF8_PATHS)
endif()

# The evaluation suites editor, headless, on a scratch eval/ folder.
ppokit_add_test(PPOKitStudioEvaluationTests SOURCES evaluation_view_tests.cpp LIBRARIES PPOStudio::StudioView)

# The Time machine page, headless, on a scratch checkpoints folder.
ppokit_add_test(PPOKitStudioTimeMachineTests
    SOURCES time_machine_view_tests.cpp
    LIBRARIES PPOStudio::StudioView nlohmann_json::nlohmann_json
    DEFINITIONS PPOKIT_PONG_DIR="${PPOKIT_TEST_PONG}")
if (PPOSTUDIO_BUILD_GAMES)
    target_compile_definitions(PPOKitStudioTimeMachineTests PRIVATE
        PPOKIT_DUEL_ENVIRONMENT="$<TARGET_FILE:duel_environment>"
        PPOKIT_PONG_ENVIRONMENT="$<TARGET_FILE:pong_environment>")
    add_dependencies(PPOKitStudioTimeMachineTests duel_environment pong_environment)
endif()

# The settings form (scenario, curriculum file), headless, on a sample file.
ppokit_add_test(PPOKitStudioFormTests SOURCES settings_form_tests.cpp LIBRARIES PPOStudio::StudioView)

# The parts shared by the views (header, section, setting, status line, sentence with blanks), headless.
ppokit_add_test(PPOKitStudioLayoutTests SOURCES view_layout_tests.cpp LIBRARIES PPOStudio::StudioView)

# The Console page, headless, over lines written here.
ppokit_add_test(PPOKitStudioConsoleTests SOURCES console_view_tests.cpp LIBRARIES PPOStudio::StudioView)

# The curves of the pages: labels, reading under the pointer, levels, colours.
ppokit_add_test(PPOKitStudioCurveTests SOURCES plot_curve_tests.cpp LIBRARIES PPOStudio::StudioView)

# The self-play section of the launch settings, headless.
ppokit_add_test(PPOKitStudioSelfPlayTests SOURCES competition_panel_tests.cpp LIBRARIES PPOStudio::StudioView)

# The command line check validates a graph without a window.
ppokit_add_command_test(PPOKitStudioCheckBlueGraph
    COMMAND ppokit-studio --check "${PPOKIT_TEST_FIXTURES}/blue_patrol/task.json"
        "${PPOKIT_TEST_FIXTURES}/blue_patrol/graph_blocks.json"
    PASS "^valid: ")
