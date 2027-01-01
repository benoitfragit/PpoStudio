# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
target_sources(ppokit_studio_view PRIVATE
    learning_guide_view.cpp
    overview_view.cpp
    task_header.cpp
    task_dialog.cpp
    task_view.cpp
    reward_view.cpp
    console_view.cpp
    graph_editor_view.cpp
    graph_blocks.cpp
    graph_canvas.cpp
    graph_state_line.cpp
    graph_tool_line.cpp
    panel_rows.cpp
    block_settings.cpp
    blocks_panel.cpp
    select_panel.cpp
    team_critic_panel.cpp
    scenario_view.cpp
    environment_settings_view.cpp
    learner_settings_view.cpp
    curriculum_view.cpp
    curriculum_stage_view.cpp
    curriculum_builder_view.cpp
    stage_check_view.cpp
    stage_list.cpp
    evaluation_view.cpp
    evaluation_results.cpp
    evaluation_text.cpp
    suite_settings.cpp
    export_menu.cpp
    export_panel.cpp
    time_machine_view.cpp
    input_shift_panel.cpp)
target_include_directories(ppokit_studio_view PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
