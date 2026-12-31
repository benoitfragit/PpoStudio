# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
add_subdirectory(editor)
if (NOT PPOSTUDIO_BUILD_DESKTOP)
    return()
endif()

# PPOStudio: block graph editor, training dashboard and PPO settings (ImGui views, raylib window).
# Built with PPOSTUDIO_BUILD_DESKTOP; cmake/Dependencies.cmake provides imgui, imnodes, implot, raylib and rlImGui.

add_library(ppokit_studio_view STATIC
    app/studio_app.cpp
    app/start_view.cpp
    app/template_form.cpp
    app/project_place.cpp
    app/project_guide.cpp
    app/task_rows.cpp
    app/pong_demo.cpp
    app/project_window.cpp
    app/side_menu.cpp
    app/top_bar.cpp
    app/file_dialogs.cpp
    views/learning_guide_view.cpp
    views/overview_view.cpp
    views/task_header.cpp
    views/task_dialog.cpp
    views/task_view.cpp
    views/reward_view.cpp
    views/console_view.cpp
    views/graph_editor_view.cpp
    views/graph_blocks.cpp
    views/graph_canvas.cpp
    views/graph_state_line.cpp
    views/graph_tool_line.cpp
    views/panel_rows.cpp
    views/block_settings.cpp
    views/blocks_panel.cpp
    views/select_panel.cpp
    views/team_critic_panel.cpp
    views/scenario_view.cpp
    views/environment_settings_view.cpp
    views/learner_settings_view.cpp
    views/curriculum_view.cpp
    views/curriculum_stage_view.cpp
    views/curriculum_builder_view.cpp
    views/stage_check_view.cpp
    views/stage_list.cpp
    views/evaluation_view.cpp
    views/evaluation_results.cpp
    views/evaluation_text.cpp
    views/suite_settings.cpp
    views/export_menu.cpp
    views/export_panel.cpp
    views/time_machine_view.cpp
    views/input_shift_panel.cpp
    training/training_dashboard_view.cpp
    training/terminal_run_card.cpp
    training/progress_parts.cpp
    training/progress_verdict.cpp
    training/progress_rewards.cpp
    training/progress_learning.cpp
    training/progress_probes.cpp
    training/progress_speed.cpp
    training/progress_compare.cpp
    training/progress_settings.cpp
    training/team_diagnostics_view.cpp
    training/train_settings_view.cpp
    training/launch_settings.cpp
    training/computers_panel.cpp
    training/competition_panel.cpp
    training/tune_panel.cpp
    training/demonstration_panel.cpp
    training/seed_trial_panel.cpp
    ui/card.cpp
    ui/form_panel.cpp
    ui/icon_paint.cpp
    ui/page_header.cpp
    ui/search_field.cpp
    ui/segments.cpp
    ui/sentence.cpp
    ui/settings_rows.cpp
    ui/step_field.cpp
    ui/stepper.cpp
    ui/studio_icons.cpp
    ui/studio_theme.cpp
    ui/view_layout.cpp
    ui/help_tooltip.cpp
    ui/open_file.cpp
    ui/page_keys.cpp
    ui/plot_curve.cpp
    ui/settings_form.cpp)
target_include_directories(ppokit_studio_view PUBLIC app views training ui)
target_link_libraries(ppokit_studio_view PUBLIC PPOKit::Editor PPOKit::Live PPOKit::Artifacts PPOKit::Scaffold PPOKit::Network imgui imnodes implot)
if (WIN32)
    # Native folder and file pickers (IFileOpenDialog).
    target_link_libraries(ppokit_studio_view PRIVATE ole32 shell32)
endif()
target_link_libraries(ppokit_studio_view PUBLIC PPOKit::XrayProbe)
target_compile_features(ppokit_studio_view PUBLIC cxx_std_17)
# The one-click Pong demo: the task and the network of the example, with settings of its own.
set(_pong "${PROJECT_SOURCE_DIR}/examples/pong")
ppokit_embed_files(TARGET ppokit_studio_view HEADER pong_demo_files.hpp NAMESPACE ppokit::studio::pong_demo FILES
    ProjectJson ${_pong}/demo/project.json
    TrainingJson ${_pong}/demo/training.json
    ValidationJson ${_pong}/demo/validation.json
    TaskJson ${_pong}/project/task.json
    NetworkJson ${_pong}/project/network.json
    ConfirmationJson ${_pong}/project/eval/confirmation.json)

add_executable(ppokit-studio main.cpp "${PROJECT_SOURCE_DIR}/Viewer/render/desktop_window.cpp")
ppokit_use_utf8_paths(ppokit-studio)
target_include_directories(ppokit-studio PRIVATE "${PROJECT_SOURCE_DIR}/Viewer/render")
target_link_libraries(ppokit-studio PRIVATE ppokit_studio_view raylib rlImGui)
# Where the studio finds the programs of the projects (ppokit_register_program).
target_compile_definitions(ppokit-studio PRIVATE
    PPOKIT_PROGRAM_REGISTRY="${PPOSTUDIO_PROGRAM_REGISTRY}")
# Where an installed studio finds the built Pong example, from its own folder (examples/pong/CMakeLists.txt).
file(RELATIVE_PATH _bin_to_pong "/prefix/${CMAKE_INSTALL_BINDIR}" "/prefix/${CMAKE_INSTALL_DATAROOTDIR}/PPOStudio/examples/pong")
target_compile_definitions(ppokit-studio PRIVATE PPOSTUDIO_INSTALLED_PONG="${_bin_to_pong}")
