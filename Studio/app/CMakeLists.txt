# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
target_sources(ppokit_studio_view PRIVATE
    studio_app.cpp
    start_view.cpp
    template_form.cpp
    project_place.cpp
    project_guide.cpp
    task_rows.cpp
    pong_demo.cpp
    project_window.cpp
    project_window_files.cpp
    project_window_readiness.cpp
    project_window_launch.cpp
    project_window_run.cpp
    project_window_viewer.cpp
    project_window_pages.cpp
    project_window_task.cpp
    project_window_overview.cpp
    project_window_top_bar.cpp
    project_window_parts.cpp
    game_viewer.cpp
    compiled_environment.cpp
    random_play.cpp
    teacher_recordings.cpp
    side_menu.cpp
    top_bar.cpp
    file_dialogs.cpp)
target_include_directories(ppokit_studio_view PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
