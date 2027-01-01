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
    side_menu.cpp
    top_bar.cpp
    file_dialogs.cpp)
target_include_directories(ppokit_studio_view PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
