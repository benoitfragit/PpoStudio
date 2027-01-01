# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
target_sources(ppokit_studio_view PRIVATE
    card.cpp
    form_panel.cpp
    icon_paint.cpp
    page_header.cpp
    search_field.cpp
    segments.cpp
    sentence.cpp
    settings_rows.cpp
    step_field.cpp
    stepper.cpp
    studio_icons.cpp
    studio_theme.cpp
    view_layout.cpp
    help_tooltip.cpp
    open_file.cpp
    page_keys.cpp
    plot_curve.cpp
    settings_form.cpp)
target_include_directories(ppokit_studio_view PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
