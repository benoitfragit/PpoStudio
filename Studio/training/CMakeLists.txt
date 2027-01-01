# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
target_sources(ppokit_studio_view PRIVATE
    training_dashboard_view.cpp
    terminal_run_card.cpp
    progress_parts.cpp
    progress_verdict.cpp
    progress_rewards.cpp
    progress_learning.cpp
    progress_probes.cpp
    progress_speed.cpp
    progress_compare.cpp
    progress_settings.cpp
    team_diagnostics_view.cpp
    train_settings_view.cpp
    launch_settings.cpp
    computers_panel.cpp
    competition_panel.cpp
    tune_panel.cpp
    demonstration_panel.cpp
    seed_trial_panel.cpp)
target_include_directories(ppokit_studio_view PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
