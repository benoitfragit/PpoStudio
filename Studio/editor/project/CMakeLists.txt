# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
target_sources(ppokit_editor PRIVATE
    recent_projects.cpp
    process.cpp
    export_session.cpp
    computers.cpp
    computers_session.cpp
    console_lines.cpp
    file_texts.cpp
    loaded_model.cpp
    program_failure.cpp
    run_training_state.cpp
    trained_agents.cpp
    training_lock.cpp
    algorithm_readiness.cpp
    task_actions.cpp
    task_draft.cpp
    task_edit.cpp
    task_rewards.cpp)
