# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# --- ppokit::editor : editable block graphs behind the network editor (no GUI) ---
add_library(ppokit_editor STATIC
    project/recent_projects.cpp
    project/process.cpp
    project/export_session.cpp
    project/computers.cpp
    project/computers_session.cpp
    project/console_lines.cpp
    project/file_texts.cpp
    project/loaded_model.cpp
    project/program_failure.cpp
    project/run_training_state.cpp
    project/trained_agents.cpp
    project/training_lock.cpp
    project/algorithm_readiness.cpp
    project/task_actions.cpp
    project/task_draft.cpp
    project/task_edit.cpp
    project/task_rewards.cpp
    documents/feature_names.cpp
    documents/graph_document.cpp
    documents/team_critic.cpp
    documents/evaluation_document.cpp
    documents/timeline_document.cpp
    documents/tune_document.cpp
    documents/seed_trial.cpp
    documents/train_settings_document.cpp
    documents/curriculum_document.cpp
    documents/curriculum_builder.cpp
    training/settings_layout.cpp
    training/train_start.cpp
    training/live_weights.cpp
    training/algorithm_catalog.cpp
    training/ppo_help.cpp
    training/learning_guide.cpp
    analysis/run_series.cpp
    analysis/imitation_progress.cpp
    analysis/run_log_follower.cpp
    analysis/probe_series.cpp
    analysis/run_health.cpp
    analysis/run_report.cpp
    analysis/run_compare.cpp
    analysis/learning_plateau.cpp
    analysis/run_assistant.cpp
    analysis/paired_evaluation.cpp
    analysis/seed_comparison.cpp
    analysis/reward_analyzer.cpp
    analysis/environment_check.cpp
    analysis/environment_samples.cpp
    analysis/evaluation_episodes.cpp
    analysis/evaluation_replay.cpp
    analysis/stage_check.cpp
    analysis/reward_estimate.cpp)
add_library(PPOKit::Editor ALIAS ppokit_editor)
target_include_directories(ppokit_editor PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
# The report of a run names the version that wrote it.
target_compile_definitions(ppokit_editor PRIVATE PPOSTUDIO_VERSION="${PROJECT_VERSION}")
target_link_libraries(ppokit_editor PUBLIC ppokit_engine PPOKit::Schema PPOKit::Training PPOKit::Artifacts nlohmann_json::nlohmann_json
    Threads::Threads)
