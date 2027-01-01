# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# --- ppokit::runtime : curriculum (stages, promotion, persistence) -----------
add_library(ppokit_training STATIC curriculum.cpp)
add_library(PPOKit::Training ALIAS ppokit_training)
target_include_directories(ppokit_training PRIVATE "${PPOKIT_ENGINE_DIR}")
target_link_libraries(ppokit_training PUBLIC PPOKit::Schema PPOKit::Core
    PRIVATE PPOKit::Artifacts nlohmann_json::nlohmann_json)

target_sources(ppokit_engine PRIVATE
    team_diagnostics.cpp team_report.cpp run_files.cpp run_log.cpp run_state.cpp writer_lock.cpp child_process.cpp
    user_folders.cpp competition.cpp observers.cpp publication.cpp step_pool.cpp history.cpp)
