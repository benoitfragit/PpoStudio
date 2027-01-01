# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# --- ppokit::artifacts : transactional artifact files ------------------------
add_library(ppokit_artifacts STATIC atomic_file.cpp artifact.cpp sha256.cpp)
add_library(PPOKit::Artifacts ALIAS ppokit_artifacts)
target_include_directories(ppokit_artifacts PUBLIC ${PPOKIT_INCLUDE_DIRS} PRIVATE "${PPOKIT_ENGINE_DIR}")
target_compile_features(ppokit_artifacts PUBLIC cxx_std_17)
target_link_libraries(ppokit_artifacts PRIVATE nlohmann_json::nlohmann_json)
