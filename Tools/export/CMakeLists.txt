# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# --- ppokit::tools policy export : a trained actor as C99 or ONNX ---
# (include/ppokit/tools/policy_export.hpp, `ppokit-run export`).
add_library(ppokit_policy_export STATIC policy_export.cpp policy_export_companions.cpp
    onnx_actor.cpp onnx_external.cpp onnx_exchange.cpp onnx_writer.cpp onnx_reader.cpp)
add_library(PPOKit::PolicyExport ALIAS ppokit_policy_export)
target_include_directories(ppokit_policy_export PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_features(ppokit_policy_export PUBLIC cxx_std_17)
target_link_libraries(ppokit_policy_export PUBLIC PPOKit::Engine PPOKit::Schema PPOKit::Core PPOKit::Training PPOKit::Artifacts)
target_link_libraries(ppokit_policy_export PRIVATE nlohmann_json::nlohmann_json)
