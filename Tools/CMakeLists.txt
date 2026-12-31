# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Keep the CLI programs beside the graph library in the build tree.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")

# --- ppokit::tools policy export : a trained actor as C99 or ONNX ---
# (run/include/ppokit/tools/policy_export.hpp, `ppokit-run export`).
add_library(ppokit_policy_export STATIC run/policy_export.cpp run/policy_export_companions.cpp
    run/onnx_actor.cpp run/onnx_external.cpp run/onnx_exchange.cpp run/onnx_writer.cpp run/onnx_reader.cpp)
add_library(PPOKit::PolicyExport ALIAS ppokit_policy_export)
target_include_directories(ppokit_policy_export PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/run/include")
target_compile_features(ppokit_policy_export PUBLIC cxx_std_17)
target_link_libraries(ppokit_policy_export PUBLIC ppokit_engine PPOKit::Schema PPOKit::Core PPOKit::Training PPOKit::Artifacts)
target_link_libraries(ppokit_policy_export PRIVATE nlohmann_json::nlohmann_json)

# ppokit-new <name> [--into DIR] and the start page of the studio: a project from a template, which already trains
# (new/scaffold.cpp), or one around a task of one's own, whose game is still to write (new/task_project.cpp); and the
# lines that build it (new/project_build.cpp).
add_library(ppokit_scaffold STATIC new/scaffold.cpp new/task_project.cpp new/project_files.cpp new/project_build.cpp)
add_library(PPOKit::Scaffold ALIAS ppokit_scaffold)
target_include_directories(ppokit_scaffold PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/new/include")
target_compile_features(ppokit_scaffold PUBLIC cxx_std_17)
target_compile_definitions(ppokit_scaffold PRIVATE ${PPOSTUDIO_PROJECT_DEFINITIONS})
target_link_libraries(ppokit_scaffold PRIVATE ppokit_engine PPOKit::Schema nlohmann_json::nlohmann_json)

include(new/Templates.cmake)

add_executable(ppokit-artifact artifact/main.cpp)
target_link_libraries(ppokit-artifact PRIVATE ppokit_engine PPOKit::Schema PPOKit::Core PPOKit::Training PPOKit::Artifacts)
target_compile_definitions(ppokit-artifact PRIVATE PPOKIT_PROGRAM_REGISTRY="${PPOSTUDIO_PROGRAM_REGISTRY}")

add_executable(ppokit-codegen codegen/main.cpp)
target_link_libraries(ppokit-codegen PRIVATE ppokit_engine PPOKit::Schema PPOKit::Artifacts)

add_executable(ppokit-new new/main.cpp)
target_link_libraries(ppokit-new PRIVATE PPOKit::Scaffold PPOKit::Schema)
target_compile_definitions(ppokit-new PRIVATE PPOSTUDIO_VERSION="${PROJECT_VERSION}")

# Decision X-ray: ppokit.xray/1 files (PPOKit/engine/ppokit/view/xray.hpp, header-only + nlohmann_json), the host-side
# shadow of a played policy (run/xray_probe.*) and the viewer's panel model (Viewer/xray/xray_panel.cpp).
# ppokit-run links PPOKit::XrayProbe for `eval --replay --xray` and `timeline --xray`.
add_library(ppokit_xray_probe STATIC run/assistant_xray.cpp run/xray_probe.cpp run/xray_shift.cpp)
add_library(PPOKit::XrayProbe ALIAS ppokit_xray_probe)
target_include_directories(ppokit_xray_probe PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/run")
target_compile_features(ppokit_xray_probe PUBLIC cxx_std_17)
# PPOKit::Editor: the command the assistant prints is quoted as the Console of Studio quotes its own.
target_link_libraries(ppokit_xray_probe PUBLIC PPOKit::Schema PPOKit::Core PPOKit::Training PPOKit::Artifacts
    PPOKit::Editor nlohmann_json::nlohmann_json)

# ppokit-run: trains, evaluates and plays a project from its environment and network DLLs.
add_executable(ppokit-run run/main.cpp run/actors.cpp run/campaign.cpp run/campaign_player.cpp run/collection.cpp run/collection_training.cpp run/measured_training.cpp run/process_control.cpp run/training_state.cpp run/opponents.cpp run/demonstration_tools.cpp run/improve_tools.cpp run/ppokit_run_tools.cpp run/project_copy.cpp run/reward_probe.cpp run/run_options.cpp run/stop_request.cpp run/trainee.cpp
    run/json_files.cpp run/trials.cpp run/trial_sharing.cpp)
ppokit_use_utf8_paths(ppokit-artifact ppokit-codegen ppokit-new ppokit-run)
target_link_libraries(ppokit-run PRIVATE nlohmann_json::nlohmann_json PPOKit::Network PPOKit::Live PPOKit::Training PPOKit::Schema
    PPOKit::Editor PPOKit::XrayProbe PPOKit::PolicyExport PPOKit::Scaffold)
target_compile_definitions(ppokit-run PRIVATE PPOKIT_PROGRAM_REGISTRY="${PPOSTUDIO_PROGRAM_REGISTRY}"
    PPOSTUDIO_VERSION="${PROJECT_VERSION}")
target_compile_definitions(ppokit-run PRIVATE PPOSTUDIO_DISTRIBUTED=$<BOOL:${PPOSTUDIO_BUILD_DISTRIBUTED}>)
if (PPOSTUDIO_BUILD_DISTRIBUTED)
    target_sources(ppokit-run PRIVATE run/campaign_messages.cpp run/campaign_server.cpp run/collection_computers.cpp
        run/collection_messages.cpp run/collection_server.cpp run/computers_check.cpp run/computers_command.cpp
        run/computers_measure.cpp run/computers_session.cpp run/shared_campaigns.cpp
        run/trial_computers.cpp run/trial_messages.cpp run/trial_server.cpp)
    target_link_libraries(ppokit-run PRIVATE ppokit_distributed_coordinator ppokit_distributed_scheduling ppokit_distributed_program)
endif()
ppokit_register_program(ppokit-run)
add_dependencies(ppokit-run ppokit_graph_network)
