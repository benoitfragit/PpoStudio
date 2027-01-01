# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# ppokit-run: trains, evaluates and plays a project from its environment and network DLLs.
# Everything but its main() is a library, which the tests link too.
add_library(ppokit_run_core STATIC
    actors.cpp
    bench_command.cpp
    bench_project.cpp
    campaign.cpp
    campaign_player.cpp
    campaign_report.cpp
    collection.cpp
    collection_training.cpp
    demonstrate_command.cpp
    demonstration_tools.cpp
    eval_command.cpp
    evaluation_recording.cpp
    improve_command.cpp
    improve_tools.cpp
    json_files.cpp
    measured_training.cpp
    opponents.cpp
    play_command.cpp
    policy_choice.cpp
    ppokit_run_tools.cpp
    process_control.cpp
    project_copy.cpp
    project_setup.cpp
    reward_probe.cpp
    reward_weights.cpp
    run_options.cpp
    timeline_command.cpp
    train_command.cpp
    trainee.cpp
    training_checks.cpp
    training_curriculum.cpp
    training_messages.cpp
    training_publication.cpp
    training_run.cpp
    training_start.cpp
    training_state.cpp
    transfer_command.cpp
    trial_sharing.cpp
    trials.cpp)
add_library(PPOKit::RunCore ALIAS ppokit_run_core)
target_include_directories(ppokit_run_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(ppokit_run_core PUBLIC nlohmann_json::nlohmann_json PPOKit::Network PPOKit::Live PPOKit::Training
    PPOKit::Schema PPOKit::Editor PPOKit::XrayProbe PPOKit::PolicyExport PPOKit::Scaffold PPOKit::StopRequest)
target_compile_definitions(ppokit_run_core PUBLIC PPOSTUDIO_DISTRIBUTED=$<BOOL:${PPOSTUDIO_BUILD_DISTRIBUTED}>
    PRIVATE PPOKIT_PROGRAM_REGISTRY="${PPOSTUDIO_PROGRAM_REGISTRY}" PPOSTUDIO_VERSION="${PROJECT_VERSION}")
if (PPOSTUDIO_BUILD_DISTRIBUTED)
    target_sources(ppokit_run_core PRIVATE
        campaign_messages.cpp
        campaign_server.cpp
        collection_computers.cpp
        collection_messages.cpp
        collection_server.cpp
        computers_check.cpp
        computers_command.cpp
        computers_measure.cpp
        computers_session.cpp
        estimate_command.cpp
        shared_campaigns.cpp
        trial_computers.cpp
        trial_messages.cpp
        trial_server.cpp)
    target_link_libraries(ppokit_run_core PUBLIC
        PPOStudio::DistributedCoordinator PPOStudio::DistributedScheduling PPOStudio::DistributedProgram)
endif()

add_executable(ppokit-run main.cpp)
target_link_libraries(ppokit-run PRIVATE PPOKit::RunCore)
target_compile_definitions(ppokit-run PRIVATE PPOSTUDIO_VERSION="${PROJECT_VERSION}")
ppostudio_program(ppokit-run)
ppokit_register_program(ppokit-run)
# Loaded when a project starts, never linked.
add_dependencies(ppokit-run ppokit_graph_network)
