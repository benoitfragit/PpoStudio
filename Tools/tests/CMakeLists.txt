# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# The templates through the library: the list, the refusals, files that load.
add_executable(PPOKitScaffoldTests new/scaffold_tests.cpp)
target_link_libraries(PPOKitScaffoldTests PRIVATE PPOKit::Schema PPOKit::Scaffold)
add_test(NAME PPOKitScaffoldTests COMMAND PPOKitScaffoldTests)
add_executable(PPOKitStopRequestTests run/stop_request_tests.cpp "${PROJECT_SOURCE_DIR}/Tools/run/stop_request.cpp")
target_include_directories(PPOKitStopRequestTests PRIVATE ${PROJECT_SOURCE_DIR}/Tools/run)
target_compile_features(PPOKitStopRequestTests PRIVATE cxx_std_17)
add_test(NAME PPOKitStopRequestTests COMMAND PPOKitStopRequestTests)
# The campaigns on several threads, with the reach game and scripted policies.
set(_run "${PROJECT_SOURCE_DIR}/Tools/run")
add_executable(PPOKitCampaignPlayerTests run/campaign_player_tests.cpp "${_run}/campaign_player.cpp" "${_run}/campaign.cpp"
    "${_run}/actors.cpp" "${_run}/opponents.cpp" "${_run}/training_state.cpp")
target_link_libraries(PPOKitCampaignPlayerTests PRIVATE PPOKit::XrayProbe PPOKit::Network PPOKit::Live)
add_dependencies(PPOKitCampaignPlayerTests generate_reach ppokit_graph_network reach_test_environment reach_serial_environment)
target_compile_definitions(PPOKitCampaignPlayerTests PRIVATE
    PPOKIT_REACH_DIR="${_ppokit_reach}"
    PPOKIT_REACH_ENVIRONMENT="$<TARGET_FILE:reach_test_environment>"
    PPOKIT_REACH_SERIAL_ENVIRONMENT="$<TARGET_FILE:reach_serial_environment>"
    PPOKIT_SHARED_GRAPH_NETWORK="$<TARGET_FILE:ppokit_graph_network>")
add_test(NAME PPOKitCampaignPlayerTests COMMAND PPOKitCampaignPlayerTests)
# The opponents of self-play, with the duel.
if (TARGET duel_environment)
    add_executable(PPOKitOpponentsTests run/opponents_tests.cpp "${_run}/opponents.cpp")
    target_include_directories(PPOKitOpponentsTests PRIVATE "${_run}")
    target_link_libraries(PPOKitOpponentsTests PRIVATE PPOKit::Schema PPOKit::Network PPOKit::Artifacts nlohmann_json::nlohmann_json
        Threads::Threads)
    add_dependencies(PPOKitOpponentsTests ppokit_graph_network duel_environment)
    target_compile_definitions(PPOKitOpponentsTests PRIVATE
        PPOKIT_DUEL_PROJECT="${PROJECT_SOURCE_DIR}/examples/duel/project"
        PPOKIT_DUEL_ENVIRONMENT="$<TARGET_FILE:duel_environment>"
        PPOKIT_SHARED_GRAPH_NETWORK="$<TARGET_FILE:ppokit_graph_network>")
    add_test(NAME PPOKitOpponentsTests COMMAND PPOKitOpponentsTests)
endif()
if (PPOSTUDIO_BUILD_DISTRIBUTED)
    # The same campaigns shared with programs that answer well, badly or no more; and ppokit-run with two real workers.
    add_executable(PPOKitSharedCampaignTests run/shared_campaign_tests.cpp "${_run}/campaign_player.cpp" "${_run}/campaign.cpp"
        "${_run}/actors.cpp" "${_run}/opponents.cpp" "${_run}/training_state.cpp" "${_run}/campaign_messages.cpp"
        "${_run}/shared_campaigns.cpp" "${_run}/computers_session.cpp" "${_run}/project_copy.cpp")
    target_link_libraries(PPOKitSharedCampaignTests PRIVATE PPOKit::XrayProbe PPOKit::Network PPOKit::Live
        ppokit_distributed_coordinator ppokit_distributed_scheduling)
    add_dependencies(PPOKitSharedCampaignTests generate_reach ppokit_graph_network reach_test_environment)
    target_compile_definitions(PPOKitSharedCampaignTests PRIVATE
        PPOKIT_REACH_DIR="${_ppokit_reach}"
        PPOKIT_REACH_ENVIRONMENT="$<TARGET_FILE:reach_test_environment>"
        PPOKIT_SHARED_GRAPH_NETWORK="$<TARGET_FILE:ppokit_graph_network>")
    add_test(NAME PPOKitSharedCampaignTests COMMAND PPOKitSharedCampaignTests)
    # The environments of a training played by such programs, late or damaged too.
    add_executable(PPOKitCollectionPlayerTests run/collection_player_tests.cpp "${_run}/collection.cpp" "${_run}/collection_messages.cpp"
        "${_run}/collection_computers.cpp" "${_run}/shared_campaigns.cpp" "${_run}/campaign_messages.cpp" "${_run}/campaign_player.cpp"
        "${_run}/campaign.cpp" "${_run}/computers_session.cpp" "${_run}/project_copy.cpp" "${_run}/actors.cpp" "${_run}/opponents.cpp"
        "${_run}/training_state.cpp")
    target_link_libraries(PPOKitCollectionPlayerTests PRIVATE PPOKit::XrayProbe PPOKit::Network PPOKit::Live
        ppokit_distributed_coordinator ppokit_distributed_scheduling)
    add_dependencies(PPOKitCollectionPlayerTests generate_reach ppokit_graph_network reach_test_environment)
    target_compile_definitions(PPOKitCollectionPlayerTests PRIVATE
        PPOKIT_REACH_DIR="${_ppokit_reach}"
        PPOKIT_REACH_ENVIRONMENT="$<TARGET_FILE:reach_test_environment>"
        PPOKIT_SHARED_GRAPH_NETWORK="$<TARGET_FILE:ppokit_graph_network>")
    add_test(NAME PPOKitCollectionPlayerTests COMMAND PPOKitCollectionPlayerTests)
    add_executable(PPOKitTrialTests run/trial_tests.cpp "${_run}/trial_messages.cpp" "${_run}/trial_sharing.cpp" "${_run}/trials.cpp"
        "${_run}/json_files.cpp" "${_run}/project_copy.cpp")
    target_include_directories(PPOKitTrialTests PRIVATE "${_run}" "${PROJECT_SOURCE_DIR}/Distributed/include")
    target_link_libraries(PPOKitTrialTests PRIVATE PPOKit::Editor PPOKit::Network nlohmann_json::nlohmann_json)
    add_test(NAME PPOKitTrialTests COMMAND PPOKitTrialTests)
    if (Python3_FOUND AND TARGET duel_environment)
        foreach (part eval trials)
            add_test(NAME PPOKitSharedWork_${part} COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/shared_work.py"
                "$<TARGET_FILE:ppokit-run>" "$<TARGET_FILE:ppokit-worker>" "${PROJECT_SOURCE_DIR}/examples/duel/project" ${part})
        endforeach()
    endif()
endif()
# The options of ppokit-run against its help.
add_executable(PPOKitRunOptionsTests run/run_options_tests.cpp "${_run}/run_options.cpp")
target_include_directories(PPOKitRunOptionsTests PRIVATE "${_run}")
target_compile_definitions(PPOKitRunOptionsTests PRIVATE PPOSTUDIO_DISTRIBUTED=$<BOOL:${PPOSTUDIO_BUILD_DISTRIBUTED}>)
target_link_libraries(PPOKitRunOptionsTests PRIVATE ppokit_engine)
add_test(NAME PPOKitRunOptionsTests COMMAND PPOKitRunOptionsTests)
# The copy of a project, with the folders beside it that it reads.
add_executable(PPOKitProjectCopyTests run/project_copy_tests.cpp "${_run}/project_copy.cpp")
target_include_directories(PPOKitProjectCopyTests PRIVATE "${_run}")
target_link_libraries(PPOKitProjectCopyTests PRIVATE PPOKit::Schema PPOKit::Network nlohmann_json::nlohmann_json)
add_test(NAME PPOKitProjectCopyTests COMMAND PPOKitProjectCopyTests)
# The shadow against the network DLL (PPO: reach; MAPPO: team_graph and team_line_graph).
add_executable(PPOKitXrayProbeTests run/xray_probe_tests.cpp)
add_dependencies(PPOKitXrayProbeTests generate_reach)
target_link_libraries(PPOKitXrayProbeTests PRIVATE PPOKit::XrayProbe PPOKit::Network)
add_dependencies(PPOKitXrayProbeTests ppokit_graph_network pong_visualiser)
target_compile_definitions(PPOKitXrayProbeTests PRIVATE
    PPOKIT_SHARED_GRAPH_NETWORK="$<TARGET_FILE:ppokit_graph_network>"
    PPOKIT_REACH_DIR="${_ppokit_reach}"
    PPOKIT_PONG_DIR="${_pong}"
    PPOKIT_PONG_VISUALISER="$<TARGET_FILE:pong_visualiser>"
    PPOKIT_SWITCH_TASK="${_fixtures}/switch/task.json"
    PPOKIT_TEAM_GRAPH_PROJECT="${_fixtures}/team_graph"
    PPOKIT_TEAM_LINE_GRAPH_PROJECT="${_fixtures}/team_line_graph")
add_test(NAME PPOKitXrayProbeTests COMMAND PPOKitXrayProbeTests)

# Policy export ("Ship your agent"): the generated C99 header against the network DLL, compiled by the C compiler of the build.
# Only compilers that take the GCC command line compile the header in the test; others skip.
set(_ppokit_export_compiler "")
if (CMAKE_C_COMPILER AND CMAKE_C_COMPILER_ID MATCHES "GNU|Clang" AND NOT MSVC)
    set(_ppokit_export_compiler "${CMAKE_C_COMPILER}")
endif()
# cppcheck, when installed, checks the MISRA C rules of the generated code (its addon needs Python).
find_program(PPOKIT_CPPCHECK cppcheck)
mark_as_advanced(PPOKIT_CPPCHECK)
set(_ppokit_cppcheck "")
if (PPOKIT_CPPCHECK AND NOT WIN32)
    set(_ppokit_cppcheck "${PPOKIT_CPPCHECK}")
endif()
add_executable(PPOKitPolicyExportTests export/policy_export_tests.cpp)
add_dependencies(PPOKitPolicyExportTests generate_reach)
target_link_libraries(PPOKitPolicyExportTests PRIVATE PPOKit::PolicyExport PPOKit::Network nlohmann_json::nlohmann_json)
add_dependencies(PPOKitPolicyExportTests ppokit_graph_network pong_visualiser)
target_compile_definitions(PPOKitPolicyExportTests PRIVATE
    PPOKIT_PONG_VISUALISER="$<TARGET_FILE:pong_visualiser>"
    PPOKIT_C_COMPILER="${_ppokit_export_compiler}"
    PPOKIT_C_FLAGS="${CMAKE_C_FLAGS}"
    PPOKIT_CPPCHECK="${_ppokit_cppcheck}"
    PPOKIT_SHARED_GRAPH_NETWORK="$<TARGET_FILE:ppokit_graph_network>"
    PPOKIT_REACH_DIR="${_ppokit_reach}"
    PPOKIT_PONG_DIR="${_pong}"
    PPOKIT_TEAM_GRAPH_PROJECT="${_fixtures}/team_graph"
    PPOKIT_ATTENTION_TASK="${_fixtures}/blue_patrol/task.json"
    PPOKIT_ATTENTION_GRAPH="${_fixtures}/blue_attention/graph.json")
add_test(NAME PPOKitPolicyExportTests COMMAND PPOKitPolicyExportTests)

add_executable(PPOKitOnnxExternalTests export/onnx_external_tests.cpp)
target_link_libraries(PPOKitOnnxExternalTests PRIVATE PPOKit::PolicyExport)
add_test(NAME PPOKitOnnxExternalTests COMMAND PPOKitOnnxExternalTests)

# Optional development oracle only. The product and the normal C++ suite do not depend on Python packages.
if(Python3_FOUND)
    execute_process(COMMAND "${Python3_EXECUTABLE}" -c
        "import sys; from importlib.util import find_spec; sys.exit(0 if all(find_spec(m) for m in ['numpy', 'onnx', 'onnxruntime']) else 1)"
        RESULT_VARIABLE _onnx_oracle)
    if(_onnx_oracle EQUAL 0)
        add_test(NAME PPOKitOnnxParity COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/export/onnx_parity.py")
        set_tests_properties(PPOKitPolicyExportTests PROPERTIES FIXTURES_SETUP OnnxExamples)
        set_tests_properties(PPOKitOnnxParity PROPERTIES FIXTURES_REQUIRED OnnxExamples)
    endif()
endif()
