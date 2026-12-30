# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Damaged files given to every reader of PPOStudio, and to the learners (docs/reference/fuzzing.md).
add_library(ppokit_fuzz_targets STATIC fuzz_target.cpp project_targets.cpp record_targets.cpp studio_targets.cpp learner_targets.cpp)
target_link_libraries(ppokit_fuzz_targets PUBLIC PPOKit::Editor PPOKit::Schema PPOKit::Training PPOKit::View PPOKit::Live nlohmann_json::nlohmann_json)
target_compile_definitions(ppokit_fuzz_targets PRIVATE PPOKIT_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
    PPOSTUDIO_DISTRIBUTED=$<BOOL:${PPOSTUDIO_BUILD_DISTRIBUTED}>)
if (PPOSTUDIO_BUILD_DISTRIBUTED)
    set(_run "${PROJECT_SOURCE_DIR}/Tools/run")
    target_sources(ppokit_fuzz_targets PRIVATE distributed_targets.cpp "${_run}/campaign_messages.cpp" "${_run}/trial_messages.cpp"
        "${_run}/collection_messages.cpp" "${_run}/collection.cpp"
        "${_run}/campaign.cpp" "${_run}/opponents.cpp" "${_run}/actors.cpp" "${_run}/training_state.cpp")
    target_include_directories(ppokit_fuzz_targets PRIVATE "${_run}")
    target_link_libraries(ppokit_fuzz_targets PRIVATE ppokit_distributed_coordinator ppokit_distributed_worker PPOKit::XrayProbe PPOKit::Network)
endif()

# The same damages at each run.
add_executable(PPOKitFuzzTests fuzz_tests.cpp)
ppokit_use_utf8_paths(PPOKitFuzzTests)
target_link_libraries(PPOKitFuzzTests PRIVATE ppokit_fuzz_targets)
add_test(NAME PPOKitFuzzTests COMMAND PPOKitFuzzTests)

if (PPOSTUDIO_BUILD_FUZZERS)
    if (NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        message(FATAL_ERROR "PPOSTUDIO_BUILD_FUZZERS needs Clang, which brings libFuzzer")
    endif()
    add_executable(ppokit-fuzz libfuzzer.cpp)
    target_link_libraries(ppokit-fuzz PRIVATE ppokit_fuzz_targets)
    target_link_options(ppokit-fuzz PRIVATE -fsanitize=fuzzer)
endif()
