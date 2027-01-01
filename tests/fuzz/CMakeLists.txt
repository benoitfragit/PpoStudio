# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Damaged files given to every reader of PPOStudio, and to the learners (docs/reference/fuzzing.md).
add_library(ppokit_fuzz_targets STATIC
    fuzz_target.cpp project_targets.cpp record_targets.cpp studio_targets.cpp learner_targets.cpp)
target_link_libraries(ppokit_fuzz_targets PUBLIC PPOKit::TestSupport PPOKit::Editor PPOKit::Schema PPOKit::Training
    PPOKit::View PPOKit::Live nlohmann_json::nlohmann_json)
target_compile_definitions(ppokit_fuzz_targets PRIVATE PPOKIT_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
    PPOSTUDIO_DISTRIBUTED=$<BOOL:${PPOSTUDIO_BUILD_DISTRIBUTED}>)
if (PPOSTUDIO_BUILD_DISTRIBUTED)
    target_sources(ppokit_fuzz_targets PRIVATE distributed_targets.cpp)
    target_link_libraries(ppokit_fuzz_targets PRIVATE PPOKit::RunCore
        PPOStudio::DistributedCoordinator PPOStudio::DistributedWorker)
endif()

# The same damages at each run.
ppokit_add_test(PPOKitFuzzTests SOURCES fuzz_tests.cpp LIBRARIES ppokit_fuzz_targets UTF8_PATHS)

if (PPOSTUDIO_BUILD_FUZZERS)
    if (NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        message(FATAL_ERROR "PPOSTUDIO_BUILD_FUZZERS needs Clang, which brings libFuzzer")
    endif()
    add_executable(ppokit-fuzz libfuzzer.cpp)
    target_link_libraries(ppokit-fuzz PRIVATE ppokit_fuzz_targets)
    target_link_options(ppokit-fuzz PRIVATE -fsanitize=fuzzer)
endif()
