# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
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
ppokit_add_test(PPOKitPolicyExportTests
    SOURCES policy_export_tests.cpp
    LIBRARIES PPOKit::PolicyExport PPOKit::Network nlohmann_json::nlohmann_json
    DEFINITIONS
        PPOKIT_PONG_VISUALISER="$<TARGET_FILE:pong_visualiser>"
        PPOKIT_C_COMPILER="${_ppokit_export_compiler}"
        PPOKIT_C_FLAGS="${CMAKE_C_FLAGS}"
        PPOKIT_CPPCHECK="${_ppokit_cppcheck}"
        PPOKIT_SHARED_GRAPH_NETWORK="$<TARGET_FILE:ppokit_graph_network>"
        PPOKIT_REACH_DIR="${PPOKIT_TEST_REACH_DIR}"
        PPOKIT_PONG_DIR="${PPOKIT_TEST_PONG}"
        PPOKIT_TEAM_GRAPH_PROJECT="${PPOKIT_TEST_FIXTURES}/team_graph"
        PPOKIT_ATTENTION_TASK="${PPOKIT_TEST_FIXTURES}/blue_patrol/task.json"
        PPOKIT_ATTENTION_GRAPH="${PPOKIT_TEST_FIXTURES}/blue_attention/graph.json"
    DEPENDS generate_reach ppokit_graph_network pong_visualiser)

ppokit_add_test(PPOKitOnnxExternalTests SOURCES onnx_external_tests.cpp LIBRARIES PPOKit::PolicyExport)

# Optional development oracle only. The product and the normal C++ suite do not depend on Python packages.
if (Python3_FOUND)
    execute_process(COMMAND "${Python3_EXECUTABLE}" -c
        "import sys; from importlib.util import find_spec; sys.exit(0 if all(find_spec(m) for m in ['numpy', 'onnx', 'onnxruntime']) else 1)"
        RESULT_VARIABLE _onnx_oracle)
    if (_onnx_oracle EQUAL 0)
        ppokit_add_command_test(PPOKitOnnxParity COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/onnx_parity.py")
        set_tests_properties(PPOKitPolicyExportTests PROPERTIES FIXTURES_SETUP OnnxExamples)
        set_tests_properties(PPOKitOnnxParity PROPERTIES FIXTURES_REQUIRED OnnxExamples)
    endif()
endif()
