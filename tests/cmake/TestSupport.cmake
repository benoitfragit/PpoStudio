# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# What the tests of every folder share: the paths of their data and the functions that declare them. Included by the main
# CMakeLists.txt before the products, whose tests are beside them.
if (CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_CURRENT_BINARY_DIR)
    message(FATAL_ERROR "Generated test projects need a separate build directory. Use cmake -S . -B build.")
endif()

set(PPOSTUDIO_TEST_TIMEOUT 1500 CACHE STRING "Seconds after which a test that names no limit of its own is stopped")

# The scripts of the tests and their data.
set(PPOKIT_TEST_DIR "${PROJECT_SOURCE_DIR}/tests")
set(PPOKIT_TEST_FIXTURES "${PPOKIT_TEST_DIR}/fixtures")
set(PPOKIT_TEST_PONG "${PROJECT_SOURCE_DIR}/examples/pong/project")
# The projects that ppokit-new writes during the build (tests/scaffold), one folder each.
set(PPOKIT_TEST_SCAFFOLD_DIR "${PROJECT_BINARY_DIR}/tests/scaffold")
set(PPOKIT_TEST_REACH_DIR "${PPOKIT_TEST_SCAFFOLD_DIR}/reach")
# The task of reach, readable when the build is configured: ppokit-new does not exist yet then.
set(PPOKIT_TEST_REACH_TASK "${PPOKIT_TEST_FIXTURES}/scaffold/reach/task.json")
# One installation of this build, for the tests that need it: they name the fixture ppokit_installed.
# Not on Windows, where a second toolchain start per template costs minutes: the CI workflow runs the printed lines there,
# in PowerShell, on the reach and Pong templates.
set(PPOKIT_TEST_INSTALLED_DIR "${PROJECT_BINARY_DIR}/tests/installed")
set(PPOKIT_TEST_INSTALLATION OFF)
if (PROJECT_IS_TOP_LEVEL AND NOT WIN32)
    set(PPOKIT_TEST_INSTALLATION ON)
endif()

find_package(Python3 QUIET COMPONENTS Interpreter)

# The C++ helpers of the tests, included as support/<name>.hpp.
add_library(ppokit_test_support INTERFACE)
add_library(PPOKit::TestSupport ALIAS ppokit_test_support)
target_include_directories(ppokit_test_support INTERFACE "${PPOKIT_TEST_DIR}")

# ppokit_add_command_test(<name> COMMAND <command>... [LABEL <label>] [TIMEOUT <seconds>] [SKIP_CODE <code>] [PASS <regex>])
#     A test that runs a command. Its label is the product whose folder declares it (ctest -L Studio), its limit is
#     PPOSTUDIO_TEST_TIMEOUT. SKIP_CODE: the exit code that says "not possible here". PASS: what the output must hold.
function(ppokit_add_command_test name)
    cmake_parse_arguments(PARSE_ARGV 1 ARG "" "LABEL;TIMEOUT;SKIP_CODE;PASS" "COMMAND")
    if (ARG_UNPARSED_ARGUMENTS OR NOT ARG_COMMAND)
        message(FATAL_ERROR "ppokit_add_command_test(${name}): COMMAND is required; not understood: ${ARG_UNPARSED_ARGUMENTS}")
    endif()
    if (NOT ARG_LABEL)
        file(RELATIVE_PATH ARG_LABEL "${PROJECT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}")
        string(REGEX REPLACE "/.*" "" ARG_LABEL "${ARG_LABEL}")
    endif()
    if (NOT ARG_TIMEOUT)
        set(ARG_TIMEOUT "${PPOSTUDIO_TEST_TIMEOUT}")
    endif()
    add_test(NAME ${name} COMMAND ${ARG_COMMAND})
    set_tests_properties(${name} PROPERTIES LABELS "${ARG_LABEL}" TIMEOUT "${ARG_TIMEOUT}")
    if (DEFINED ARG_SKIP_CODE)
        set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE "${ARG_SKIP_CODE}")
    endif()
    if (DEFINED ARG_PASS)
        set_tests_properties(${name} PROPERTIES PASS_REGULAR_EXPRESSION "${ARG_PASS}")
    endif()
endfunction()

# ppokit_add_test(<name> SOURCES <file>... [LIBRARIES <target>...] [DEFINITIONS <definition>...] [DEPENDS <target>...]
#                 [ARGUMENTS <argument>...] [LABEL <label>] [TIMEOUT <seconds>] [SKIP_CODE <code>] [UTF8_PATHS])
#     A test program of this folder, and the test of the same name that runs it with ARGUMENTS.
#     DEPENDS: the programs and the DLLs that it starts or loads, which no link names.
function(ppokit_add_test name)
    cmake_parse_arguments(PARSE_ARGV 1 ARG "UTF8_PATHS" "LABEL;TIMEOUT;SKIP_CODE"
        "SOURCES;LIBRARIES;DEFINITIONS;DEPENDS;ARGUMENTS")
    if (ARG_UNPARSED_ARGUMENTS OR NOT ARG_SOURCES)
        message(FATAL_ERROR "ppokit_add_test(${name}): SOURCES is required; not understood: ${ARG_UNPARSED_ARGUMENTS}")
    endif()
    add_executable(${name} ${ARG_SOURCES})
    target_link_libraries(${name} PRIVATE PPOKit::TestSupport ${ARG_LIBRARIES})
    target_compile_definitions(${name} PRIVATE ${ARG_DEFINITIONS})
    if (ARG_DEPENDS)
        add_dependencies(${name} ${ARG_DEPENDS})
    endif()
    if (ARG_UTF8_PATHS)
        ppokit_use_utf8_paths(${name})
    endif()
    set(options)
    foreach (option LABEL TIMEOUT SKIP_CODE)
        if (DEFINED ARG_${option})
            list(APPEND options ${option} "${ARG_${option}}")
        endif()
    endforeach()
    ppokit_add_command_test(${name} COMMAND ${name} ${ARG_ARGUMENTS} ${options})
endfunction()
