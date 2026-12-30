# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# ppokit_distributed_test(<test> <source> <libraries>...)
function(ppokit_distributed_test name source)
    add_executable(${name} ${source})
    target_include_directories(${name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(${name} PRIVATE ${ARGN})
    add_test(NAME ${name} COMMAND ${name})
endfunction()

ppokit_distributed_test(PPOKitSchedulingTests scheduling_tests.cpp ppokit_distributed_scheduling)

# Without secrecy: no program may link it.
add_library(ppokit_test_protection STATIC fake_protection.cpp)
target_link_libraries(ppokit_test_protection PUBLIC ppokit_distributed_protection PPOKit::Artifacts)
ppokit_distributed_test(PPOKitProtectionTests protection_tests.cpp ppokit_test_protection)

ppokit_distributed_test(PPOKitProtocolTests protocol_tests.cpp ppokit_distributed_protocol)
ppokit_distributed_test(PPOKitTransportTests transport_tests.cpp ppokit_distributed_transport ppokit_test_protection)

ppokit_distributed_test(PPOKitFolderTests folder_tests.cpp ppokit_distributed_coordinator)
ppokit_distributed_test(PPOKitWorkerTests worker_tests.cpp ppokit_distributed_worker ppokit_distributed_coordinator)

# A folder that looks like an installation: ppokit-worker beside a program that stands for ppokit-run.
set(installation "${CMAKE_CURRENT_BINARY_DIR}/installation")
add_executable(ppokit_served_program served_program.cpp)
target_link_libraries(ppokit_served_program PRIVATE ppokit_distributed_program)
set_target_properties(ppokit_served_program PROPERTIES OUTPUT_NAME ppokit-run RUNTIME_OUTPUT_DIRECTORY "${installation}")
ppokit_use_utf8_paths(ppokit_served_program)

add_executable(PPOKitSessionTests session_tests.cpp)
target_include_directories(PPOKitSessionTests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(PPOKitSessionTests PRIVATE ppokit_distributed_local)
add_dependencies(PPOKitSessionTests ppokit_served_program)
add_test(NAME PPOKitSessionTests COMMAND PPOKitSessionTests "$<TARGET_FILE:ppokit_served_program>")

add_custom_command(OUTPUT "${installation}/worker.stamp"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "$<TARGET_FILE:ppokit-worker>" "${installation}/$<TARGET_FILE_NAME:ppokit-worker>"
    COMMAND "${CMAKE_COMMAND}" -E touch "${installation}/worker.stamp"
    DEPENDS ppokit-worker VERBATIM)
add_custom_target(ppokit_installed_worker DEPENDS "${installation}/worker.stamp" ppokit_served_program)
add_executable(PPOKitNetworkTests network_tests.cpp)
target_include_directories(PPOKitNetworkTests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(PPOKitNetworkTests PRIVATE ppokit_distributed_coordinator)
add_dependencies(PPOKitNetworkTests ppokit_installed_worker)
add_test(NAME PPOKitNetworkTests COMMAND PPOKitNetworkTests network "${installation}/$<TARGET_FILE_NAME:ppokit-worker>")
if (NOT WIN32)
    add_test(NAME PPOKitFrozenComputerTests COMMAND PPOKitNetworkTests frozen "${installation}/$<TARGET_FILE_NAME:ppokit-worker>")
endif()

# Who includes whom.
if (Python3_FOUND)
    add_test(NAME PPOKitDistributedIncludes COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/distributed_includes.py")
endif()

# Three computers with a network each, on Linux: skipped without the right to make them.
if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_test(NAME PPOKitThreeComputers COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/three_computers.sh" "$<TARGET_FILE:ppokit-run>"
        "$<TARGET_FILE:PPOKitNetworkTests>" "${installation}/ppokit-worker")
    set_tests_properties(PPOKitThreeComputers PROPERTIES SKIP_RETURN_CODE 77)
endif()
