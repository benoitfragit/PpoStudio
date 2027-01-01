# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
ppokit_add_test(PPOKitSchedulingTests SOURCES scheduling_tests.cpp LIBRARIES PPOStudio::DistributedScheduling)

# Without secrecy: no program may link it.
add_library(ppokit_test_protection STATIC fake_protection.cpp)
target_link_libraries(ppokit_test_protection PUBLIC PPOStudio::DistributedProtection PPOKit::Artifacts)
ppokit_add_test(PPOKitProtectionTests SOURCES protection_tests.cpp LIBRARIES ppokit_test_protection)

ppokit_add_test(PPOKitProtocolTests SOURCES protocol_tests.cpp LIBRARIES PPOStudio::DistributedProtocol)
ppokit_add_test(PPOKitTransportTests
    SOURCES transport_tests.cpp
    LIBRARIES PPOStudio::DistributedTransport ppokit_test_protection)
ppokit_add_test(PPOKitFolderTests SOURCES folder_tests.cpp LIBRARIES PPOStudio::DistributedCoordinator)
ppokit_add_test(PPOKitWorkerTests
    SOURCES worker_tests.cpp
    LIBRARIES PPOStudio::DistributedWorker PPOStudio::DistributedCoordinator)

# A folder that looks like an installation: ppokit-worker beside a program that stands for ppokit-run.
set(installation "${CMAKE_CURRENT_BINARY_DIR}/installation")
add_executable(ppokit_served_program served_program.cpp)
target_link_libraries(ppokit_served_program PRIVATE PPOStudio::DistributedProgram)
set_target_properties(ppokit_served_program PROPERTIES OUTPUT_NAME ppokit-run RUNTIME_OUTPUT_DIRECTORY "${installation}")
ppokit_use_utf8_paths(ppokit_served_program)
add_custom_command(OUTPUT "${installation}/worker.stamp"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "$<TARGET_FILE:ppokit-worker>"
        "${installation}/$<TARGET_FILE_NAME:ppokit-worker>"
    COMMAND "${CMAKE_COMMAND}" -E touch "${installation}/worker.stamp"
    DEPENDS ppokit-worker VERBATIM)
add_custom_target(ppokit_installed_worker DEPENDS "${installation}/worker.stamp" ppokit_served_program)

ppokit_add_test(PPOKitSessionTests
    SOURCES session_tests.cpp
    LIBRARIES PPOStudio::DistributedLocal
    DEPENDS ppokit_served_program
    ARGUMENTS "$<TARGET_FILE:ppokit_served_program>")
ppokit_add_test(PPOKitNetworkTests
    SOURCES network_tests.cpp
    LIBRARIES PPOStudio::DistributedCoordinator
    DEPENDS ppokit_installed_worker
    ARGUMENTS network "${installation}/$<TARGET_FILE_NAME:ppokit-worker>")
if (NOT WIN32)
    ppokit_add_command_test(PPOKitFrozenComputerTests
        COMMAND PPOKitNetworkTests frozen "${installation}/$<TARGET_FILE_NAME:ppokit-worker>")
endif()

# Who includes whom.
if (Python3_FOUND)
    ppokit_add_command_test(PPOKitDistributedIncludes
        COMMAND "${Python3_EXECUTABLE}" "${PPOKIT_TEST_DIR}/distributed_includes.py")
endif()

# Three computers with a network each, on Linux: skipped without the right to make them.
if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    ppokit_add_command_test(PPOKitThreeComputers
        COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/three_computers.sh" "$<TARGET_FILE:ppokit-run>"
            "$<TARGET_FILE:PPOKitNetworkTests>" "${installation}/ppokit-worker"
        SKIP_CODE 77)
endif()
