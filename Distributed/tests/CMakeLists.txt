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
