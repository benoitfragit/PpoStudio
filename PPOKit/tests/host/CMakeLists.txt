# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
ppokit_add_test(PPOKitHostAgentTests
    SOURCES agent_tests.cpp
    LIBRARIES PPOKit::Host PPOKit::Live PPOKit::Schema PPOKit::Training PPOKit::Engine)

if (WIN32)
    # The agent is in ppokit_graph_network.dll.
    add_custom_command(TARGET PPOKitHostAgentTests POST_BUILD COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        $<TARGET_RUNTIME_DLLS:PPOKitHostAgentTests> $<TARGET_FILE_DIR:PPOKitHostAgentTests> COMMAND_EXPAND_LISTS)
endif()
