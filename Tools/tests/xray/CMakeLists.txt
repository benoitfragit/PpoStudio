# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# The shadow against the network DLL (PPO: reach; MAPPO: team_graph and team_line_graph).
ppokit_add_test(PPOKitXrayProbeTests
    SOURCES xray_probe_tests.cpp
    LIBRARIES PPOKit::XrayProbe PPOKit::Network
    DEFINITIONS
        PPOKIT_SHARED_GRAPH_NETWORK="$<TARGET_FILE:ppokit_graph_network>"
        PPOKIT_REACH_DIR="${PPOKIT_TEST_REACH_DIR}"
        PPOKIT_PONG_DIR="${PPOKIT_TEST_PONG}"
        PPOKIT_PONG_VISUALISER="$<TARGET_FILE:pong_visualiser>"
        PPOKIT_SWITCH_TASK="${PPOKIT_TEST_FIXTURES}/switch/task.json"
        PPOKIT_TEAM_GRAPH_PROJECT="${PPOKIT_TEST_FIXTURES}/team_graph"
        PPOKIT_TEAM_LINE_GRAPH_PROJECT="${PPOKIT_TEST_FIXTURES}/team_line_graph"
    DEPENDS generate_reach ppokit_graph_network pong_visualiser)
