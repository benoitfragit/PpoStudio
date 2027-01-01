# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
ppokit_add_test(PPOKitTeamRolloutTests SOURCES team_rollout_tests.cpp LIBRARIES PPOKit::Core PPOKit::Engine)

ppokit_add_test(PPOKitHostedTrainerTests
    SOURCES hosted_trainer_tests.cpp
    LIBRARIES PPOKit::Schema PPOKit::Core PPOKit::Engine
    DEFINITIONS
        PPOKIT_TEAM_REACH_TASK="${PPOKIT_TEST_FIXTURES}/team_reach/task.json"
        PPOKIT_TEAM_REACH_GRAPH="${PPOKIT_TEST_FIXTURES}/team_reach/graph.json")

ppokit_add_test(PPOKitRuntimeTests SOURCES runtime_tests.cpp LIBRARIES PPOKit::Core PPOKit::Engine)

ppokit_add_test(PPOKitStepPoolTests SOURCES step_pool_tests.cpp LIBRARIES PPOKit::Training PPOKit::Engine)

ppokit_add_test(PPOKitCurriculumTests
    SOURCES curriculum_tests.cpp
    LIBRARIES PPOKit::Training PPOKit::Engine
    DEFINITIONS PPOKIT_SAMPLE_TASK="${PPOKIT_TEST_FIXTURES}/tasks/sample_task.json")
ppokit_generate_task_layout(TARGET PPOKitCurriculumTests
    TASK "${PPOKIT_TEST_FIXTURES}/tasks/sample_task.json" HEADER sample_task_layout.hpp)

ppokit_add_test(PPOKitPublicationTests
    SOURCES publication_tests.cpp
    LIBRARIES PPOKit::Training Threads::Threads PPOKit::Engine)

ppokit_add_test(PPOKitHistoryTests
    SOURCES history_tests.cpp
    LIBRARIES PPOKit::Training nlohmann_json::nlohmann_json PPOKit::Engine)

ppokit_add_test(PPOKitRunLogTests SOURCES run_log_tests.cpp LIBRARIES PPOKit::Training PPOKit::Engine)

# Optional stabilizations: normalizations, schedules, value clipping, in PPO and MAPPO.
ppokit_add_test(PPOKitStabilizationTests
    SOURCES stabilization_tests.cpp
    LIBRARIES PPOKit::Schema PPOKit::Core PPOKit::Editor nlohmann_json::nlohmann_json
    DEFINITIONS
        PPOKIT_CORRIDOR_TASK="${PPOKIT_TEST_FIXTURES}/corridor/task.json"
        PPOKIT_CORRIDOR_BLOCKS="${PPOKIT_TEST_FIXTURES}/corridor/graph_blocks.json"
        PPOKIT_TEAM_GRAPH_PROJECT="${PPOKIT_TEST_FIXTURES}/team_graph")

ppokit_add_test(PPOKitRandomStateTests SOURCES random_state_tests.cpp LIBRARIES PPOKit::Core)

ppokit_add_test(PPOKitProbesTests
    SOURCES probes_tests.cpp
    LIBRARIES PPOKit::Editor
    DEFINITIONS
        PPOKIT_CORRIDOR_TASK="${PPOKIT_TEST_FIXTURES}/corridor/task.json"
        PPOKIT_CORRIDOR_BLOCKS="${PPOKIT_TEST_FIXTURES}/corridor/graph_blocks.json")
