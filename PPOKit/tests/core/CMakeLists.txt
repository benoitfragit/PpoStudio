# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
ppokit_add_test(PPOKitGaeTests SOURCES gae_tests.cpp LIBRARIES PPOKit::Core PPOKit::Engine)

ppokit_add_test(PPOKitUpdateEngineTests SOURCES ppo_update_engine_tests.cpp LIBRARIES PPOKit::Core PPOKit::Engine)

ppokit_add_test(PPOKitHeadsTests SOURCES heads_tests.cpp LIBRARIES PPOKit::Core PPOKit::Engine)

ppokit_add_test(PPOKitActionDistributionTests
    SOURCES action_distribution_tests.cpp
    LIBRARIES PPOKit::Core PPOKit::Engine)

# The reference learner on rl_tools, which the graph engine is compared with. Only these tests use rl_tools.
ppokit_add_test(PPOKitBackendLearnerTests
    SOURCES backend_learner_tests.cpp
    LIBRARIES rl_tools_reference PPOKit::Evaluation PPOKit::Engine
    DEFINITIONS PPOKIT_CORRIDOR_SMOKE_SUITE="${PPOKIT_TEST_FIXTURES}/corridor/eval/smoke.json")
ppokit_generate_networks(TARGET PPOKitBackendLearnerTests TASK "${PPOKIT_TEST_FIXTURES}/corridor/task.json"
    GRAPH "${PPOKIT_TEST_FIXTURES}/corridor/graph.json" HEADER corridor_networks.hpp)

ppokit_add_command_test(PPOKitBackendKlGuardTests COMMAND PPOKitBackendLearnerTests --kl-guard-only)

ppokit_add_command_test(PPOKitBackendEmptyActorTests COMMAND PPOKitBackendLearnerTests --empty-actor-only)

ppokit_add_test(PPOKitCategoricalPolicyTests
    SOURCES categorical_policy_tests.cpp
    LIBRARIES PPOKit::Schema PPOKit::Core PPOKit::Engine)

ppokit_add_test(PPOKitAllocationTests
    SOURCES allocation_tests.cpp
    LIBRARIES PPOKit::Schema PPOKit::Core PPOKit::Artifacts Threads::Threads PPOKit::Engine)
ppokit_counts_allocations(PPOKitAllocationTests)
