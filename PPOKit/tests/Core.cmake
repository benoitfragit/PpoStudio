# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
add_executable(PPOKitAtomicFileTests artifacts/atomic_file_tests.cpp)
target_link_libraries(PPOKitAtomicFileTests PRIVATE PPOKit::Artifacts Threads::Threads)
add_test(NAME PPOKitAtomicFileTests COMMAND PPOKitAtomicFileTests)

add_executable(PPOKitGaeTests core/gae_tests.cpp)
target_link_libraries(PPOKitGaeTests PRIVATE PPOKit::Core)
add_test(NAME PPOKitGaeTests COMMAND PPOKitGaeTests)
add_executable(PPOKitUpdateEngineTests core/ppo_update_engine_tests.cpp)
target_link_libraries(PPOKitUpdateEngineTests PRIVATE PPOKit::Core)
add_test(NAME PPOKitUpdateEngineTests COMMAND PPOKitUpdateEngineTests)

add_executable(PPOKitHeadsTests core/heads_tests.cpp)
target_link_libraries(PPOKitHeadsTests PRIVATE PPOKit::Core)
add_test(NAME PPOKitHeadsTests COMMAND PPOKitHeadsTests)

add_executable(PPOKitActionDistributionTests core/action_distribution_tests.cpp)
target_link_libraries(PPOKitActionDistributionTests PRIVATE PPOKit::Core)
add_test(NAME PPOKitActionDistributionTests COMMAND PPOKitActionDistributionTests)

# The reference learner on rl_tools, which the graph engine is compared with. Only these tests use rl_tools.
add_executable(PPOKitBackendLearnerTests core/backend_learner_tests.cpp)
target_link_libraries(PPOKitBackendLearnerTests PRIVATE rl_tools_reference PPOKit::Evaluation)
target_compile_definitions(PPOKitBackendLearnerTests PRIVATE
    PPOKIT_CORRIDOR_SMOKE_SUITE="${_fixtures}/corridor/eval/smoke.json")
ppokit_generate_networks(TARGET PPOKitBackendLearnerTests TASK "${_fixtures}/corridor/task.json"
    GRAPH "${_fixtures}/corridor/graph.json" HEADER corridor_networks.hpp)
add_test(NAME PPOKitBackendLearnerTests COMMAND PPOKitBackendLearnerTests)
add_test(NAME PPOKitBackendKlGuardTests COMMAND PPOKitBackendLearnerTests --kl-guard-only)
add_test(NAME PPOKitBackendEmptyActorTests COMMAND PPOKitBackendLearnerTests --empty-actor-only)

add_executable(PPOKitCategoricalPolicyTests core/categorical_policy_tests.cpp)
target_link_libraries(PPOKitCategoricalPolicyTests PRIVATE PPOKit::Schema PPOKit::Core)
add_test(NAME PPOKitCategoricalPolicyTests COMMAND PPOKitCategoricalPolicyTests)

add_executable(PPOKitAllocationTests core/allocation_tests.cpp)
target_link_libraries(PPOKitAllocationTests PRIVATE PPOKit::Schema PPOKit::Core PPOKit::Artifacts Threads::Threads)
add_test(NAME PPOKitAllocationTests COMMAND PPOKitAllocationTests)

add_executable(PPOKitArtifactTests artifacts/artifact_tests.cpp)
target_link_libraries(PPOKitArtifactTests PRIVATE PPOKit::Schema PPOKit::Core)
set(_ppokit_corridor "${_fixtures}/corridor")
target_compile_definitions(PPOKitArtifactTests PRIVATE
    PPOKIT_CORRIDOR_TASK="${_ppokit_corridor}/task.json"
    PPOKIT_CORRIDOR_BLOCKS="${_ppokit_corridor}/graph_blocks.json"
    PPOKIT_CORRIDOR_CHECKPOINT="${_ppokit_corridor}/training.ppokit")
add_test(NAME PPOKitArtifactTests COMMAND PPOKitArtifactTests)

# The command line tool on the committed checkpoint.
add_test(NAME PPOKitArtifactInspect COMMAND ppokit-artifact inspect "${_ppokit_corridor}/training.ppokit")
set_tests_properties(PPOKitArtifactInspect PROPERTIES PASS_REGULAR_EXPRESSION "training checkpoint")
add_test(NAME PPOKitArtifactCheck
    COMMAND ppokit-artifact check "${_ppokit_corridor}/training.ppokit" "${_ppokit_corridor}/task.json"
        "${_ppokit_corridor}/graph_blocks.json")
set_tests_properties(PPOKitArtifactCheck PROPERTIES PASS_REGULAR_EXPRESSION "fits task.json and graph_blocks.json")
