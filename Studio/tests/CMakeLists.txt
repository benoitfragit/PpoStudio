# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# The reader of the history and of the timelines, behind the Studio's time machine.
add_executable(PPOKitTimelineDocumentTests editor/documents/timeline_document_tests.cpp)
target_link_libraries(PPOKitTimelineDocumentTests PRIVATE PPOKit::Editor)
add_test(NAME PPOKitTimelineDocumentTests COMMAND PPOKitTimelineDocumentTests)

# "Find good settings": the search space, the halving, summary.json and the apply, without a training.
add_executable(PPOKitTuneDocumentTests editor/documents/tune_document_tests.cpp)
target_link_libraries(PPOKitTuneDocumentTests PRIVATE PPOKit::Editor)
add_test(NAME PPOKitTuneDocumentTests COMMAND PPOKitTuneDocumentTests)

# The unsaved changes of the evaluation suites.
add_executable(PPOKitEvaluationChangesTests editor/documents/evaluation_changes_tests.cpp)
target_link_libraries(PPOKitEvaluationChangesTests PRIVATE PPOKit::Editor)
add_test(NAME PPOKitEvaluationChangesTests COMMAND PPOKitEvaluationChangesTests)

# What each reward adds up to over one episode, on the Rewards page.
add_executable(PPOKitRewardEstimateTests editor/analysis/reward_estimate_tests.cpp)
target_link_libraries(PPOKitRewardEstimateTests PRIVATE PPOKit::Editor)
add_test(NAME PPOKitRewardEstimateTests COMMAND PPOKitRewardEstimateTests)

# What the check of an environment says of the observations it saw.
add_executable(PPOKitEnvironmentSamplesTests editor/analysis/environment_samples_tests.cpp)
target_link_libraries(PPOKitEnvironmentSamplesTests PRIVATE PPOKit::Editor)
add_test(NAME PPOKitEnvironmentSamplesTests COMMAND PPOKitEnvironmentSamplesTests)

# "Try one change on several seeds": the sweep it writes and what its summary says, without a training.
add_executable(PPOKitSeedTrialTests editor/documents/seed_trial_tests.cpp)
target_link_libraries(PPOKitSeedTrialTests PRIVATE PPOKit::Editor)
add_test(NAME PPOKitSeedTrialTests COMMAND PPOKitSeedTrialTests)

# The curriculum file edited in the Studio: what may change, what is refused before writing, what the next Train finds.
add_executable(PPOKitCurriculumDocumentTests editor/documents/curriculum_document_tests.cpp)
target_link_libraries(PPOKitCurriculumDocumentTests PRIVATE PPOKit::Editor)
add_test(NAME PPOKitCurriculumDocumentTests COMMAND PPOKitCurriculumDocumentTests)

# The files of the evaluation suites: what a save writes, renames and removes.
add_executable(PPOKitEvaluationDocumentTests editor/documents/evaluation_document_tests.cpp)
target_link_libraries(PPOKitEvaluationDocumentTests PRIVATE PPOKit::Editor)
add_test(NAME PPOKitEvaluationDocumentTests COMMAND PPOKitEvaluationDocumentTests)

add_executable(PPOKitRunSeriesTests editor/analysis/run_series_tests.cpp)
target_link_libraries(PPOKitRunSeriesTests PRIVATE PPOKit::Editor)
add_test(NAME PPOKitRunSeriesTests COMMAND PPOKitRunSeriesTests)
# A program the process tests start: echoes its arguments, waits or exits with a code.
add_executable(ppokit_echo_program "${PROJECT_SOURCE_DIR}/tests/support/echo_program.cpp")
add_executable(PPOKitProcessTests editor/project/process_tests.cpp)
target_link_libraries(PPOKitProcessTests PRIVATE PPOKit::Editor)
target_compile_definitions(PPOKitProcessTests PRIVATE PPOKIT_ECHO_PROGRAM="$<TARGET_FILE:ppokit_echo_program>")
add_dependencies(PPOKitProcessTests ppokit_echo_program)
add_test(NAME PPOKitProcessTests COMMAND PPOKitProcessTests)

# The other computers, with a ppokit-run that has no network: what it says of them, and the programs started for it.
add_executable(ppokit_computers_program support/computers_program.cpp)
target_link_libraries(ppokit_computers_program PRIVATE nlohmann_json::nlohmann_json)
add_executable(PPOKitComputersTests editor/project/computers_tests.cpp)
target_link_libraries(PPOKitComputersTests PRIVATE PPOKit::Editor)
target_compile_definitions(PPOKitComputersTests PRIVATE PPOKIT_COMPUTERS_PROGRAM="$<TARGET_FILE:ppokit_computers_program>")
add_dependencies(PPOKitComputersTests ppokit_computers_program)
add_test(NAME PPOKitComputersTests COMMAND PPOKitComputersTests)

add_executable(PPOKitRunHealthTests editor/analysis/run_health_tests.cpp)
target_link_libraries(PPOKitRunHealthTests PRIVATE PPOKit::Editor)
add_test(NAME PPOKitRunHealthTests COMMAND PPOKitRunHealthTests)
add_executable(PPOKitRunReportTests editor/analysis/run_report_tests.cpp)
target_link_libraries(PPOKitRunReportTests PRIVATE PPOKit::Editor)
add_test(NAME PPOKitRunReportTests COMMAND PPOKitRunReportTests)
add_executable(PPOKitLearningGuideTests editor/training/learning_guide_tests.cpp)
target_link_libraries(PPOKitLearningGuideTests PRIVATE PPOKit::Editor)
add_test(NAME PPOKitLearningGuideTests COMMAND PPOKitLearningGuideTests)
add_executable(PPOKitConsoleLinesTests editor/project/console_lines_tests.cpp)
target_link_libraries(PPOKitConsoleLinesTests PRIVATE PPOKit::Editor)
add_test(NAME PPOKitConsoleLinesTests COMMAND PPOKitConsoleLinesTests)
add_executable(PPOKitLoadedModelTests editor/project/loaded_model_tests.cpp)
target_link_libraries(PPOKitLoadedModelTests PRIVATE PPOKit::Editor)
add_test(NAME PPOKitLoadedModelTests COMMAND PPOKitLoadedModelTests)
# Why a program failed, in plain words, and whether Evaluate and Play have an agent to load.
add_executable(PPOKitProgramFailureTests editor/project/program_failure_tests.cpp)
target_link_libraries(PPOKitProgramFailureTests PRIVATE PPOKit::Editor)
add_test(NAME PPOKitProgramFailureTests COMMAND PPOKitProgramFailureTests)
add_executable(PPOKitTrainedAgentsTests editor/project/trained_agents_tests.cpp)
target_link_libraries(PPOKitTrainedAgentsTests PRIVATE PPOKit::Editor)
add_test(NAME PPOKitTrainedAgentsTests COMMAND PPOKitTrainedAgentsTests)
add_executable(PPOKitSettingsLayoutTests editor/training/settings_layout_tests.cpp)
target_link_libraries(PPOKitSettingsLayoutTests PRIVATE PPOKit::Editor)
add_test(NAME PPOKitSettingsLayoutTests COMMAND PPOKitSettingsLayoutTests)
add_executable(PPOKitTrainStartTests editor/training/train_start_tests.cpp)
target_link_libraries(PPOKitTrainStartTests PRIVATE PPOKit::Editor)
add_test(NAME PPOKitTrainStartTests COMMAND PPOKitTrainStartTests)
add_executable(PPOKitTaskActionsTests editor/project/task_actions_tests.cpp)
target_link_libraries(PPOKitTaskActionsTests PRIVATE PPOKit::Editor)
add_test(NAME PPOKitTaskActionsTests COMMAND PPOKitTaskActionsTests)
# A task typed from nothing, as the guide of a new project does: its task.json and what is refused before it.
add_executable(PPOKitTaskDraftTests editor/project/task_draft_tests.cpp)
target_link_libraries(PPOKitTaskDraftTests PRIVATE PPOKit::Editor)
add_test(NAME PPOKitTaskDraftTests COMMAND PPOKitTaskDraftTests)
add_executable(PPOKitRecentProjectsTests editor/project/recent_projects_tests.cpp)
target_link_libraries(PPOKitRecentProjectsTests PRIVATE PPOKit::Editor)
add_test(NAME PPOKitRecentProjectsTests COMMAND PPOKitRecentProjectsTests)
add_executable(PPOKitLiveWeightsTests editor/training/live_weights_tests.cpp)
target_link_libraries(PPOKitLiveWeightsTests PRIVATE PPOKit::Editor)
add_test(NAME PPOKitLiveWeightsTests COMMAND PPOKitLiveWeightsTests)
add_executable(PPOKitTrainSettingsTests editor/documents/train_settings_tests.cpp)
target_link_libraries(PPOKitTrainSettingsTests PRIVATE PPOKit::Editor)
add_test(NAME PPOKitTrainSettingsTests COMMAND PPOKitTrainSettingsTests)

add_executable(PPOKitGraphDocumentTests editor/documents/graph_document_tests.cpp)
target_link_libraries(PPOKitGraphDocumentTests PRIVATE PPOKit::Editor)
target_compile_definitions(PPOKitGraphDocumentTests PRIVATE
    PPOKIT_BLUE_TASK="${_fixtures}/blue_patrol/task.json"
    PPOKIT_BLUE_GRAPH_BLOCKS="${_fixtures}/blue_patrol/graph_blocks.json"
    PPOKIT_CORRIDOR_TASK="${_fixtures}/corridor/task.json"
    PPOKIT_OBSERVER_TASK="${_fixtures}/tasks/observer_task.json"
    PPOKIT_TEAM_GRAPH_PROJECT="${_fixtures}/team_graph"
    PPOKIT_TEST_COMPONENTS="$<TARGET_FILE:ppokit_test_components>")
add_dependencies(PPOKitGraphDocumentTests ppokit_test_components)
add_test(NAME PPOKitGraphDocumentTests COMMAND PPOKitGraphDocumentTests)

# The names of the values a Select block chooses from.
add_executable(PPOKitFeatureNamesTests editor/documents/feature_names_tests.cpp)
target_link_libraries(PPOKitFeatureNamesTests PRIVATE PPOKit::Editor)
add_test(NAME PPOKitFeatureNamesTests COMMAND PPOKitFeatureNamesTests)

# The "team_critic" section made by choices: the same file and the same identity as written by hand.
add_executable(PPOKitTeamCriticTests editor/documents/team_critic_tests.cpp)
target_link_libraries(PPOKitTeamCriticTests PRIVATE PPOKit::Editor)
target_compile_definitions(PPOKitTeamCriticTests PRIVATE
    PPOKIT_CORRIDOR_TASK="${_fixtures}/corridor/task.json"
    PPOKIT_TEAM_GRAPH_PROJECT="${_fixtures}/team_graph"
    PPOKIT_STARTEAM_PROJECT="${PROJECT_SOURCE_DIR}/examples/starteam")
add_test(NAME PPOKitTeamCriticTests COMMAND PPOKitTeamCriticTests)

if (PPOSTUDIO_BUILD_DESKTOP)
    add_subdirectory(ui)
endif()

add_executable(PPOKitRunCompareTests editor/analysis/run_compare_tests.cpp)
target_link_libraries(PPOKitRunCompareTests PRIVATE PPOKit::Editor)
add_test(NAME PPOKitRunCompareTests COMMAND PPOKitRunCompareTests)

add_executable(PPOKitPairedEvaluationTests editor/analysis/paired_evaluation_tests.cpp)
target_link_libraries(PPOKitPairedEvaluationTests PRIVATE PPOKit::Editor)
add_test(NAME PPOKitPairedEvaluationTests COMMAND PPOKitPairedEvaluationTests)

add_executable(PPOKitStageCheckTests editor/analysis/stage_check_tests.cpp)
target_link_libraries(PPOKitStageCheckTests PRIVATE PPOKit::Editor)
add_test(NAME PPOKitStageCheckTests COMMAND PPOKitStageCheckTests)

add_executable(PPOKitRunAssistantTests editor/analysis/run_assistant_tests.cpp)
target_link_libraries(PPOKitRunAssistantTests PRIVATE PPOKit::Editor)
add_test(NAME PPOKitRunAssistantTests COMMAND PPOKitRunAssistantTests)

add_executable(PPOKitSeedComparisonTests editor/analysis/seed_comparison_tests.cpp)
target_link_libraries(PPOKitSeedComparisonTests PRIVATE PPOKit::Editor)
add_test(NAME PPOKitSeedComparisonTests COMMAND PPOKitSeedComparisonTests)

# SAC: its place in the list of algorithms, what a project lacks for it and the repairs; its journal.
add_executable(PPOKitAlgorithmReadinessTests editor/training/algorithm_readiness_tests.cpp)
target_link_libraries(PPOKitAlgorithmReadinessTests PRIVATE PPOKit::Editor)
add_test(NAME PPOKitAlgorithmReadinessTests COMMAND PPOKitAlgorithmReadinessTests)
add_executable(PPOKitSacRunTests editor/analysis/sac_run_tests.cpp)
target_link_libraries(PPOKitSacRunTests PRIVATE PPOKit::Editor)
add_test(NAME PPOKitSacRunTests COMMAND PPOKitSacRunTests)
# A copy as the studio shows it: settings, demonstrations, verdict, score beside the teacher.
add_executable(PPOKitImitationRunTests editor/analysis/imitation_run_tests.cpp)
target_link_libraries(PPOKitImitationRunTests PRIVATE PPOKit::Editor)
add_test(NAME PPOKitImitationRunTests COMMAND PPOKitImitationRunTests)
# What the Studio writes for SAC, read back by the parsers of ppokit-run.
add_executable(PPOKitSacDocumentTests editor/documents/sac_document_tests.cpp)
target_link_libraries(PPOKitSacDocumentTests PRIVATE PPOKit::Editor)
add_test(NAME PPOKitSacDocumentTests COMMAND PPOKitSacDocumentTests)
set_tests_properties(PPOKitSacDocumentTests PROPERTIES SKIP_RETURN_CODE 77)
