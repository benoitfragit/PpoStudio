# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# The reader of the history and of the timelines, behind the Studio's time machine.
ppokit_add_test(PPOKitTimelineDocumentTests SOURCES timeline_document_tests.cpp LIBRARIES PPOKit::Editor)

# "Find good settings": the search space, the halving, summary.json and the apply, without a training.
ppokit_add_test(PPOKitTuneDocumentTests SOURCES tune_document_tests.cpp LIBRARIES PPOKit::Editor)

# The unsaved changes of the evaluation suites.
ppokit_add_test(PPOKitEvaluationChangesTests SOURCES evaluation_changes_tests.cpp LIBRARIES PPOKit::Editor)

# "Try one change on several seeds": the sweep it writes and what its summary says, without a training.
ppokit_add_test(PPOKitSeedTrialTests SOURCES seed_trial_tests.cpp LIBRARIES PPOKit::Editor)

# The curriculum file edited in the Studio: what may change, what is refused before writing, what the next Train finds.
ppokit_add_test(PPOKitCurriculumDocumentTests SOURCES curriculum_document_tests.cpp LIBRARIES PPOKit::Editor)

# The files of the evaluation suites: what a save writes, renames and removes.
ppokit_add_test(PPOKitEvaluationDocumentTests SOURCES evaluation_document_tests.cpp LIBRARIES PPOKit::Editor)

ppokit_add_test(PPOKitTrainSettingsTests SOURCES train_settings_tests.cpp LIBRARIES PPOKit::Editor)

ppokit_add_test(PPOKitGraphDocumentTests
    SOURCES graph_document_tests.cpp
    LIBRARIES PPOKit::Editor
    DEFINITIONS
        PPOKIT_BLUE_TASK="${PPOKIT_TEST_FIXTURES}/blue_patrol/task.json"
        PPOKIT_BLUE_GRAPH_BLOCKS="${PPOKIT_TEST_FIXTURES}/blue_patrol/graph_blocks.json"
        PPOKIT_CORRIDOR_TASK="${PPOKIT_TEST_FIXTURES}/corridor/task.json"
        PPOKIT_OBSERVER_TASK="${PPOKIT_TEST_FIXTURES}/tasks/observer_task.json"
        PPOKIT_TEAM_GRAPH_PROJECT="${PPOKIT_TEST_FIXTURES}/team_graph"
        PPOKIT_DYNAMIC_RANGE="${PPOKIT_TEST_FIXTURES}/dynamic_range"
        PPOKIT_TEST_COMPONENTS="$<TARGET_FILE:ppokit_test_components>"
    DEPENDS ppokit_test_components)

# The names of the values a Select block chooses from.
ppokit_add_test(PPOKitFeatureNamesTests SOURCES feature_names_tests.cpp LIBRARIES PPOKit::Editor)

# The "team_critic" section made by choices: the same file and the same identity as written by hand.
ppokit_add_test(PPOKitTeamCriticTests
    SOURCES team_critic_tests.cpp
    LIBRARIES PPOKit::Editor
    DEFINITIONS
        PPOKIT_CORRIDOR_TASK="${PPOKIT_TEST_FIXTURES}/corridor/task.json"
        PPOKIT_TEAM_GRAPH_PROJECT="${PPOKIT_TEST_FIXTURES}/team_graph"
        PPOKIT_STARTEAM_PROJECT="${PROJECT_SOURCE_DIR}/examples/starteam")

# What the Studio writes for SAC, read back by the parsers of ppokit-run.
ppokit_add_test(PPOKitSacDocumentTests SOURCES sac_document_tests.cpp LIBRARIES PPOKit::Editor SKIP_CODE 77)
