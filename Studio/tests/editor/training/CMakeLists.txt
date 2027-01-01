# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
ppokit_add_test(PPOKitLearningGuideTests SOURCES learning_guide_tests.cpp LIBRARIES PPOKit::Editor)

ppokit_add_test(PPOKitSettingsLayoutTests SOURCES settings_layout_tests.cpp LIBRARIES PPOKit::Editor)

ppokit_add_test(PPOKitTrainStartTests SOURCES train_start_tests.cpp LIBRARIES PPOKit::Editor)

ppokit_add_test(PPOKitLiveWeightsTests SOURCES live_weights_tests.cpp LIBRARIES PPOKit::Editor)

# SAC: its place in the list of algorithms, what a project lacks for it and the repairs; its journal.
ppokit_add_test(PPOKitAlgorithmReadinessTests SOURCES algorithm_readiness_tests.cpp LIBRARIES PPOKit::Editor)
