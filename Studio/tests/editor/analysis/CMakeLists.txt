# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# What each reward adds up to over one episode, on the Rewards page.
ppokit_add_test(PPOKitRewardEstimateTests SOURCES reward_estimate_tests.cpp LIBRARIES PPOKit::Editor)

# What the check of an environment says of the observations it saw.
ppokit_add_test(PPOKitEnvironmentSamplesTests SOURCES environment_samples_tests.cpp LIBRARIES PPOKit::Editor)

ppokit_add_test(PPOKitRunSeriesTests SOURCES run_series_tests.cpp LIBRARIES PPOKit::Editor)

ppokit_add_test(PPOKitRunHealthTests SOURCES run_health_tests.cpp LIBRARIES PPOKit::Editor)

ppokit_add_test(PPOKitRunReportTests SOURCES run_report_tests.cpp LIBRARIES PPOKit::Editor)

ppokit_add_test(PPOKitRunCompareTests SOURCES run_compare_tests.cpp LIBRARIES PPOKit::Editor)

ppokit_add_test(PPOKitPairedEvaluationTests SOURCES paired_evaluation_tests.cpp LIBRARIES PPOKit::Editor)

ppokit_add_test(PPOKitStageCheckTests SOURCES stage_check_tests.cpp LIBRARIES PPOKit::Editor)

ppokit_add_test(PPOKitRunAssistantTests SOURCES run_assistant_tests.cpp LIBRARIES PPOKit::Editor)

ppokit_add_test(PPOKitSeedComparisonTests SOURCES seed_comparison_tests.cpp LIBRARIES PPOKit::Editor)

ppokit_add_test(PPOKitSacRunTests SOURCES sac_run_tests.cpp LIBRARIES PPOKit::Editor)

# A copy as the studio shows it: settings, demonstrations, verdict, score beside the teacher.
ppokit_add_test(PPOKitImitationRunTests SOURCES imitation_run_tests.cpp LIBRARIES PPOKit::Editor)
