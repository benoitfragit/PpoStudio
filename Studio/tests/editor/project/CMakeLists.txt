# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
ppokit_add_test(PPOKitProcessTests
    SOURCES process_tests.cpp
    LIBRARIES PPOKit::Editor
    DEFINITIONS PPOKIT_ECHO_PROGRAM="$<TARGET_FILE:ppokit_echo_program>"
    DEPENDS ppokit_echo_program)

ppokit_add_test(PPOKitComputersTests
    SOURCES computers_tests.cpp
    LIBRARIES PPOKit::Editor
    DEFINITIONS PPOKIT_COMPUTERS_PROGRAM="$<TARGET_FILE:ppokit_computers_program>"
    DEPENDS ppokit_computers_program)

ppokit_add_test(PPOKitConsoleLinesTests SOURCES console_lines_tests.cpp LIBRARIES PPOKit::Editor)

ppokit_add_test(PPOKitLoadedModelTests SOURCES loaded_model_tests.cpp LIBRARIES PPOKit::Editor)

# Why a program failed, in plain words, and whether Evaluate and Play have an agent to load.
ppokit_add_test(PPOKitProgramFailureTests SOURCES program_failure_tests.cpp LIBRARIES PPOKit::Editor)

ppokit_add_test(PPOKitTrainedAgentsTests SOURCES trained_agents_tests.cpp LIBRARIES PPOKit::Editor)

ppokit_add_test(PPOKitTaskActionsTests SOURCES task_actions_tests.cpp LIBRARIES PPOKit::Editor)

# A task typed from nothing, as the guide of a new project does: its task.json and what is refused before it.
ppokit_add_test(PPOKitTaskDraftTests SOURCES task_draft_tests.cpp LIBRARIES PPOKit::Editor)

ppokit_add_test(PPOKitRecentProjectsTests SOURCES recent_projects_tests.cpp LIBRARIES PPOKit::Editor)
