# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# What a project computes from the signals of its game (engine/ppokit/compute).
add_executable(PPOKitComputeTests compute/compute_tests.cpp)
target_link_libraries(PPOKitComputeTests PRIVATE ppokit_engine nlohmann_json::nlohmann_json)
target_compile_definitions(PPOKitComputeTests PRIVATE PPOKIT_COMPUTE_FIXTURE="${_fixtures}/compute")
add_test(NAME PPOKitComputeTests COMMAND PPOKitComputeTests)

add_executable(PPOKitComputeFormulaTests compute/compute_formula_tests.cpp)
target_link_libraries(PPOKitComputeFormulaTests PRIVATE ppokit_engine)
target_compile_definitions(PPOKitComputeFormulaTests PRIVATE PPOKIT_COMPUTE_FIXTURE="${_fixtures}/compute")
add_test(NAME PPOKitComputeFormulaTests COMMAND PPOKitComputeFormulaTests)
