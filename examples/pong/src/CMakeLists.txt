# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# The pong project: its DLL contains the simulation only; ppokit-run owns PPO.
add_library(pong_environment SHARED environment.cpp)
target_link_libraries(pong_environment PRIVATE PPOKit::Core nlohmann_json::nlohmann_json)
ppostudio_plugin(pong_environment)
# Sizes, channel and scenario names of task.json, regenerated whenever task.json changes.
ppokit_bind_task_contract(TARGET pong_environment TASK ../project/task.json HEADER pong_layout.hpp)
ppokit_register_program(pong_environment)

# The Visualiseur of the court: the observer block "watch" of network.json, and the view
# ppokit-viewer draws (live, replays of `eval --replay`, the studio's Time machine).
add_library(pong_visualiser MODULE visualiser.cpp)
target_link_libraries(pong_visualiser PRIVATE PPOKit::ComponentSdk PPOKit::Live)
ppostudio_plugin(pong_visualiser)
ppokit_register_program(pong_visualiser)

if (PPOSTUDIO_BUILD_TESTS)
    # The game (a categorical action) with the observation as its world: a replay whose actions are choices.
    add_library(pong_world_test_environment SHARED environment.cpp)
    target_link_libraries(pong_world_test_environment PRIVATE PPOKit::Core nlohmann_json::nlohmann_json)
    target_compile_definitions(pong_world_test_environment PRIVATE PONG_TEST_WORLD=1)
    ppokit_bind_task_contract(TARGET pong_world_test_environment TASK ../project/task.json HEADER pong_layout.hpp)
    ppostudio_plugin(pong_world_test_environment)
endif()
