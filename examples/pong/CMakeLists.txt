# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# The pong project: its DLL contains the simulation only; ppokit-run owns PPO.
add_library(pong_environment SHARED src/environment.cpp)
target_link_libraries(pong_environment PRIVATE PPOKit::Core nlohmann_json::nlohmann_json)
set_target_properties(pong_environment PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
# The game and its view keep to the public headers, without what these still bring to 1.x programs.
target_compile_definitions(pong_environment PRIVATE PPOKIT_PUBLIC_ONLY)
# Sizes, channel and scenario names of task.json, regenerated whenever task.json changes.
ppokit_bind_task_contract(TARGET pong_environment TASK project/task.json HEADER pong_layout.hpp)
ppokit_register_program(pong_environment)

# The Visualiseur of the court: the observer block "watch" of network.json, and the view
# ppokit-viewer draws (live, replays of `eval --replay`, the studio's Time machine).
add_library(pong_visualiser MODULE src/visualiser.cpp)
target_link_libraries(pong_visualiser PRIVATE PPOKit::ComponentSdk PPOKit::Live)
set_target_properties(pong_visualiser PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON PREFIX "")
target_compile_definitions(pong_visualiser PRIVATE PPOKIT_PUBLIC_ONLY)
ppokit_register_program(pong_visualiser)

# --- Installed example: share/PPOStudio/examples/pong ---------------------------
# A self-contained project folder: the environment DLL, the Visualiseur and a copy of the
# graph network library sit beside project.json, which names them (ppokit-run looks in the project folder
# first, adding the platform's extension). The installed ppokit-run trains the folder, or a
# copy of it anywhere, without the build tree's program registry.
set(PONG_EXAMPLE_DIR "${CMAKE_INSTALL_DATAROOTDIR}/PPOStudio/examples/pong")
install(TARGETS pong_environment pong_visualiser ppokit_graph_network
    RUNTIME DESTINATION "${PONG_EXAMPLE_DIR}" COMPONENT examples
    LIBRARY DESTINATION "${PONG_EXAMPLE_DIR}" COMPONENT examples)
install(FILES README.md project/project.json project/task.json project/network.json
    project/training.json project/curriculum.json DESTINATION "${PONG_EXAMPLE_DIR}" COMPONENT examples)
install(DIRECTORY project/eval DESTINATION "${PONG_EXAMPLE_DIR}" COMPONENT examples)
