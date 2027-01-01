# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
add_subdirectory(src)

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
