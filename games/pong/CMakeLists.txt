# The pong project: its DLL contains the simulation only; ppokit-run owns PPO.
add_library(pong_environment SHARED environment.cpp)
target_link_libraries(pong_environment PRIVATE PPOKit::Core nlohmann_json::nlohmann_json)
set_target_properties(pong_environment PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
# Sizes, channel and scenario names of task.json, regenerated whenever task.json changes.
ppokit_bind_task_contract(TARGET pong_environment TASK task.json HEADER pong_layout.hpp)
ppokit_register_program(pong_environment)

# --- Installed example: share/PPOStudio/examples/pong ---------------------------
# A self-contained project folder: the environment DLL and a copy of the graph network
# library sit beside project.json, which names them (ppokit-run looks in the project folder
# first, adding the platform's extension). The installed ppokit-run trains the folder, or a
# copy of it anywhere, without the build tree's program registry.
set(PONG_EXAMPLE_DIR "${CMAKE_INSTALL_DATAROOTDIR}/PPOStudio/examples/pong")
install(TARGETS pong_environment ppokit_graph_network
    RUNTIME DESTINATION "${PONG_EXAMPLE_DIR}" COMPONENT examples
    LIBRARY DESTINATION "${PONG_EXAMPLE_DIR}" COMPONENT examples)
install(FILES project.json task.json network.json training.json curriculum.json README.md
    DESTINATION "${PONG_EXAMPLE_DIR}" COMPONENT examples)
install(DIRECTORY eval DESTINATION "${PONG_EXAMPLE_DIR}" COMPONENT examples)
