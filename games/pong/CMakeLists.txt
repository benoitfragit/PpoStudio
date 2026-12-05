# The pong project: its DLL contains the simulation only; ppokit-run owns PPO.
add_library(pong_environment SHARED environment.cpp)
target_link_libraries(pong_environment PRIVATE PPOKit::Core nlohmann_json::nlohmann_json)
set_target_properties(pong_environment PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
# Sizes, channel and scenario names of task.json, regenerated whenever task.json changes.
ppokit_bind_task_contract(TARGET pong_environment TASK task.json HEADER pong_layout.hpp)
ppokit_register_program(pong_environment)

# --- Installed example: share/PPOStudio/examples/pong ---------------------------
# A self-contained project folder: the environment DLL and a copy of the graph network
# library sit inside it, and the installed project.json names them by file name. ppokit-run
# looks in the project folder first, so the installed ppokit-run trains the folder, or a copy
# of it anywhere, without the build tree's program registry.
set(PONG_EXAMPLE_DIR "${CMAKE_INSTALL_DATAROOTDIR}/PPOStudio/examples/pong")
set(PONG_ENVIRONMENT_FILE "pong_environment${CMAKE_SHARED_LIBRARY_SUFFIX}")
set(PONG_NETWORK_FILE "ppokit_graph_network${CMAKE_SHARED_LIBRARY_SUFFIX}")
configure_file(project.install.json.in "${CMAKE_CURRENT_BINARY_DIR}/install/project.json" @ONLY)
install(TARGETS pong_environment ppokit_graph_network
    RUNTIME DESTINATION "${PONG_EXAMPLE_DIR}" COMPONENT examples
    LIBRARY DESTINATION "${PONG_EXAMPLE_DIR}" COMPONENT examples)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/install/project.json"
    task.json network.json training.json curriculum.json README.md
    DESTINATION "${PONG_EXAMPLE_DIR}" COMPONENT examples)
install(DIRECTORY eval DESTINATION "${PONG_EXAMPLE_DIR}" COMPONENT examples)
