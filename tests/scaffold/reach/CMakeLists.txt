# The reach project: its DLL contains the simulation only; ppokit-run owns PPO.
add_library(reach_environment SHARED environment.cpp)
target_link_libraries(reach_environment PRIVATE PPOKit::Core nlohmann_json::nlohmann_json)
set_target_properties(reach_environment PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
# Sizes, channel and scenario names of task.json, regenerated whenever task.json changes.
ppokit_bind_task_contract(TARGET reach_environment TASK task.json HEADER reach_layout.hpp)
ppokit_register_program(reach_environment)

# Built against an installed PPOStudio (find_package(PPOStudio)), the two libraries of the
# project are copied beside project.json after each build: the installed ppokit-run and
# ppokit-studio look for them there.
get_target_property(_reach_installed_sdk PPOKit::Core IMPORTED)
if (_reach_installed_sdk)
    add_custom_command(TARGET reach_environment POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "$<TARGET_FILE:reach_environment>" "$<TARGET_FILE:ppokit_graph_network>" "${CMAKE_CURRENT_SOURCE_DIR}"
        COMMENT "Copying the libraries of reach beside project.json"
        VERBATIM)
endif()
