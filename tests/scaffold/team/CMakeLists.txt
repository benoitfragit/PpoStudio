# The team project: its DLL contains the simulation only; ppokit-run owns PPO.
add_library(team_environment SHARED environment.cpp)
target_link_libraries(team_environment PRIVATE PPOKit::Core nlohmann_json::nlohmann_json)
set_target_properties(team_environment PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
# Sizes, channel and scenario names of task.json, regenerated whenever task.json changes.
ppokit_bind_task_contract(TARGET team_environment TASK task.json HEADER team_layout.hpp)
ppokit_register_program(team_environment)

# The Visualiseur: the observer "watch" of network.json, and the view ppokit-viewer draws
# (a run that trains, a replay of `eval --replay`, the studio's Time machine).
add_library(team_visualiser MODULE visualiser.cpp)
target_link_libraries(team_visualiser PRIVATE PPOKit::ComponentSdk PPOKit::Live)
set_target_properties(team_visualiser PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON PREFIX "")
add_dependencies(team_visualiser team_environment)
ppokit_register_program(team_visualiser)

# Built against an installed PPOStudio (find_package(PPOStudio)), the three libraries of the
# project are copied beside project.json after each build: the installed ppokit-run and
# ppokit-studio look for them there.
get_target_property(_team_installed_sdk PPOKit::Core IMPORTED)
if (_team_installed_sdk)
    add_custom_command(TARGET team_visualiser POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "$<TARGET_FILE:team_environment>" "$<TARGET_FILE:team_visualiser>"
            "$<TARGET_FILE:ppokit_graph_network>" "${CMAKE_CURRENT_SOURCE_DIR}"
        COMMENT "Copying the libraries of team beside project.json"
        VERBATIM)
endif()
