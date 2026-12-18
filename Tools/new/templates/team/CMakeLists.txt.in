# The @NAME@ project: its DLL contains the simulation only; ppokit-run owns PPO.
add_library(@NAME@_environment SHARED environment.cpp)
target_link_libraries(@NAME@_environment PRIVATE PPOKit::Core nlohmann_json::nlohmann_json)
set_target_properties(@NAME@_environment PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
# Sizes, channel and scenario names of task.json, regenerated whenever task.json changes.
ppokit_bind_task_contract(TARGET @NAME@_environment TASK task.json HEADER @NAME@_layout.hpp)
ppokit_register_program(@NAME@_environment)

# The Visualiseur: the observer "watch" of network.json, and the view ppokit-viewer draws
# (a run that trains, a replay of `eval --replay`, the studio's Time machine).
add_library(@NAME@_visualiser MODULE visualiser.cpp)
target_link_libraries(@NAME@_visualiser PRIVATE PPOKit::ComponentSdk PPOKit::Live)
set_target_properties(@NAME@_visualiser PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON PREFIX "")
add_dependencies(@NAME@_visualiser @NAME@_environment)
ppokit_register_program(@NAME@_visualiser)

# Built against an installed PPOStudio (find_package(PPOStudio)), the three libraries of the
# project are copied beside project.json after each build: the installed ppokit-run and
# ppokit-studio look for them there.
get_target_property(_@NAME@_installed_sdk PPOKit::Core IMPORTED)
if (_@NAME@_installed_sdk)
    add_custom_command(TARGET @NAME@_visualiser POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "$<TARGET_FILE:@NAME@_environment>" "$<TARGET_FILE:@NAME@_visualiser>"
            "$<TARGET_FILE:ppokit_graph_network>" "${CMAKE_CURRENT_SOURCE_DIR}"
        COMMENT "Copying the libraries of @NAME@ beside project.json"
        VERBATIM)
endif()
