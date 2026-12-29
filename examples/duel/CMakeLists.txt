# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
add_library(duel_environment SHARED environment.cpp)
target_link_libraries(duel_environment PRIVATE PPOKit::Core)
set_target_properties(duel_environment PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
ppokit_bind_task_contract(TARGET duel_environment TASK project/task.json HEADER duel_layout.hpp)
ppokit_register_program(duel_environment)
set(duel_dir "${CMAKE_INSTALL_DATAROOTDIR}/PPOStudio/examples/duel")
install(TARGETS duel_environment ppokit_graph_network
    RUNTIME DESTINATION "${duel_dir}" COMPONENT examples
    LIBRARY DESTINATION "${duel_dir}" COMPONENT examples)
install(DIRECTORY project/ DESTINATION "${duel_dir}" COMPONENT examples FILES_MATCHING PATTERN "*.json"
    PATTERN "checkpoints" EXCLUDE)
