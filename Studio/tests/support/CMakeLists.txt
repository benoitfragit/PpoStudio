# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# A ppokit-run that has no network, for the pages about the other computers.
add_executable(ppokit_computers_program computers_program.cpp)
target_link_libraries(ppokit_computers_program PRIVATE nlohmann_json::nlohmann_json)
