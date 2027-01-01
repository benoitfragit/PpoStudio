# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# A program that the process tests of Studio start: echoes its arguments, waits or exits with a code.
add_executable(ppokit_echo_program echo_program.cpp)

add_subdirectory(components)
add_subdirectory(networks)
add_subdirectory(environments)
