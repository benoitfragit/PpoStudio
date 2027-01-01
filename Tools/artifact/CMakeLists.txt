# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
add_executable(ppokit-artifact main.cpp)
target_link_libraries(ppokit-artifact PRIVATE PPOKit::Engine PPOKit::Schema PPOKit::Core PPOKit::Training PPOKit::Artifacts)
target_compile_definitions(ppokit-artifact PRIVATE PPOKIT_PROGRAM_REGISTRY="${PPOSTUDIO_PROGRAM_REGISTRY}")
ppostudio_program(ppokit-artifact)
