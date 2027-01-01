# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
add_executable(ppokit-codegen main.cpp)
target_link_libraries(ppokit-codegen PRIVATE PPOKit::Engine PPOKit::Schema PPOKit::Artifacts)
ppostudio_program(ppokit-codegen)
