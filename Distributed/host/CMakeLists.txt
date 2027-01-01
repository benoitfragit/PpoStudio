# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
ppokit_distributed_module(host Host this_computer.cpp program_files.cpp)
target_link_libraries(ppokit_distributed_host PUBLIC PPOKit::Engine)
target_compile_definitions(ppokit_distributed_host PRIVATE PPOSTUDIO_VERSION="${PROJECT_VERSION}")
if (WIN32)
    target_link_libraries(ppokit_distributed_host PRIVATE advapi32)
endif()
