# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# ppokit_counts_allocations(<test>): it replaces operator new by one over malloc, which GCC takes for a mistake at each free.
function(ppokit_counts_allocations test)
    if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(${test} PRIVATE -Wno-mismatched-new-delete)
    endif()
endfunction()

add_subdirectory(artifacts)
add_subdirectory(core)
add_subdirectory(graph)
add_subdirectory(host)
add_subdirectory(live)
add_subdirectory(runtime)
add_subdirectory(schema)
