# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Counts which lines the tests run (docs/reference/code-checks.md). Included after cmake/Dependencies.cmake, like
# cmake/Warnings.cmake: what we fetch is not counted.
option(PPOSTUDIO_COVERAGE "Count the lines that run, for gcov and lcov: slower, for the tests only" OFF)

if (PPOSTUDIO_COVERAGE)
    if (NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        message(FATAL_ERROR "PPOSTUDIO_COVERAGE needs GCC or Clang")
    endif()
    # Several threads add to the same counter. -O1: the tests train networks, which takes too long without any optimisation.
    add_compile_options(--coverage -fprofile-update=atomic -O1)
    add_link_options(--coverage)
endif()
