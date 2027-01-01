# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# The options of the compiler for the whole build, our dependencies included: the only file that sets them for every target.
# What a single target needs is in its own CMakeLists.txt, with target_compile_options.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# The language of the standard, not the one of the compiler: the same code for GCC, Clang and Visual C++.
set(CMAKE_CXX_EXTENSIONS OFF)
# The libraries also go into DLLs (network, environment and view libraries): position-independent code.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if (MSVC)
    add_compile_options(/Zc:__cplusplus)
endif()
# Floating point as written: GNU mode lets GCC and Clang fuse a multiply and an add into one
# FMA (-ffp-contract=fast) wherever the target has FMA, differently in each copy of a formula.
# Bit-for-bit checks (GAE, Adam, the team update on the graph backend) then fail on an FMA
# runner only. MSVC does not contract by default; GCC and Clang must not either.
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-ffp-contract=off)
endif()
