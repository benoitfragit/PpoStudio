# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
target_sources(ppokit_engine PRIVATE kernels.cpp kernels_baseline.cpp kernels_avx2.cpp kernels_avx512.cpp)
# The loops of the blocks, once per vector length; the processor picks one when a program starts. MSVC
# compiles these instructions without an option. Another processor than x86 uses the baseline alone.
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86)$")
    # TARGET_DIRECTORY: the library is created in ../CMakeLists.txt, and the options of a file are read there.
    set_source_files_properties(kernels_avx2.cpp TARGET_DIRECTORY ppokit_engine PROPERTIES COMPILE_OPTIONS "-mavx2")
    set_source_files_properties(kernels_avx512.cpp TARGET_DIRECTORY ppokit_engine PROPERTIES COMPILE_OPTIONS "-mavx512f")
endif()
