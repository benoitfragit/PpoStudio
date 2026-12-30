# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# ppostudio_add_libsodium(<source folder of the release>): the static library ppostudio_sodium, from the sources, for every
# compiler: the same runtime, flags and sanitizers as our own code, in 32 and in 64 bits, and no binary made elsewhere.
#
# The release has no CMakeLists.txt. This follows the lists of its own builds: build.zig and ./configure for GCC and Clang,
# builds/msvc for Visual C++ (every .c file in one library, the instructions of the processor chosen when the program runs).
# Left out: the .S files, a faster Curve25519 and XSalsa20 that PPOStudio does not use.
function(ppostudio_add_libsodium source)
    file(GLOB_RECURSE files "${source}/src/libsodium/*.c")
    add_library(ppostudio_sodium STATIC ${files})
    set(generated "${CMAKE_BINARY_DIR}/libsodium/include")
    # ./configure writes version.h; builds/msvc and build.zig take the one that is ready, which includes its neighbour.
    configure_file("${source}/builds/msvc/version.h" "${generated}/sodium/version.h" COPYONLY)
    configure_file("${source}/src/libsodium/include/sodium/export.h" "${generated}/sodium/export.h" COPYONLY)
    target_include_directories(ppostudio_sodium SYSTEM PUBLIC "${source}/src/libsodium/include" "${generated}")
    target_include_directories(ppostudio_sodium PRIVATE "${source}/src/libsodium/include/sodium" "${generated}/sodium")
    target_compile_definitions(ppostudio_sodium PUBLIC SODIUM_STATIC=1 PRIVATE NATIVE_LITTLE_ENDIAN=1)
    if (WIN32)
        target_link_libraries(ppostudio_sodium PUBLIC advapi32)
    endif()
    if (MSVC)
        target_compile_definitions(ppostudio_sodium PRIVATE inline=__inline _CRT_SECURE_NO_WARNINGS)
        target_compile_options(ppostudio_sodium PRIVATE /w)
        return()
    endif()

    set(have ATOMIC_OPS C11_MEMORY_FENCES GCC_MEMORY_FENCES INLINE_ASM INTTYPES_H STDINT_H RAISE SYS_PARAM_H)
    if (NOT WIN32)
        list(APPEND have CATCHABLE_ABRT CATCHABLE_SEGV CLOCK_GETTIME GETPID GETRANDOM MADVISE MLOCK MMAP MPROTECT NANOSLEEP
            POSIX_MEMALIGN PTHREAD PTHREAD_PRIO_INHERIT SYSCONF SYS_AUXV_H SYS_MMAN_H SYS_RANDOM_H WEAK_SYMBOLS)
        target_compile_definitions(ppostudio_sodium PRIVATE TLS=_Thread_local ASM_HIDE_SYMBOL=.hidden)
    endif()
    if (CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86)$")
        list(APPEND have CPUID MMINTRIN_H EMMINTRIN_H PMMINTRIN_H TMMINTRIN_H SMMINTRIN_H AVXINTRIN_H AVX2INTRIN_H AVX512FINTRIN_H
            WMMINTRIN_H)
    endif()
    if (CMAKE_SIZEOF_VOID_P EQUAL 8)
        list(APPEND have TI_MODE)
    endif()
    if (CMAKE_SIZEOF_VOID_P EQUAL 4 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86)$")
        # What the headers of GCC build the later instructions on; the 32-bit PPOStudio asks for it too.
        target_compile_options(ppostudio_sodium PRIVATE -msse2)
    endif()
    list(TRANSFORM have PREPEND HAVE_)
    list(TRANSFORM have APPEND =1)
    target_compile_definitions(ppostudio_sodium PRIVATE _GNU_SOURCE=1 CONFIGURED=1 ${have})
    target_compile_options(ppostudio_sodium PRIVATE -w -fvisibility=hidden -fno-strict-aliasing -fno-strict-overflow -fwrapv
        -flax-vector-conversions)
endfunction()
