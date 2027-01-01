# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# PPOSTUDIO_PACKAGE: a build made to be given away (packaging/README.md, .github/workflows/packages.yml).
# The programs then hold no debug information, no symbol table and no path of the machine that built them, and
# the Windows ones bring the runtime of Visual C++ with them. A Debug package holds the assertions and links the Debug
# libraries of the system, for the Debug game of the user, but our code in it is optimised: it is not theirs to step in.
option(PPOSTUDIO_PACKAGE "Build what the download packages hold: stripped, without any path of this machine" OFF)

# Where the programs of a build tree look for each other. An installed one looks beside itself.
set(PPOSTUDIO_BUILD_REGISTRY "${CMAKE_BINARY_DIR}/ppokit_programs_$<CONFIG>.txt")
set(PPOSTUDIO_PROGRAM_REGISTRY "${PPOSTUDIO_BUILD_REGISTRY}")
if (NOT PPOSTUDIO_PACKAGE)
    return()
endif()
set(PPOSTUDIO_PROGRAM_REGISTRY "")

if (MSVC)
    # No .pdb, and no name of one in the libraries: the linker of the user would look for it.
    foreach(_language C CXX)
        foreach(_config DEBUG RELEASE)
            string(REGEX REPLACE "[/-]Z[7iI]" "" CMAKE_${_language}_FLAGS_${_config} "${CMAKE_${_language}_FLAGS_${_config}}")
        endforeach()
        # /MDd stays: it says which runtime the libraries use. /RTC1 and /O2 refuse each other.
        string(REGEX REPLACE "[/-](Od|Ob[0-3]|RTC[1csu]+)" "" CMAKE_${_language}_FLAGS_DEBUG "${CMAKE_${_language}_FLAGS_DEBUG}")
        string(APPEND CMAKE_${_language}_FLAGS_DEBUG " /O2 /Ob2")
    endforeach()
    # Control Flow Guard: an indirect call only reaches the start of a function.
    add_compile_options(/guard:cf)
    add_link_options(/guard:cf)
    foreach(_kind EXE SHARED MODULE)
        set(CMAKE_${_kind}_LINKER_FLAGS_DEBUG "/INCREMENTAL:NO")
    endforeach()
    # __FILE__ in the assertions of a Debug build.
    foreach(_folder "${CMAKE_SOURCE_DIR}" "${CMAKE_BINARY_DIR}" "${FETCHCONTENT_BASE_DIR}")
        if (_folder)
            file(TO_NATIVE_PATH "${_folder}/" _folder)
            add_compile_options("/d1trimfile:${_folder}")
        endif()
    endforeach()
else()
    add_compile_options(-g0 "-ffile-prefix-map=${CMAKE_SOURCE_DIR}=." "-ffile-prefix-map=${CMAKE_BINARY_DIR}=.")
    if (FETCHCONTENT_BASE_DIR)
        add_compile_options("-ffile-prefix-map=${FETCHCONTENT_BASE_DIR}=.")
    endif()
    string(APPEND CMAKE_C_FLAGS_DEBUG " -O2")
    string(APPEND CMAKE_CXX_FLAGS_DEBUG " -O2")
    add_link_options(-s)
endif()

# What ppokit-new writes in the lines that build a project: an installation holds one configuration and one
# size of pointer, and a Visual C++ program cannot mix them.
set(PPOSTUDIO_PROJECT_DEFINITIONS PPOKIT_PROJECT_CONFIGURATION="$<CONFIG>")
if (CMAKE_SIZEOF_VOID_P EQUAL 4)
    list(APPEND PPOSTUDIO_PROJECT_DEFINITIONS PPOKIT_PROJECT_32_BITS=1)
endif()
