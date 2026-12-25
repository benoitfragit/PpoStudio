# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# PPOSTUDIO_PACKAGE: a build made to be given away (packaging/README.md, .github/workflows/packages.yml).
# The programs then hold no debug information, no symbol table and no path of the machine that built them, and
# the Windows ones bring the runtime of Visual C++ with them. The compiled code is the one of an ordinary build.
option(PPOSTUDIO_PACKAGE "Build what the download packages hold: stripped, without any path of this machine" OFF)

# Where the programs of a build tree look for each other. An installed one looks beside itself.
set(PPOSTUDIO_PROGRAM_REGISTRY "${CMAKE_BINARY_DIR}/ppokit_programs_$<CONFIG>.txt")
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
    endforeach()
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
    add_link_options(-s)
endif()

# What ppokit-new writes in the lines that build a project: an installation holds one configuration and one
# size of pointer, and a Visual C++ program cannot mix them.
set(PPOSTUDIO_PROJECT_DEFINITIONS PPOKIT_PROJECT_CONFIGURATION="$<CONFIG>")
if (CMAKE_SIZEOF_VOID_P EQUAL 4)
    list(APPEND PPOSTUDIO_PROJECT_DEFINITIONS PPOKIT_PROJECT_32_BITS=1)
endif()
