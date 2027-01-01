# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# The warnings of the compiler for our own code. Included after cmake/Dependencies.cmake: an option added to the folder is
# for the targets that are declared after it, so what we fetch keeps its own.
option(PPOSTUDIO_WARNINGS_AS_ERRORS "Stop the build at the first warning of the compiler (the CI on Linux)" OFF)

if (MSVC)
    add_compile_options(/W3)
    if (PPOSTUDIO_WARNINGS_AS_ERRORS)
        add_compile_options(/WX)
    endif()
else()
    # A structure may be given its first members only: C++ sets the others to their own default.
    add_compile_options(-Wall -Wextra -Wno-missing-field-initializers)
    if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        # Takes a name given to a function that returns a field of a document for the document itself.
        add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wno-dangling-reference>)
    elseif (CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        # Each call of at() or contains() of an ordered_json with a json_pointer: to choose the function, nlohmann_json asks
        # whether a pointer compares with a text, through an operator that it deprecates and that nobody calls. A function that
        # we call ourselves and that is deprecated stays a warning of GCC and of Visual C++.
        add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wno-deprecated-declarations>)
    endif()
    if (PPOSTUDIO_WARNINGS_AS_ERRORS)
        add_compile_options(-Werror)
    endif()
endif()
