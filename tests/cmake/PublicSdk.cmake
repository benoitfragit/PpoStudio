# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# The SDK is its public headers (cmake/PublicHeaders.cmake) and nothing of the engine.
# Examples, templates and documentation keep to them, and they bring no engine with them.
add_test(NAME PPOKitPublicHeaders
    COMMAND "${CMAKE_COMMAND}" -DSOURCE_DIR=${PROJECT_SOURCE_DIR}
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CheckPublicHeaders.cmake")

# Each of them compiles alone, included first, in this build (which a FetchContent project uses).
include("${PROJECT_SOURCE_DIR}/cmake/PublicHeaders.cmake")
set(_public_header_sources)
foreach(header IN LISTS PPOSTUDIO_PUBLIC_HEADERS)
    string(MAKE_C_IDENTIFIER "${header}" name)
    set(source "${CMAKE_CURRENT_BINARY_DIR}/public_headers/${name}.cpp")
    file(CONFIGURE OUTPUT "${source}" CONTENT "#include \"${header}\"\n" @ONLY)
    list(APPEND _public_header_sources "${source}")
endforeach()
add_library(PPOKitPublicHeadersAlone OBJECT ${_public_header_sources})
target_link_libraries(PPOKitPublicHeadersAlone PRIVATE PPOKit::ComponentSdk)

# And the installed package: exactly these headers, a program that links every library, no 1.x request.
if (TEST PPOKitInstalled)
    add_test(NAME PPOKitInstalledSdk
        COMMAND "${CMAKE_COMMAND}" -DSOURCE_DIR=${PROJECT_SOURCE_DIR} "-DPREFIX=${_installed}"
            "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/installed_sdk" -DCONFIG=$<CONFIG>
            "-DCOMPILER=${CMAKE_CXX_COMPILER}" "-DFLAGS=${CMAKE_CXX_FLAGS}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CheckInstalledSdk.cmake")
    set_tests_properties(PPOKitInstalledSdk PROPERTIES FIXTURES_REQUIRED ppokit_installed)
endif()
