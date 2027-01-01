# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# The SDK is its public headers (cmake/PublicHeaders.cmake) and nothing of the engine.
# Examples, templates and documentation keep to them, and they bring no engine with them.
ppokit_add_command_test(PPOKitPublicHeaders
    COMMAND "${CMAKE_COMMAND}" -DSOURCE_DIR=${PROJECT_SOURCE_DIR}
        -P "${PPOKIT_TEST_DIR}/cmake/CheckPublicHeaders.cmake")

# Each of them compiles alone, included first, in this build (which a FetchContent project uses).
include("${PROJECT_SOURCE_DIR}/cmake/PublicHeaders.cmake")
set(_public_header_sources)
foreach (header IN LISTS PPOSTUDIO_PUBLIC_HEADERS)
    string(MAKE_C_IDENTIFIER "${header}" name)
    set(source "${CMAKE_CURRENT_BINARY_DIR}/${name}.cpp")
    file(CONFIGURE OUTPUT "${source}" CONTENT "#include \"${header}\"\n" @ONLY)
    list(APPEND _public_header_sources "${source}")
endforeach()
add_library(PPOKitPublicHeadersAlone OBJECT ${_public_header_sources})
target_link_libraries(PPOKitPublicHeadersAlone PRIVATE PPOKit::ComponentSdk)

# And the installed package: exactly these headers, a program that links every library, no 1.x request.
if (PPOKIT_TEST_INSTALLATION)
    ppokit_add_command_test(PPOKitInstalledSdk
        COMMAND "${CMAKE_COMMAND}" -DSOURCE_DIR=${PROJECT_SOURCE_DIR} "-DPREFIX=${PPOKIT_TEST_INSTALLED_DIR}"
            "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/installed_sdk" -DCONFIG=$<CONFIG>
            "-DCOMPILER=${CMAKE_CXX_COMPILER}" "-DFLAGS=${CMAKE_CXX_FLAGS}"
            -P "${PPOKIT_TEST_DIR}/cmake/CheckInstalledSdk.cmake")
    set_tests_properties(PPOKitInstalledSdk PROPERTIES FIXTURES_REQUIRED ppokit_installed)
endif()
