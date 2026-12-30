# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Installation of PPOStudio: programs, SDK (headers, static libraries, CMake package) and the
# license files. `cmake --install <build> --prefix <dir>` lays out:
#
#   bin/                       ppokit-run, ppokit-studio, ppokit-viewer, ppokit-new, ppokit-codegen,
#                              ppokit-artifact, ppokit-worker and the ppokit_graph_network library
#   include/                   ppokit/ (the public headers), nlohmann/ (its own install rules)
#   lib/                       static libraries of the SDK (suffix "d" for Debug)
#   lib/cmake/PPOStudio/       find_package(PPOStudio) and the CMake helpers (PPOKitTask.cmake)
#   share/cmake/nlohmann_json/   the package of the dependency of the SDK
#   share/PPOStudio/examples/  pong/: the Pong project with its DLLs (environment, Visualiseur), ready to train (examples/pong/project)
#   share/doc/PPOStudio/       LICENSE, THIRD_PARTY_NOTICES.md, third_party/<dependency>/,
#                              html/ (with PPOSTUDIO_BUILD_DOCS)
#
# Component sdk_libraries holds the static libraries and their export: a Windows package
# installs it from a Debug build too (cmake --install <debug build> --component sdk_libraries),
# beside the Release install, so that Debug projects link the /MDd libraries.
#
# A project uses it with find_package(PPOStudio CONFIG REQUIRED): the libraries keep their
# PPOKit:: names and the programs their own names (ppokit-run, ppokit_graph_network...).
include(CMakePackageConfigHelpers)

set(PPOSTUDIO_CMAKE_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/PPOStudio")
set(PPOSTUDIO_DOC_DIR "${CMAKE_INSTALL_DATAROOTDIR}/doc/PPOStudio")

# --- SDK libraries: PPOKit::<Name> --------------------------------------------
set(PPOSTUDIO_SDK_LIBRARIES
    ppokit_core Core
    ppokit_component_sdk ComponentSdk
    ppokit_component Component
    ppokit_artifacts Artifacts
    ppokit_schema Schema
    ppokit_training Training
    ppokit_network Network
    ppokit_live Live
    ppokit_host Host
    ppokit_view View)
set(_ppostudio_sdk_targets)
list(LENGTH PPOSTUDIO_SDK_LIBRARIES _ppostudio_count)
math(EXPR _ppostudio_last "${_ppostudio_count} - 1")
foreach(_index RANGE 0 ${_ppostudio_last} 2)
    math(EXPR _next "${_index} + 1")
    list(GET PPOSTUDIO_SDK_LIBRARIES ${_index} _target)
    list(GET PPOSTUDIO_SDK_LIBRARIES ${_next} _name)
    # Release and Debug libraries side by side (MSVC: /MD and /MDd cannot be mixed).
    set_target_properties(${_target} PROPERTIES EXPORT_NAME ${_name} DEBUG_POSTFIX d)
    list(APPEND _ppostudio_sdk_targets ${_target})
endforeach()
install(TARGETS ${_ppostudio_sdk_targets} EXPORT PPOStudioTargets
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT sdk_libraries
    INCLUDES DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(EXPORT PPOStudioTargets NAMESPACE PPOKit:: DESTINATION "${PPOSTUDIO_CMAKE_DIR}" COMPONENT sdk_libraries)

# Installed over an older version, the headers that this one no longer has would stay, and a program could
# mix the two: the folder of our headers is replaced, not completed.
install(CODE "file(REMOVE_RECURSE \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_INCLUDEDIR}/ppokit\")")
install(DIRECTORY PPOKit/include/ppokit DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")

# --- Programs: imported under their own names ----------------------------------
set(PPOSTUDIO_PROGRAMS ppokit-run ppokit-new ppokit-codegen ppokit-artifact ppokit_graph_network)
if (PPOSTUDIO_BUILD_DISTRIBUTED)
    list(APPEND PPOSTUDIO_PROGRAMS ppokit-worker)
endif()
if (PPOSTUDIO_BUILD_DESKTOP)
    list(APPEND PPOSTUDIO_PROGRAMS ppokit-studio ppokit-viewer)
endif()
install(TARGETS ${PPOSTUDIO_PROGRAMS} EXPORT PPOStudioPrograms
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}" COMPONENT programs
    # The graph network library sits beside the programs.
    LIBRARY DESTINATION "${CMAKE_INSTALL_BINDIR}" COMPONENT programs
    # Its import library, on Windows: PPOKit::Host links it.
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT sdk_libraries)
install(EXPORT PPOStudioPrograms DESTINATION "${PPOSTUDIO_CMAKE_DIR}" COMPONENT programs)

# The runtime of Visual C++, beside the programs: a Windows without Visual Studio may not have it. The licence of
# Visual Studio allows it for the Release one only, so a Debug package needs Visual Studio.
if (PPOSTUDIO_PACKAGE AND MSVC AND CMAKE_BUILD_TYPE STREQUAL "Release")
    set(CMAKE_INSTALL_SYSTEM_RUNTIME_DESTINATION "${CMAKE_INSTALL_BINDIR}")
    set(CMAKE_INSTALL_SYSTEM_RUNTIME_COMPONENT programs)
    include(InstallRequiredSystemLibraries)
endif()

# --- CMake package ------------------------------------------------------------
configure_package_config_file(cmake/PPOStudioConfig.cmake.in
    "${CMAKE_BINARY_DIR}/install/PPOStudioConfig.cmake"
    INSTALL_DESTINATION "${PPOSTUDIO_CMAKE_DIR}")
# Only a new major version may break the SDK.
write_basic_package_version_file("${CMAKE_BINARY_DIR}/install/PPOStudioConfigVersion.cmake"
    VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(FILES
    "${CMAKE_BINARY_DIR}/install/PPOStudioConfig.cmake"
    "${CMAKE_BINARY_DIR}/install/PPOStudioConfigVersion.cmake"
    PPOKit/cmake/PPOKitTask.cmake
    PPOKit/cmake/TaskContract.cpp.in
    DESTINATION "${PPOSTUDIO_CMAKE_DIR}")

# --- Documentation (PPOSTUDIO_BUILD_DOCS) ---------------------------------------
if (PPOSTUDIO_BUILD_DOCS)
    install(DIRECTORY "${PPOSTUDIO_DOCS_OUTPUT}/html" DESTINATION "${PPOSTUDIO_DOC_DIR}")
endif()

# --- Licenses -----------------------------------------------------------------
foreach(_file LICENSE THIRD_PARTY_NOTICES.md)
    if (EXISTS "${PROJECT_SOURCE_DIR}/${_file}")
        install(FILES "${PROJECT_SOURCE_DIR}/${_file}" DESTINATION "${PPOSTUDIO_DOC_DIR}")
    endif()
endforeach()
foreach(_entry IN LISTS PPOSTUDIO_THIRD_PARTY_LICENSES)
    string(REPLACE "|" ";" _parts "${_entry}")
    list(GET _parts 0 _name)
    list(GET _parts 1 _file)
    string(REPLACE " " "_" _folder "${_name}")
    install(FILES "${_file}" DESTINATION "${PPOSTUDIO_DOC_DIR}/third_party/${_folder}")
endforeach()
# The OpenGL loader that raylib compiles into the desktop programs (glad) derives from the
# Khronos specification, under Apache-2.0: its text goes with them.
if (PPOSTUDIO_BUILD_DESKTOP)
    install(FILES licenses/Apache-2.0.txt DESTINATION "${PPOSTUDIO_DOC_DIR}/third_party/Khronos"
        RENAME LICENSE-2.0.txt)
endif()
