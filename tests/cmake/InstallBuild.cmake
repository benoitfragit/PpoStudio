# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# cmake -DBUILD=<build tree> -DPREFIX=<dir> -DCONFIG=<configuration> -P InstallBuild.cmake
# Installs the build tree under PREFIX for the tests that use PPOStudio as a newcomer does
# (PPOKitScaffoldBuildsAlone_*). An installation needs every program and library of the tree:
# after `cmake --build <build> --target <a few>`, the others are missing or older than the
# sources, and `cmake --install` fails or installs programs of two ages. So the tree is built
# first (nothing to do after a full build), then installed.
cmake_minimum_required(VERSION 3.21)
execute_process(COMMAND "${CMAKE_COMMAND}" --build "${BUILD}" --config "${CONFIG}"
    RESULT_VARIABLE result OUTPUT_VARIABLE printed ERROR_VARIABLE printed)
if (NOT result EQUAL 0)
    message(FATAL_ERROR "the build of ${BUILD} failed (${result}); nothing was installed:\n${printed}")
endif()
# Over a header of an older version, which the installation must not keep.
file(WRITE "${PREFIX}/include/ppokit/graph/of_an_older_version.hpp" "#error\n")
execute_process(COMMAND "${CMAKE_COMMAND}" --install "${BUILD}" --prefix "${PREFIX}" --config "${CONFIG}"
    RESULT_VARIABLE result OUTPUT_VARIABLE printed ERROR_VARIABLE printed)
if (NOT result EQUAL 0)
    message(FATAL_ERROR "the installation of ${BUILD} under ${PREFIX} failed (${result}):\n${printed}")
endif()
message(STATUS "built and installed under ${PREFIX}")
