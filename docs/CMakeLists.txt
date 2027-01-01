# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Doxygen: technical pages and the reference of the installed headers.
find_package(Doxygen REQUIRED)
configure_file(Doxyfile.in "${CMAKE_BINARY_DIR}/Doxyfile" @ONLY)
add_custom_target(docs ALL
    COMMAND Doxygen::doxygen "${CMAKE_BINARY_DIR}/Doxyfile"
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
    COMMENT "Generating the HTML documentation"
    VERBATIM)
