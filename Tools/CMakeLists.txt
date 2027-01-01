# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
add_subdirectory(signals)
add_subdirectory(export)
add_subdirectory(xray)
add_subdirectory(new)
add_subdirectory(artifact)
add_subdirectory(codegen)
add_subdirectory(run)
if (PPOSTUDIO_BUILD_TESTS)
    add_subdirectory(tests)
endif()
