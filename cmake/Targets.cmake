# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# What our programs and our DLLs have in common, said once.
include("${CMAKE_CURRENT_LIST_DIR}/Utf8Paths.cmake")

# ppostudio_program(<target>): a command line program, at the root of the build folder, where each one finds the others.
function(ppostudio_program target)
    ppokit_use_utf8_paths(${target})
    set_target_properties(${target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
endfunction()

# ppostudio_plugin(<target>): a DLL loaded by name when a program runs (an environment, a network, a Visualiseur).
# Only its C functions are exported; "lib" is not prepended, so the file is named like the target.
function(ppostudio_plugin target)
    set_target_properties(${target} PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON PREFIX "")
endfunction()
