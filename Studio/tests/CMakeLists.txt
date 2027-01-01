# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
add_subdirectory(support)
foreach (folder analysis documents project training)
    add_subdirectory(editor/${folder})
endforeach()
if (PPOSTUDIO_BUILD_DESKTOP)
    add_subdirectory(ui)
endif()
