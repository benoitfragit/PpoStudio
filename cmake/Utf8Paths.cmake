# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Windows: the narrow strings of a program (paths, command line) are UTF-8, as everywhere else. Without it, a
# home folder with letters outside the code page of the system makes std::filesystem::path::string() throw.
set(PPOKIT_UTF8_MANIFEST "${CMAKE_CURRENT_LIST_DIR}/Utf8CodePage.manifest")
function(ppokit_use_utf8_paths)
    if (MSVC)
        foreach (program IN LISTS ARGN)
            target_sources("${program}" PRIVATE "${PPOKIT_UTF8_MANIFEST}")
        endforeach()
    endif()
endfunction()
