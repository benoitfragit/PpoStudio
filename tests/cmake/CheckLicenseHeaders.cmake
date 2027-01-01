# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# cmake -DSOURCE_DIR=<PPOStudio sources> -P CheckLicenseHeaders.cmake
# Every source and build file, templates and examples included, starts with the two SPDX lines.
# JSON files and images cannot hold them: LICENSE covers them.
cmake_minimum_required(VERSION 3.21)
set(files "${SOURCE_DIR}/CMakeLists.txt")
foreach(folder PPOKit Studio Viewer Tools Distributed cmake docs examples tests)
    foreach(pattern *.cpp *.hpp *.h *.c *.py *.cmake *.in CMakeLists.txt)
        file(GLOB_RECURSE found "${SOURCE_DIR}/${folder}/${pattern}")
        list(APPEND files ${found})
    endforeach()
endforeach()
set(missing)
set(count 0)
foreach(path IN LISTS files)
    file(RELATIVE_PATH name "${SOURCE_DIR}" "${path}")
    # What an example wrote when it was built in place.
    if (name MATCHES "/(build[^/]*|checkpoints)/")
        continue()
    endif()
    math(EXPR count "${count} + 1")
    file(READ "${path}" start LIMIT 300)
    if (NOT start MATCHES "SPDX-FileCopyrightText: 2026 benoitfragit" OR
        NOT start MATCHES "SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0")
        list(APPEND missing "${name}")
    endif()
endforeach()
if (count LESS 300)
    message(FATAL_ERROR "Only ${count} files found in ${SOURCE_DIR}")
endif()
if (missing)
    list(JOIN missing "\n  " text)
    message(FATAL_ERROR "Without the two licence lines:\n  ${text}")
endif()
message(STATUS "${count} files name their licence")
