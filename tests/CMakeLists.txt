# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Shared C++ helpers are included as support/<name>.hpp.
include_directories("${CMAKE_CURRENT_SOURCE_DIR}")
set(_pong "${PROJECT_SOURCE_DIR}/examples/pong/project")
set(_pong_src "${PROJECT_SOURCE_DIR}/examples/pong/src")

set(_fixtures "${CMAKE_CURRENT_SOURCE_DIR}/fixtures")
include(cmake/Projects.cmake)
include(cmake/Support.cmake)
include(cmake/PublicSdk.cmake)
# From here on the tests also look inside the engine.
link_libraries(ppokit_engine)
include(cmake/Integration.cmake)
add_subdirectory(fuzz)

# Keep the suites beside their products. Register them after the shared test modules.
foreach(product PPOKit Studio Tools Viewer)
    add_subdirectory("${PROJECT_SOURCE_DIR}/${product}/tests" "${product}")
endforeach()

if (PPOSTUDIO_BUILD_DISTRIBUTED)
    add_subdirectory("${PROJECT_SOURCE_DIR}/Distributed/tests" Distributed)
endif()

add_executable(PPOKitCompetitionTests competition.cpp)
add_test(NAME PPOKitCompetitionTests COMMAND PPOKitCompetitionTests)
if (Python3_FOUND AND TARGET duel_environment)
    add_test(NAME PPOKitDuel COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/competition.py"
        "$<TARGET_FILE:ppokit-run>" "${PROJECT_SOURCE_DIR}/examples/duel/project")
endif()
# One training, whoever plays its environments: the threads of this computer, then real workers beside it.
if (Python3_FOUND AND TARGET duel_environment)
    set(_collection "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/collection.py" "$<TARGET_FILE:ppokit-run>"
        "${PROJECT_SOURCE_DIR}/examples/pong/project" "${PROJECT_SOURCE_DIR}/examples/duel/project"
        "${CMAKE_CURRENT_BINARY_DIR}/scaffold/team" "${CMAKE_CURRENT_BINARY_DIR}/scaffold/memory")
    add_test(NAME PPOKitCollectionTraining COMMAND ${_collection})
    if (PPOSTUDIO_BUILD_DISTRIBUTED)
        add_test(NAME PPOKitSharedTraining COMMAND ${_collection} "$<TARGET_FILE:ppokit-worker>")
        add_test(NAME PPOKitComputersCheck COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/computers_check.py"
            "$<TARGET_FILE:ppokit-run>" "$<TARGET_FILE:ppokit-worker>" "${PROJECT_SOURCE_DIR}/examples/pong/project")
    endif()
endif()
