# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# What belongs to no single product. The tests of a product are in its own folder.
add_subdirectory(support)
add_subdirectory(scaffold)
add_subdirectory(public_sdk)
add_subdirectory(integration)
add_subdirectory(fuzz)

# Every source and build file names its licence in its first lines.
ppokit_add_command_test(PPOKitLicenseHeaders
    COMMAND "${CMAKE_COMMAND}" -DSOURCE_DIR=${PROJECT_SOURCE_DIR}
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CheckLicenseHeaders.cmake")
if (Python3_FOUND)
    # And every CMakeLists.txt keeps the rules of AGENTS.md.
    ppokit_add_command_test(PPOKitCMakeRules
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake_rules.py")
endif()

ppokit_add_command_test(PPOKitEnvironmentCheck
    COMMAND "${CMAKE_COMMAND}" "-DRUNNER=$<TARGET_FILE:ppokit-run>" "-DGAME=$<TARGET_FILE:check_game_environment>"
        "-DTASK=${PPOKIT_TEST_FIXTURES}/tasks/check_game_task.json" "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/check game"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CheckEnvironment.cmake")

# --- Games written in Python: their test needs a Python with numpy, as those games do ----
if (Python3_FOUND)
    execute_process(COMMAND "${Python3_EXECUTABLE}" -c "import numpy" RESULT_VARIABLE _no_numpy OUTPUT_QUIET ERROR_QUIET)
endif()
if (Python3_FOUND AND _no_numpy EQUAL 0)
    ppokit_add_command_test(PPOKitPythonGames
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/python_games.py"
            --run "$<TARGET_FILE:ppokit-run>" --network "$<TARGET_FILE:ppokit_graph_network>")
else()
    message(WARNING "PPOKitPythonGames is not tested: no Python 3 with numpy (choose one with -DPython3_EXECUTABLE=...)")
endif()

ppokit_add_test(PPOKitCompetitionTests SOURCES competition.cpp LIBRARIES PPOKit::Engine)
if (Python3_FOUND AND PPOSTUDIO_BUILD_GAMES)
    set(_duel "${PROJECT_SOURCE_DIR}/examples/duel/project")
    ppokit_add_command_test(PPOKitDuel
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/competition.py" "$<TARGET_FILE:ppokit-run>" "${_duel}")
    # One training, whoever plays its environments: the threads of this computer, then real workers beside it.
    set(_collection "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/collection.py" "$<TARGET_FILE:ppokit-run>"
        "${PPOKIT_TEST_PONG}" "${_duel}" "${PPOKIT_TEST_SCAFFOLD_DIR}/team" "${PPOKIT_TEST_SCAFFOLD_DIR}/memory")
    ppokit_add_command_test(PPOKitCollectionTraining COMMAND ${_collection})
    if (PPOSTUDIO_BUILD_DISTRIBUTED)
        ppokit_add_command_test(PPOKitSharedTraining COMMAND ${_collection} "$<TARGET_FILE:ppokit-worker>")
        ppokit_add_command_test(PPOKitComputersCheck
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/computers_check.py" "$<TARGET_FILE:ppokit-run>"
                "$<TARGET_FILE:ppokit-worker>" "${PPOKIT_TEST_PONG}")
    endif()
endif()
