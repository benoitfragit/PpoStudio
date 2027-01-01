# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# The projects of ppokit-new: written during the build, compared with their reference, built and trained.
# ppokit_bind_task_contract reads task.json at configure time, before ppokit-new
# exists. Keep only that input and the fingerprints of the reference outputs.
function(ppokit_test_project name template)
    set(reference "${PPOKIT_TEST_FIXTURES}/scaffold/${name}")
    set(project "${PPOKIT_TEST_SCAFFOLD_DIR}/${name}")
    set(arguments --template ${template})
    set(test PPOKitScaffold_${template})
    set(sources "${project}/environment.cpp")
    if (template STREQUAL "reach")
        set(arguments --curriculum)
        set(test PPOKitScaffold)
    elseif (template STREQUAL "task")
        # Not a template: the project around a task of one's own, whose game is still empty.
        set(arguments --task "${reference}/task.json")
        list(APPEND sources "${project}/task.cpp")
    endif()

    # Build the actual generator output. A single rule owns all files, including
    # the headers shared by the environment, its view and the Reach test doubles.
    set(manifest "${reference}/files.sha256")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${manifest}")
    file(STRINGS "${manifest}" entries)
    set(outputs)
    foreach (entry IN LISTS entries)
        string(REGEX REPLACE "^[0-9a-f]+  " "" path "${entry}")
        list(APPEND outputs "${project}/${path}")
    endforeach()
    add_custom_command(OUTPUT ${outputs}
        COMMAND "${CMAKE_COMMAND}" -E rm -rf "${project}"
        COMMAND ppokit-new ${name} --into "${PPOKIT_TEST_SCAFFOLD_DIR}" ${arguments}
        DEPENDS ppokit-new "${manifest}"
        COMMENT "Generating ${name} with ppokit-new"
        VERBATIM)
    add_custom_target(generate_${name} DEPENDS ${outputs})
    ppokit_add_command_test(${test} COMMAND "${CMAKE_COMMAND}" "-DPROJECT=${project}" "-DREFERENCE=${reference}"
        -P "${PPOKIT_TEST_DIR}/cmake/CompareScaffold.cmake")

    add_library(${name}_environment SHARED ${sources})
    add_dependencies(${name}_environment generate_${name})
    target_link_libraries(${name}_environment PRIVATE PPOKit::Core nlohmann_json::nlohmann_json)
    ppostudio_plugin(${name}_environment)
    ppokit_bind_task_contract(TARGET ${name}_environment TASK "${reference}/task.json" HEADER ${name}_layout.hpp)
    ppokit_register_program(${name}_environment)

    if (template STREQUAL "reach")
        return()
    endif()
    set(watchable ON)
    if (template STREQUAL "task")
        set(watchable OFF)
        # Nobody has read these files before their user: they compile without a warning, whatever the task names.
        if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND NOT MSVC)
            target_compile_options(${name}_environment PRIVATE -Wall -Wextra -Wmissing-field-initializers -Wshadow -Wconversion -Werror)
        endif()
    else()
        add_library(${name}_visualiser MODULE "${project}/visualiser.cpp")
        add_dependencies(${name}_visualiser generate_${name})
        target_link_libraries(${name}_visualiser PRIVATE PPOKit::ComponentSdk PPOKit::Live)
        ppostudio_plugin(${name}_visualiser)
        ppokit_register_program(${name}_visualiser)
    endif()
    ppokit_add_command_test(PPOKitScaffoldTrains_${template}
        COMMAND "${CMAKE_COMMAND}" -DRUNNER=$<TARGET_FILE:ppokit-run> -DWATCHABLE=${watchable}
            "-DPROJECT=${project}" "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/trains_${template}" -DNAME=${name}
            -P "${PPOKIT_TEST_DIR}/cmake/SmokeTrainScaffold.cmake")
endfunction()

ppokit_test_project(reach reach)
ppokit_test_project(pong_template pong)
ppokit_test_project(team team)
ppokit_test_project(memory memory)
ppokit_test_project(ship task)

# What ppokit-new prints after "Created": the lines to copy (CheckNextSteps.cmake).
ppokit_add_command_test(PPOKitNewNextSteps
    COMMAND "${CMAKE_COMMAND}" -DNEW=$<TARGET_FILE:ppokit-new> "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/next_steps"
        -P "${PPOKIT_TEST_DIR}/cmake/CheckNextSteps.cmake")

# What a newcomer does with each template: the installed ppokit-new writes it, and the lines it
# prints build it from its own folder (BuildScaffoldAlone.cmake). The tests share one
# installation of this build, made first (InstallBuild.cmake: an installation needs every
# program and library, so what a build of a few targets left out or stale is built before).
if (PPOKIT_TEST_INSTALLATION)
    # Alone, because it may link programs other tests run; long enough for the build of what was left out.
    ppokit_add_command_test(PPOKitInstalled
        COMMAND "${CMAKE_COMMAND}" "-DBUILD=${PROJECT_BINARY_DIR}" "-DPREFIX=${PPOKIT_TEST_INSTALLED_DIR}" -DCONFIG=$<CONFIG>
            -P "${PPOKIT_TEST_DIR}/cmake/InstallBuild.cmake"
        TIMEOUT 3600)
    set_tests_properties(PPOKitInstalled PROPERTIES FIXTURES_SETUP ppokit_installed RUN_SERIAL TRUE)
    foreach (_template reach pong team memory task)
        # reach learns in a second: its test also trains it until it keeps a BEST.
        set(_best)
        set(_start --template ${_template})
        if (_template STREQUAL "reach")
            set(_best -DBEST_WITHIN=100)
        elseif (_template STREQUAL "task")
            set(_start --task "${PPOKIT_TEST_FIXTURES}/scaffold/ship/task.json")
        endif()
        ppokit_add_command_test(PPOKitScaffoldBuildsAlone_${_template}
            COMMAND "${CMAKE_COMMAND}" "-DPREFIX=${PPOKIT_TEST_INSTALLED_DIR}" -DTEMPLATE=${_template} "-DSTART=${_start}"
                "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/alone_${_template}" -DCONFIG=$<CONFIG>
                "-DSUFFIX=${CMAKE_SHARED_LIBRARY_SUFFIX}" "-DCOMPILER=${CMAKE_CXX_COMPILER}"
                "-DFLAGS=${CMAKE_CXX_FLAGS}" ${_best}
                -P "${PPOKIT_TEST_DIR}/cmake/BuildScaffoldAlone.cmake")
        set_tests_properties(PPOKitScaffoldBuildsAlone_${_template} PROPERTIES FIXTURES_REQUIRED ppokit_installed)
    endforeach()
endif()
