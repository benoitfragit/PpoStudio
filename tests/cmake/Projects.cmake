# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# ppokit_bind_task_contract reads task.json at configure time, before ppokit-new
# exists. Keep only that input and the fingerprints of the reference outputs.
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_CURRENT_BINARY_DIR)
    message(FATAL_ERROR "Generated test projects need a separate build directory. Use cmake -S . -B build.")
endif()

function(ppokit_test_project name template)
    set(reference "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/scaffold/${name}")
    set(project "${CMAKE_CURRENT_BINARY_DIR}/scaffold/${name}")
    set(arguments --template ${template})
    set(test PPOKitScaffold_${template})
    set(sources "${project}/environment.cpp")
    if(template STREQUAL "reach")
        set(arguments --curriculum)
        set(test PPOKitScaffold)
    elseif(template STREQUAL "task")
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
    foreach(entry IN LISTS entries)
        string(REGEX REPLACE "^[0-9a-f]+  " "" path "${entry}")
        list(APPEND outputs "${project}/${path}")
    endforeach()
    add_custom_command(OUTPUT ${outputs}
        COMMAND "${CMAKE_COMMAND}" -E rm -rf "${project}"
        COMMAND ppokit-new ${name} --into "${CMAKE_CURRENT_BINARY_DIR}/scaffold" ${arguments}
        DEPENDS ppokit-new "${manifest}"
        COMMENT "Generating ${name} with ppokit-new"
        VERBATIM)
    add_custom_target(generate_${name} DEPENDS ${outputs})
    add_test(NAME ${test} COMMAND "${CMAKE_COMMAND}" "-DPROJECT=${project}" "-DREFERENCE=${reference}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CompareScaffold.cmake")

    add_library(${name}_environment SHARED ${sources})
    add_dependencies(${name}_environment generate_${name})
    target_link_libraries(${name}_environment PRIVATE PPOKit::Core nlohmann_json::nlohmann_json)
    set_target_properties(${name}_environment PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
    ppokit_bind_task_contract(TARGET ${name}_environment TASK "${reference}/task.json" HEADER ${name}_layout.hpp)
    ppokit_register_program(${name}_environment)

    if(template STREQUAL "reach")
        return()
    endif()
    set(watchable ON)
    if(template STREQUAL "task")
        set(watchable OFF)
        # Nobody has read these files before their user: they compile without a warning, whatever the task names.
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND NOT MSVC)
            target_compile_options(${name}_environment PRIVATE -Wall -Wextra -Wshadow -Wconversion -Werror)
        endif()
    else()
        add_library(${name}_visualiser MODULE "${project}/visualiser.cpp")
        add_dependencies(${name}_visualiser generate_${name})
        target_link_libraries(${name}_visualiser PRIVATE PPOKit::ComponentSdk PPOKit::Live)
        set_target_properties(${name}_visualiser PROPERTIES CXX_VISIBILITY_PRESET hidden
            VISIBILITY_INLINES_HIDDEN ON PREFIX "")
        ppokit_register_program(${name}_visualiser)
    endif()
    add_test(NAME PPOKitScaffoldTrains_${template}
        COMMAND "${CMAKE_COMMAND}" -DRUNNER=$<TARGET_FILE:ppokit-run> -DWATCHABLE=${watchable}
            "-DPROJECT=${project}" "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/scaffold_trains_${template}" -DNAME=${name}
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/SmokeTrainScaffold.cmake")
endfunction()

set(_ppokit_reach "${CMAKE_CURRENT_BINARY_DIR}/scaffold/reach")
set(_reach_task "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/scaffold/reach/task.json")
ppokit_test_project(reach reach)
ppokit_test_project(pong_template pong)
ppokit_test_project(team team)
ppokit_test_project(memory memory)
ppokit_test_project(ship task)

# What ppokit-new prints after "Created": the lines to copy (CheckNextSteps.cmake).
add_test(NAME PPOKitNewNextSteps
    COMMAND "${CMAKE_COMMAND}" -DNEW=$<TARGET_FILE:ppokit-new> "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/next_steps"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CheckNextSteps.cmake")

# What a newcomer does with each template: the installed ppokit-new writes it, and the lines it
# prints build it from its own folder (BuildScaffoldAlone.cmake). The tests share one
# installation of this build, made first (InstallBuild.cmake: an installation needs every
# program and library, so what a build of a few targets left out or stale is built before).
# Not on Windows, where a second toolchain start per template costs minutes: the CI workflow
# runs the printed lines there, in PowerShell, on the reach and Pong templates.
if (PROJECT_IS_TOP_LEVEL AND NOT WIN32)
    set(_installed "${CMAKE_CURRENT_BINARY_DIR}/installed")
    add_test(NAME PPOKitInstalled
        COMMAND "${CMAKE_COMMAND}" "-DBUILD=${PROJECT_BINARY_DIR}" "-DPREFIX=${_installed}" -DCONFIG=$<CONFIG>
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/InstallBuild.cmake")
    # Alone, because it may link programs other tests run; long enough for the build of what was left out.
    set_tests_properties(PPOKitInstalled PROPERTIES FIXTURES_SETUP ppokit_installed RUN_SERIAL TRUE TIMEOUT 3600)
    foreach(_template reach pong team memory task)
        # reach learns in a second: its test also trains it until it keeps a BEST.
        set(_best)
        set(_start --template ${_template})
        if (_template STREQUAL "reach")
            set(_best -DBEST_WITHIN=100)
        elseif (_template STREQUAL "task")
            set(_start --task "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/scaffold/ship/task.json")
        endif()
        add_test(NAME PPOKitScaffoldBuildsAlone_${_template}
            COMMAND "${CMAKE_COMMAND}" "-DPREFIX=${_installed}" -DTEMPLATE=${_template} "-DSTART=${_start}"
                "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/scaffold_alone_${_template}" -DCONFIG=$<CONFIG>
                "-DSUFFIX=${CMAKE_SHARED_LIBRARY_SUFFIX}" "-DCOMPILER=${CMAKE_CXX_COMPILER}"
                "-DFLAGS=${CMAKE_CXX_FLAGS}" ${_best}
                -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/BuildScaffoldAlone.cmake")
        set_tests_properties(PPOKitScaffoldBuildsAlone_${_template} PROPERTIES FIXTURES_REQUIRED ppokit_installed)
    endforeach()
endif()
