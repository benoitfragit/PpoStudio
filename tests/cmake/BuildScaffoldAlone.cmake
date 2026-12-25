# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# cmake -DPREFIX=<installed PPOStudio> -DTEMPLATE=<template> -DWORK=<dir> -DCONFIG=<configuration>
#       -DSUFFIX=<.so or .dll> [-DCOMPILER=<C++ compiler>] [-DBEST_WITHIN=<updates>]
#       -P BuildScaffoldAlone.cmake
# What a newcomer does: the installed ppokit-new writes a project, and the commands it prints
# are run as they are, in the folder it names. The project must build from its own folder
# without any CMake warning, with its libraries beside project.json (again after one was
# removed), and train with the installed ppokit-run. Its README.md must give the same commands,
# with the installation. The same folder must still build through add_subdirectory from the
# folder above. Only the configuration follows the tree (an installation holds one), and the
# compiler when given.
# With BEST_WITHIN, for a template that learns in a second: the training line ppokit-new prints
# is run as it is, must keep a BEST within that many updates, which play and eval then select,
# and must end with the lines that evaluate and play the agent, run as they are too. The other
# templates show it in the CI workflow, after the training that already runs there.
cmake_minimum_required(VERSION 3.21)
set(name alone_${TEMPLATE})
set(project "${WORK}/${name}")
file(REMOVE_RECURSE "${WORK}")
file(MAKE_DIRECTORY "${WORK}")
# The project keeps to the public headers: it must build without what they still bring to 1.x programs.
set(ENV{CXXFLAGS} "$ENV{CXXFLAGS} -DPPOKIT_PUBLIC_ONLY")
set(compiler)
if (COMPILER)
    set(compiler "-DCMAKE_CXX_COMPILER=${COMPILER}")
endif()

execute_process(COMMAND "${PREFIX}/bin/ppokit-new" ${name} --template ${TEMPLATE} WORKING_DIRECTORY "${WORK}"
    RESULT_VARIABLE result OUTPUT_VARIABLE printed ERROR_VARIABLE printed)
if (NOT result EQUAL 0)
    message(FATAL_ERROR "ppokit-new ${name} --template ${TEMPLATE} failed (${result}):\n${printed}")
endif()
string(REPLACE "\r\n" "\n" printed "${printed}")
string(REGEX MATCHALL "\n +(cd|cmake) [^\n]*" copied "${printed}")
list(TRANSFORM copied STRIP)
list(LENGTH copied count)
if (NOT count EQUAL 3)
    message(FATAL_ERROR "ppokit-new must print three lines to copy (cd, configure, build):\n${printed}")
endif()
list(GET copied 0 change)
list(GET copied 1 configure)
list(GET copied 2 build)
if (NOT change STREQUAL "cd \"${name}\"")
    message(FATAL_ERROR "the first line to copy must enter the project folder, quoted, not '${change}':\n${printed}")
endif()
string(FIND "${configure}" "-DCMAKE_PREFIX_PATH=\"${PREFIX}\"" named)
if (named EQUAL -1)
    message(FATAL_ERROR "the installed ppokit-new must name its installation ${PREFIX}, not '${configure}'")
endif()

# Runs one printed cmake line in the project folder; `output` receives what it printed.
function(run_copied line output)
    string(REPLACE "Release" "${CONFIG}" line "${line}")
    separate_arguments(arguments NATIVE_COMMAND "${line}")
    list(POP_FRONT arguments)
    execute_process(COMMAND "${CMAKE_COMMAND}" ${arguments} ${ARGN} WORKING_DIRECTORY "${project}"
        RESULT_VARIABLE result OUTPUT_VARIABLE printed ERROR_VARIABLE printed)
    if (NOT result EQUAL 0)
        message(FATAL_ERROR "'${line}' failed in ${project} (${result}):\n${printed}")
    endif()
    set(${output} "${printed}" PARENT_SCOPE)
endfunction()

# The README of the project gives the two commands as they were printed, with the installation.
file(READ "${project}/README.md" readme)
foreach(line IN ITEMS "${configure}" "${build}")
    string(FIND "${readme}" "\n${line}\n" given)
    if (given EQUAL -1)
        message(FATAL_ERROR "the README.md of ${name} must give '${line}' as ppokit-new printed it")
    endif()
endforeach()

run_copied("${configure}" configured ${compiler})
# Neither about its CMakeLists.txt nor about a package file of the installation (eight lines
# "for project developers" used to come from RLtoolsConfig.cmake at every configure).
if (configured MATCHES "CMake [A-Za-z ]*Warning")
    message(FATAL_ERROR "CMake warns when ${name} is configured with the printed line:\n${configured}")
endif()
# Silencing that file must leave the project's own setting of developer warnings as it was: unset.
file(STRINGS "${project}/build/CMakeCache.txt" switched REGEX "^CMAKE_SUPPRESS_DEVELOPER_WARNINGS")
if (switched)
    message(FATAL_ERROR "configuring ${name} changed its developer warnings: ${switched}")
endif()
# Visual Studio takes the configuration from the build line, not from CMAKE_BUILD_TYPE: the same
# line must not warn there either. Ninja Multi-Config stands for it, where Ninja is installed.
find_program(ninja NAMES ninja ninja-build)
if (ninja)
    string(REPLACE "-B build" "-B \"${WORK}/multi\" -G \"Ninja Multi-Config\"" several "${configure}")
    run_copied("${several}" configured ${compiler})
    if (configured MATCHES "CMake [A-Za-z ]*Warning")
        message(FATAL_ERROR "CMake warns when ${name} is configured for a generator like Visual Studio:\n${configured}")
    endif()
endif()
run_copied("${build}" built)

set(libraries ${name}_environment ppokit_graph_network)
if (EXISTS "${project}/visualiser.cpp")
    list(APPEND libraries ${name}_visualiser)
endif()
foreach(library IN LISTS libraries)
    if (NOT EXISTS "${project}/${library}${SUFFIX}")
        message(FATAL_ERROR "the build of ${name} left no ${library}${SUFFIX} beside project.json:\n${built}")
    endif()
endforeach()
# A copy that went missing (a cleaned folder, a git checkout elsewhere) comes back with the
# build line alone, although nothing is compiled or linked again.
foreach(library IN LISTS libraries)
    file(REMOVE "${project}/${library}${SUFFIX}")
endforeach()
run_copied("${build}" rebuilt)
foreach(library IN LISTS libraries)
    if (NOT EXISTS "${project}/${library}${SUFFIX}")
        message(FATAL_ERROR "a second build of ${name} did not copy ${library}${SUFFIX} back beside project.json:\n${rebuilt}")
    endif()
endforeach()
if (rebuilt MATCHES "Linking")
    message(FATAL_ERROR "the second build of ${name} was meant to have nothing to link:\n${rebuilt}")
endif()

execute_process(COMMAND "${PREFIX}/bin/ppokit-run" train --updates 1 --project "${project}"
    RESULT_VARIABLE result OUTPUT_VARIABLE trained ERROR_VARIABLE trained)
if (NOT result EQUAL 0 OR NOT trained MATCHES "update 1/1")
    message(FATAL_ERROR "the installed ppokit-run does not train ${name} (${result}):\n${trained}")
endif()
# A new project says nothing of a curriculum nobody asked for, nor of how its updates are counted.
if (trained MATCHES "Curriculum switched off" OR trained MATCHES "budget ")
    message(FATAL_ERROR "the first training of ${name} prints lines that tell a newcomer nothing:\n${trained}")
endif()

# Runs a printed ppokit-run line in the project folder, with the installed program; `output` receives what it printed.
function(run_printed line output)
    separate_arguments(arguments NATIVE_COMMAND "${line}")
    list(POP_FRONT arguments program)
    if (NOT program STREQUAL "ppokit-run")
        message(FATAL_ERROR "'${line}' was meant to be a ppokit-run line")
    endif()
    execute_process(COMMAND "${PREFIX}/bin/ppokit-run" ${arguments} WORKING_DIRECTORY "${project}"
        RESULT_VARIABLE result OUTPUT_VARIABLE printed ERROR_VARIABLE printed)
    if (NOT result EQUAL 0)
        message(FATAL_ERROR "'${line}' failed in ${project} (${result}):\n${printed}")
    endif()
    string(REPLACE "\r\n" "\n" printed "${printed}")
    set(${output} "${printed}" PARENT_SCOPE)
endfunction()

if (BEST_WITHIN)
    # The training line of step 2, as printed, from a project that starts over.
    string(REGEX MATCH "\n +(ppokit-run train [^\n]*)" train "${printed}")
    set(train "${CMAKE_MATCH_1}")
    if (NOT train)
        message(FATAL_ERROR "ppokit-new must print the line that trains ${name}:\n${printed}")
    endif()
    file(REMOVE_RECURSE "${project}/checkpoints")
    run_printed("${train}" trained)
    if (NOT trained MATCHES "update ${BEST_WITHIN}/${BEST_WITHIN}" OR NOT trained MATCHES "passed, new BEST")
        message(FATAL_ERROR "'${train}' kept no BEST within ${BEST_WITHIN} updates of ${name}:\n${trained}")
    endif()
    # A finished training ends with what to do next: the lines that evaluate and play the agent, which work as printed.
    string(REGEX MATCH "\nNext:\n  evaluate it:  (ppokit-run eval [^\n]*)\n  play it:      (ppokit-run play [^\n]*)\n$" next "${trained}")
    set(evaluate "${CMAKE_MATCH_1}")
    set(play "${CMAKE_MATCH_2}")
    if (NOT next)
        message(FATAL_ERROR "the training of ${name} must end with the lines that evaluate and play it:\n${trained}")
    endif()
    run_printed("${evaluate}" evaluated)
    run_printed("${play}" played)
    # Two lines name the model; nothing follows "update N" for a task without contract name.
    if (NOT evaluated MATCHES "passed" OR NOT played MATCHES "\nSHA-256 [0-9a-f]+  update ${BEST_WITHIN}\nPolicy "
        OR NOT played MATCHES "mean return over")
        message(FATAL_ERROR "the lines printed after the training of ${name} do not evaluate and play it:\n${evaluated}\n${played}")
    endif()
    foreach(file policy.ppokit training.ppokit)
        if (NOT EXISTS "${project}/checkpoints/best/${file}")
            message(FATAL_ERROR "the BEST of ${name} has no checkpoints/best/${file}:\n${trained}")
        endif()
    endforeach()
    # play selects the BEST by default once there is one; eval does with --best.
    foreach(command "play;--episodes;1" "eval;--best")
        execute_process(COMMAND "${PREFIX}/bin/ppokit-run" ${command} --project "${project}"
            RESULT_VARIABLE result OUTPUT_VARIABLE selected ERROR_VARIABLE selected)
        if (NOT result EQUAL 0 OR NOT selected MATCHES "Model BEST ")
            message(FATAL_ERROR "ppokit-run ${command} does not select the BEST of ${name} (${result}):\n${selected}")
        endif()
    endforeach()
endif()

# Projects made by an older ppokit-new are built from the folder above; that way must keep working.
file(WRITE "${WORK}/CMakeLists.txt" "cmake_minimum_required(VERSION 3.21)
project(Above LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(PPOStudio CONFIG REQUIRED)
add_subdirectory(${name})
")
execute_process(COMMAND "${CMAKE_COMMAND}" -S "${WORK}" -B "${WORK}/above" -DCMAKE_BUILD_TYPE=${CONFIG}
        "-DCMAKE_PREFIX_PATH=${PREFIX}" ${compiler}
    RESULT_VARIABLE result OUTPUT_VARIABLE above ERROR_VARIABLE above)
if (NOT result EQUAL 0 OR above MATCHES "CMake [A-Za-z ]*Warning[^\n]* (at|in) (${name}/)?CMakeLists.txt")
    message(FATAL_ERROR "add_subdirectory(${name}) from the folder above no longer configures cleanly (${result}):\n${above}")
endif()
message(STATUS "${name}: built from its own folder with the printed commands, trained, and still a subdirectory")
