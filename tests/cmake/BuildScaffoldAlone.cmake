# cmake -DPREFIX=<installed PPOStudio> -DTEMPLATE=<template> -DWORK=<dir> -DCONFIG=<configuration>
#       -DSUFFIX=<.so or .dll> [-DCOMPILER=<C++ compiler>] [-DBEST_WITHIN=<updates>]
#       -P BuildScaffoldAlone.cmake
# What a newcomer does: the installed ppokit-new writes a project, and the commands it prints
# are run as they are, in the folder it names. The project must build from its own folder
# without a CMake warning, with its libraries beside project.json, and train with the installed
# ppokit-run. The same folder must still build through add_subdirectory from the folder above.
# Only the configuration follows the tree (an installation holds one), and the compiler when given.
# With BEST_WITHIN, for a template that learns in a second: a training of that many updates must
# keep a BEST, which play and eval then select. The other templates show it in the CI workflow,
# after the training that already runs there.
cmake_minimum_required(VERSION 3.21)
set(name alone_${TEMPLATE})
set(project "${WORK}/${name}")
file(REMOVE_RECURSE "${WORK}")
file(MAKE_DIRECTORY "${WORK}")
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
if (NOT change STREQUAL "cd ${name}")
    message(FATAL_ERROR "the first line to copy must enter the project folder, not '${change}':\n${printed}")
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

run_copied("${configure}" configured ${compiler})
if (configured MATCHES "CMake [A-Za-z ]*Warning[^\n]* (at|in) CMakeLists.txt")
    message(FATAL_ERROR "CMake warns about the CMakeLists.txt of ${name}:\n${configured}")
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
execute_process(COMMAND "${PREFIX}/bin/ppokit-run" train --updates 1 --project "${project}"
    RESULT_VARIABLE result OUTPUT_VARIABLE trained ERROR_VARIABLE trained)
if (NOT result EQUAL 0 OR NOT trained MATCHES "update 1/1")
    message(FATAL_ERROR "the installed ppokit-run does not train ${name} (${result}):\n${trained}")
endif()

if (BEST_WITHIN)
    execute_process(COMMAND "${PREFIX}/bin/ppokit-run" train --fresh --updates ${BEST_WITHIN} --project "${project}"
        RESULT_VARIABLE result OUTPUT_VARIABLE trained ERROR_VARIABLE trained)
    if (NOT result EQUAL 0 OR NOT trained MATCHES "passed, new BEST")
        message(FATAL_ERROR "${BEST_WITHIN} updates of ${name} kept no BEST (${result}):\n${trained}")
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
