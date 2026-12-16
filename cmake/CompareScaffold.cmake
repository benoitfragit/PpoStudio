# cmake -DGENERATOR=<ppokit-new> -DOUTPUT=<dir> -DEXPECTED=<tests/scaffold/reach> -P CompareScaffold.cmake
# Regenerates the "reach" project and fails when a file differs from the committed one
# (line endings aside: a Windows checkout may have converted them). The committed project
# shows a curriculum at work, so it is generated with its curriculum switched on.
#
# For another template, add -DNAME=<project name> -DTEMPLATE=<template> -DCURRICULUM=OFF:
# the committed project tests/scaffold/<NAME> is then what `ppokit-new <NAME> --template
# <TEMPLATE>` writes, with its curriculum switched off as a new project has it.
if (NOT DEFINED NAME)
    set(NAME reach)
endif()
if (NOT DEFINED CURRICULUM)
    set(CURRICULUM ON)
endif()
set(arguments ${NAME} --into "${OUTPUT}")
if (DEFINED TEMPLATE)
    list(APPEND arguments --template ${TEMPLATE})
endif()
if (CURRICULUM)
    list(APPEND arguments --curriculum)
endif()
string(REPLACE ";" " " command_line "ppokit-new ${arguments}")
string(REPLACE "${OUTPUT}" "tests/scaffold" command_line "${command_line}")
file(REMOVE_RECURSE "${OUTPUT}")
execute_process(COMMAND "${GENERATOR}" ${arguments} RESULT_VARIABLE result)
if (NOT result EQUAL 0)
    message(FATAL_ERROR "ppokit-new failed (${result})")
endif()
file(GLOB_RECURSE generated RELATIVE "${OUTPUT}/${NAME}" "${OUTPUT}/${NAME}/*" "${OUTPUT}/${NAME}/.*")
list(REMOVE_DUPLICATES generated)
foreach(name IN LISTS generated)
    file(READ "${OUTPUT}/${NAME}/${name}" made)
    if (NOT EXISTS "${EXPECTED}/${name}")
        message(FATAL_ERROR "tests/scaffold/${NAME}/${name} is missing: run ${command_line}")
    endif()
    file(READ "${EXPECTED}/${name}" committed)
    string(REPLACE "\r\n" "\n" committed "${committed}")
    if (NOT made STREQUAL committed)
        message(FATAL_ERROR "tests/scaffold/${NAME}/${name} differs from ppokit-new's output: "
            "regenerate it (${command_line}) or update the template")
    endif()
endforeach()
message(STATUS "tests/scaffold/${NAME} matches ppokit-new (${generated})")
