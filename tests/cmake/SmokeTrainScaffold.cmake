# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# cmake -DRUNNER=<ppokit-run> -DPROJECT=<build>/tests/scaffold/NAME -DWORK=<dir> -DNAME=<project name>
#       -DWATCHABLE=<ON when it has a world> -P SmokeTrainScaffold.cmake
# Trains the generated project in a private runtime folder for a few updates with the build's ppokit-run, then
# records an evaluation of its validation suite with its replay and its Decision X-ray: the
# libraries load, the task and the networks agree, the world can be replayed. The policy has
# learned nothing after three updates, so the suite's gates are not expected to pass: whether
# a template learns is measured by real trainings, not by this test.
# A project without a world has nothing to replay. It is one whose game is still empty: ppokit-run check
# plays it all the same, and names what is left to fill in.
set(UPDATES 3)
file(REMOVE_RECURSE "${WORK}")
file(COPY "${PROJECT}/" DESTINATION "${WORK}" FILES_MATCHING PATTERN "*.json" PATTERN "checkpoints" EXCLUDE)
execute_process(COMMAND "${RUNNER}" train --fresh --updates ${UPDATES} --project "${WORK}"
    RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE output)
if (NOT result EQUAL 0)
    message(FATAL_ERROR "ppokit-run train failed on ${NAME} (${result}):\n${output}")
endif()
if (NOT output MATCHES "update ${UPDATES}/${UPDATES}")
    message(FATAL_ERROR "ppokit-run train did not reach update ${UPDATES} on ${NAME}:\n${output}")
endif()
foreach(file latest.ppokit policy.ppokit metrics.jsonl)
    if (NOT EXISTS "${WORK}/checkpoints/${file}")
        message(FATAL_ERROR "training ${NAME} wrote no checkpoints/${file}:\n${output}")
    endif()
endforeach()
# A failed gate ends the evaluation with a non-zero code; a crash writes no report.
set(record)
set(records json)
if (WATCHABLE)
    set(record --replay --xray)
    list(APPEND records ppkr xray)
endif()
execute_process(COMMAND "${RUNNER}" eval ${record} --project "${WORK}" --suite ${NAME}_validation
    RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE output)
if (NOT output MATCHES "evaluation '${NAME}_validation' at update ${UPDATES}")
    message(FATAL_ERROR "ppokit-run eval did not evaluate ${NAME}_validation (${result}):\n${output}")
endif()
foreach(extension IN LISTS records)
    if (NOT EXISTS "${WORK}/checkpoints/evaluation_${NAME}_validation.${extension}")
        message(FATAL_ERROR "evaluating ${NAME} wrote no evaluation_${NAME}_validation.${extension}:\n${output}")
    endif()
endforeach()
if (NOT WATCHABLE)
    execute_process(COMMAND "${RUNNER}" check --project "${WORK}"
        RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE output)
    if (NOT result EQUAL 0 OR output MATCHES "Problem" OR NOT output MATCHES "angle  Never changed")
        message(FATAL_ERROR "ppokit-run check does not name what is left to fill in of ${NAME} (${result}):\n${output}")
    endif()
    message(STATUS "${NAME}: trained ${UPDATES} updates, evaluated, checked")
    return()
endif()
if (NOT output MATCHES "X-ray of [0-9]+ records \\(verified\\)")
    message(FATAL_ERROR "the Decision X-ray of ${NAME} is not verified:\n${output}")
endif()
message(STATUS "${NAME}: trained ${UPDATES} updates, evaluated, replay and X-ray recorded")
