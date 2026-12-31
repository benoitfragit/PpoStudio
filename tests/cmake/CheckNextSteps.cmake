# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# cmake -DNEW=<ppokit-new> -DWORK=<dir> -P CheckNextSteps.cmake
# What ppokit-new prints after "Created": the lines a newcomer copies, with the name of the
# folder, the same on every system. This ppokit-new runs from the build tree, so the
# installation is a placeholder; BuildScaffoldAlone.cmake runs the lines of an installed one.
cmake_minimum_required(VERSION 3.21)
file(REMOVE_RECURSE "${WORK}")
file(MAKE_DIRECTORY "${WORK}")

function(expect_steps name arguments expected)
    execute_process(COMMAND "${NEW}" ${name} ${arguments} WORKING_DIRECTORY "${WORK}"
        RESULT_VARIABLE result OUTPUT_VARIABLE printed ERROR_VARIABLE printed)
    string(REPLACE "\r\n" "\n" printed "${printed}")
    if (NOT result EQUAL 0 OR NOT printed STREQUAL expected)
        message(FATAL_ERROR "ppokit-new ${name} ${arguments} (${result}) printed:\n${printed}\nexpected:\n${expected}")
    endif()
endfunction()

set(configure "cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=\"<where PPOStudio is installed>\"")
expect_steps(my_game "" "Created my_game.
Next:
  1. build it once (it builds my_game_environment):
       cd \"my_game\"
       ${configure}
       cmake --build build --config Release
  2. open the folder in ppokit-studio: Train, Evaluate, Play
     or stay in the terminal:
       ppokit-run train --project .
See my_game/README.md to make it your own task.
")
# The line of step 2 is the one of the project's README.md: the updates and the history of the
# studio's Train, so that the Time machine has snapshots whichever way the project was trained.
expect_steps(my_pong "--template;pong" "Created my_pong.
Next:
  1. build it once (it builds my_pong_environment and my_pong_visualiser):
       cd \"my_pong\"
       ${configure}
       cmake --build build --config Release
  2. open the folder in ppokit-studio: Train, Evaluate, Play
     or stay in the terminal:
       ppokit-run train --project . --updates 800 --until-passed my_pong_validation --history-every 10
See my_pong/README.md to make it your own task.
")
# With its curriculum switched on, a training ends with the last stage: --until-passed would stop in the first.
expect_steps(my_squad "--template;team;--curriculum" "Created my_squad.
Next:
  1. build it once (it builds my_squad_environment and my_squad_visualiser):
       cd \"my_squad\"
       ${configure}
       cmake --build build --config Release
  2. open the folder in ppokit-studio: Train, Evaluate, Play
     or stay in the terminal:
       ppokit-run train --project . --until-curriculum --history-every 10
See my_squad/README.md to make it your own task.
")
file(READ "${WORK}/my_squad/README.md" readme)
if (NOT readme MATCHES "\nppokit-run train --project \\. --until-curriculum --history-every 10\n" OR readme MATCHES "until-passed")
    message(FATAL_ERROR "the README of a project created with --curriculum must give the line ppokit-new printed:\n${readme}")
endif()

# Around a task of one's own the game comes first: the project is worth training once task.cpp is written.
set(task "${CMAKE_CURRENT_LIST_DIR}/../fixtures/scaffold/ship/task.json")
expect_steps(my_ship "--task;${task}" "Created my_ship.
Next:
  1. write the game: fill in my_ship/task.cpp
  2. build it once (it builds my_ship_environment):
       cd \"my_ship\"
       ${configure}
       cmake --build build --config Release
  3. open the folder in ppokit-studio: Train, Evaluate, Play
     or stay in the terminal:
       ppokit-run train --project .
See my_ship/README.md for each of these steps.
")

# expect_refusal(<arguments> <what is said>): nothing is written, and what is wrong is not lost above the whole usage.
function(expect_refusal arguments said)
    execute_process(COMMAND "${NEW}" refused ${arguments} WORKING_DIRECTORY "${WORK}"
        RESULT_VARIABLE result OUTPUT_VARIABLE printed ERROR_VARIABLE printed)
    string(FIND "${printed}" "${said}" found)
    if (result EQUAL 0 OR found EQUAL -1 OR printed MATCHES "Usage:" OR EXISTS "${WORK}/refused")
        message(FATAL_ERROR "ppokit-new refused ${arguments} (${result}) must say '${said}', without its usage:\n${printed}")
    endif()
endfunction()
expect_refusal("--task;${task};--template;pong" "--task starts from your own task: it takes no --template")
expect_refusal("--task;${task};--curriculum" "--task starts from your own task: it takes no --curriculum")
expect_refusal("--task" "unknown argument '--task'")
expect_refusal("--task" "ppokit-new --help")
expect_refusal("--template;chess" "'chess' is not a template")
expect_refusal("--task;missing.json" "missing.json: cannot open the file")
file(WRITE "${WORK}/not_a_task.json" "{}")
expect_refusal("--task;not_a_task.json" "not_a_task.json: schema: expected")
# An empty variable of the shell is a mistake, not a request for the default template.
execute_process(COMMAND "${NEW}" refused --task "" WORKING_DIRECTORY "${WORK}"
    RESULT_VARIABLE result OUTPUT_VARIABLE printed ERROR_VARIABLE printed)
if (result EQUAL 0 OR NOT printed MATCHES "--task needs the path of your task.json" OR EXISTS "${WORK}/refused")
    message(FATAL_ERROR "ppokit-new refused --task \"\" (${result}) must ask for a file:\n${printed}")
endif()
# What another program writes can be given as it comes: it is read once.
if (EXISTS "/dev/stdin")
    execute_process(COMMAND "${CMAKE_COMMAND}" -E cat "${task}" COMMAND "${NEW}" my_piped --task /dev/stdin
        WORKING_DIRECTORY "${WORK}" RESULT_VARIABLE result OUTPUT_VARIABLE printed ERROR_VARIABLE printed)
    file(SHA256 "${task}" given)
    if (NOT result EQUAL 0)
        message(FATAL_ERROR "ppokit-new must read a task from a pipe (${result}):\n${printed}")
    endif()
    file(SHA256 "${WORK}/my_piped/task.json" written)
    if (NOT written STREQUAL given)
        message(FATAL_ERROR "the task.json read from a pipe is not the one given")
    endif()
endif()

# A path is always between double quotes, which bash, PowerShell and cmd read the same way:
# a space, a parenthesis or an & in it would otherwise split the line or end it.
foreach(into "my projects" "games(old)" "R&D")
    string(MAKE_C_IDENTIFIER "in_${into}" name)
    string(TOLOWER "${name}" name)
    execute_process(COMMAND "${NEW}" ${name} --into "${into}" WORKING_DIRECTORY "${WORK}"
        RESULT_VARIABLE result OUTPUT_VARIABLE printed ERROR_VARIABLE printed)
    string(REPLACE "\r\n" "\n" printed "${printed}")
    string(REPLACE "\\" "/" printed "${printed}")
    string(FIND "${printed}" "\n       cd \"${into}/${name}\"\n" quoted)
    if (NOT result EQUAL 0 OR quoted EQUAL -1)
        message(FATAL_ERROR "ppokit-new --into \"${into}\" (${result}) printed:\n${printed}")
    endif()
endforeach()
message(STATUS "ppokit-new prints the commands to copy")
