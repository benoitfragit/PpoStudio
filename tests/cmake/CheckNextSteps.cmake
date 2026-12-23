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
       cd my_game
       ${configure}
       cmake --build build --config Release
  2. open the folder in ppokit-studio: Train, Evaluate, Play
     or stay in the terminal: ppokit-run train --project .
See my_game/README.md to make it your own task.
")
expect_steps(my_pong "--template;pong" "Created my_pong.
Next:
  1. build it once (it builds my_pong_environment and my_pong_visualiser):
       cd my_pong
       ${configure}
       cmake --build build --config Release
  2. open the folder in ppokit-studio: Train, Evaluate, Play
     or stay in the terminal: ppokit-run train --project . --until-passed my_pong_validation --updates 2000
See my_pong/README.md to make it your own task.
")

# A folder with a space is quoted where a shell would split it.
execute_process(COMMAND "${NEW}" my_team --template team --into "my projects" WORKING_DIRECTORY "${WORK}"
    RESULT_VARIABLE result OUTPUT_VARIABLE printed ERROR_VARIABLE printed)
if (NOT result EQUAL 0 OR NOT printed MATCHES "\n       cd \"my projects[/\\\\]my_team\"\r?\n")
    message(FATAL_ERROR "ppokit-new --into \"my projects\" (${result}) printed:\n${printed}")
endif()
message(STATUS "ppokit-new prints the commands to copy")
