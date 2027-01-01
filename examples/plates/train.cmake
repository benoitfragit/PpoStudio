# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Run only through the plates_train target. Keep the project's settings and checkpoints untouched.
cmake_minimum_required(VERSION 3.21)
set(src "${CMAKE_CURRENT_LIST_DIR}")
set(work "${CMAKE_CURRENT_BINARY_DIR}/learning")
foreach(setting DEMOS IMITATION_UPDATES PPO_UPDATES)
    if(NOT "${${setting}}" MATCHES "^[1-9][0-9]*$")
        message(FATAL_ERROR "PLATES_${setting} must be a positive integer.")
    endif()
endforeach()
if(EXISTS "${src}/data" OR IS_SYMLINK "${src}/data")
    message(FATAL_ERROR "This lesson uses generated plates. Use a copy without a data folder.")
endif()
file(LOCK "${CMAKE_CURRENT_BINARY_DIR}/plates-train.lock" TIMEOUT 0)
if(EXISTS "${work}" OR IS_SYMLINK "${work}")
    message(FATAL_ERROR "${work} already exists. Choose a new build folder to train again.")
endif()

# Use a private manifest so --fresh can only archive this run's own imitation checkpoint.
file(MAKE_DIRECTORY "${work}/eval")
file(WRITE "${work}/run.json" [=[
{
  "schema": "ppokit.project/1",
  "name": "plates",
  "libraries": { "environment": "plates_environment", "network": "ppokit_graph_network" }
}
]=])
file(COPY "${NETWORK}" "${ENVIRONMENT}" "${VIEW}" "${src}/task.json" "${src}/network.json" DESTINATION "${work}")
file(COPY_FILE "${src}/learning/imitation.json" "${work}/training.json")
file(COPY "${src}/eval/plates_validation.json" "${src}/learning/plates_generated.json" DESTINATION "${work}/eval")

function(run command)
    execute_process(COMMAND "${RUNNER}" "${command}" --project "${work}/run.json" ${ARGN}
        COMMAND_ERROR_IS_FATAL ANY)
endfunction()

# A graceful stop may return success with an intermediate checkpoint.
function(learn name updates)
    run(train --updates "${updates}" --threads 3 ${ARGN})
    file(READ "${work}/checkpoints/generation.json" generation)
    string(JSON completed GET "${generation}" update)
    string(JSON expected GET "${generation}" policy_sha256)
    set(policy "${work}/${name}.ppokit")
    file(COPY_FILE "${work}/checkpoints/policy.ppokit" "${policy}.tmp")
    file(SHA256 "${policy}.tmp" actual)
    if(NOT completed EQUAL updates OR NOT actual STREQUAL expected)
        file(REMOVE "${policy}.tmp")
        message(FATAL_ERROR "Incomplete ${name} checkpoint. Stopped before publishing the policy.")
    endif()
    file(RENAME "${policy}.tmp" "${policy}" NO_REPLACE RESULT result)
    # Some CMake versions implement NO_REPLACE with a hard link and keep the original name.
    file(REMOVE "${policy}.tmp")
    if(NOT result STREQUAL "0")
        message(FATAL_ERROR "Could not publish ${policy} (${result}).")
    endif()
endfunction()

run(demonstrate --seed 110007 --episodes "${DEMOS}")
file(READ "${work}/demonstrations/teacher.json" teacher)
string(JSON episodes GET "${teacher}" episodes)
string(JSON lines GET "${teacher}" lines)
string(JSON reward GET "${teacher}" mean_return)
if(NOT episodes EQUAL DEMOS OR NOT lines EQUAL DEMOS OR NOT reward EQUAL 1)
    message(FATAL_ERROR "Expected one correct seven-character reading per generated image.")
endif()
learn(imitation "${IMITATION_UPDATES}")
# Import the actor at the end of the fixed budget, irrespective of BEST on the 12-image validation suite.
run(improve --algorithm ppo --policy imitation.ppokit --settings "${src}/learning/ppo.json")
execute_process(COMMAND "${CMAKE_COMMAND}" -E compare_files
    "${work}/imitation.ppokit" "${work}/demonstrations/copy.ppokit" COMMAND_ERROR_IS_FATAL ANY)
learn(imitation-ppo "${PPO_UPDATES}" --fresh)

foreach(name imitation imitation-ppo)
    execute_process(COMMAND "${RUNNER}" eval --project "${work}/run.json" --suite plates_generated
        --policy "${name}.ppokit" --report-file "${work}/${name}.json" --threads 2 RESULT_VARIABLE code)
    # A score below the gates still has a valid report.
    if(NOT "${code}" STREQUAL "0" AND NOT "${code}" STREQUAL "3")
        message(FATAL_ERROR "Failed to evaluate ${name}.")
    endif()
endforeach()
message(STATUS "Policies and evaluation reports saved in ${work}")
