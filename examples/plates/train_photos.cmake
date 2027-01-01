# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
cmake_minimum_required(VERSION 3.21)
set(src "${CMAKE_CURRENT_LIST_DIR}")
set(work "${CMAKE_CURRENT_BINARY_DIR}/learning-photos")
if(NOT EXISTS "${src}/data/train.bin" OR IS_DIRECTORY "${src}/data/train.bin")
    message(FATAL_ERROR "Missing data/train.bin. Import OpenALPR BR with prepare.py before training on photos.")
endif()
if(NOT SEED MATCHES "^(0|[1-9][0-9]*)$" OR SEED GREATER 4294967295)
    message(FATAL_ERROR "PLATES_PHOTO_SEED must be an unsigned 32-bit integer.")
endif()
if(NOT ROWS MATCHES "^[1-9][0-9]*$" OR ROWS GREATER 20000)
    message(FATAL_ERROR "PLATES_PHOTO_ROWS must be between 1 and 20000.")
endif()
if(NOT UPDATES MATCHES "^[1-9][0-9]*$")
    message(FATAL_ERROR "PLATES_PHOTO_UPDATES must be a positive integer.")
endif()
file(LOCK "${CMAKE_CURRENT_BINARY_DIR}/plates-train-photos.lock" TIMEOUT 0)
if(EXISTS "${work}" OR IS_SYMLINK "${work}")
    message(FATAL_ERROR "${work} already exists. Choose a new build folder to train again.")
endif()
find_package(Python3 REQUIRED COMPONENTS Interpreter)

# Train in isolation. No photo suite or dataset is copied into the training project.
file(MAKE_DIRECTORY "${work}/demonstrations" "${work}/eval")
file(WRITE "${work}/run.json" [=[
{
  "schema": "ppokit.project/1",
  "name": "plates",
  "libraries": { "environment": "plates_environment", "network": "ppokit_graph_network" }
}
]=])
file(COPY "${NETWORK}" "${ENVIRONMENT}" "${VIEW}" "${src}/task.json" "${src}/network.json" DESTINATION "${work}")
file(COPY "${src}/learning/plates_generated.json" DESTINATION "${work}/eval")
file(READ "${src}/learning/imitation.json" settings)
string(JSON settings SET "${settings}" imitation seed "${SEED}")
file(WRITE "${work}/training.json" "${settings}\n")

# A leftover teacher CSV would be picked up as additional training data.
function(remove_demonstrations)
    foreach(path IN LISTS ARGN)
        file(REMOVE "${path}")
        if(EXISTS "${path}")
            message(FATAL_ERROR "Could not remove temporary demonstration ${path}.")
        endif()
    endforeach()
endfunction()

# Bound the CSV reader's temporary storage. Clean only the exact filenames we generate,
# even if a build directory contains wildcard characters such as square brackets.
set(shard_rows 1250)
math(EXPR last "(${ROWS} - 1) / ${shard_rows}")
foreach(part RANGE 0 ${last})
    math(EXPR number "100000 + ${part}")
    string(SUBSTRING "${number}" 1 5 suffix)
    list(APPEND files "${work}/demonstrations/pass-${suffix}.csv")
endforeach()
if(MIX)
    math(EXPR generated "(${ROWS} + 7) / 8")
    set(input INPUT_FILE "${work}/demonstrations/teacher.csv")
    set(extra --mix-generated)
endif()
set(start --fresh)
foreach(pass RANGE 1 3)
    math(EXPR seed "3 * ${SEED} + ${pass} - 1")
    message(STATUS "Photo pass ${pass}/3 with ${ROWS} examples and augmentation seed ${seed}")
    set(result 0)
    if(MIX)
        # This private project has no data folder, so the teacher can only use synthetic.hpp.
        # Stay clear of both the direct and folded seeds reserved by plates_generated.
        math(EXPR native_seed "500000 + (${seed} % 1000000000)")
        execute_process(COMMAND "${RUNNER}" demonstrate --project "${work}/run.json"
            --episodes "${generated}" --seed "${native_seed}" RESULT_VARIABLE result)
    endif()
    if(result STREQUAL "0")
        execute_process(COMMAND "${Python3_EXECUTABLE}" "${src}/augment.py" --rows "${ROWS}" --seed "${seed}"
            --shard-rows "${shard_rows}" --output "${work}/demonstrations/pass.csv" ${extra}
            ${input} WORKING_DIRECTORY "${src}" RESULT_VARIABLE result)
    endif()
    if(MIX)
        remove_demonstrations("${work}/demonstrations/teacher.csv" "${work}/demonstrations/teacher.json")
    endif()
    if(result STREQUAL "0")
        execute_process(COMMAND "${RUNNER}" train --project "${work}/run.json" ${start}
            --updates "${UPDATES}" --threads 4 RESULT_VARIABLE result)
    endif()
    remove_demonstrations(${files})
    if(NOT result STREQUAL "0")
        message(FATAL_ERROR "Photo pass ${pass} failed (${result}).")
    endif()

    # A graceful stop may return success with an intermediate checkpoint.
    math(EXPR target "${pass} * ${UPDATES}")
    file(READ "${work}/checkpoints/generation.json" generation)
    string(JSON completed GET "${generation}" update)
    string(JSON expected GET "${generation}" policy_sha256)
    file(SHA256 "${work}/checkpoints/policy.ppokit" actual)
    if(NOT completed EQUAL target OR NOT actual STREQUAL expected)
        message(FATAL_ERROR "Incomplete imitation checkpoint after photo pass ${pass}.")
    endif()
    set(start --resume)
endforeach()
message(STATUS "Photo policy saved in ${work}/checkpoints/policy.ppokit")
