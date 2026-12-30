# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# The work on several computers (docs/distributed-architecture.md): one library per module, so that a module can only use
# what it names here. tests/distributed_includes.py checks the includes. Nothing of this is installed but ppokit-worker.

# ppokit_distributed_module(<name> <sources>...): ppokit_distributed_<name>.
function(ppokit_distributed_module name)
    add_library(ppokit_distributed_${name} STATIC ${ARGN})
    target_include_directories(ppokit_distributed_${name} PUBLIC "${PROJECT_SOURCE_DIR}/Distributed"
        "${PROJECT_SOURCE_DIR}/Distributed/include")
    target_compile_features(ppokit_distributed_${name} PUBLIC cxx_std_17)
endfunction()

ppokit_distributed_module(scheduling scheduling/work_queue.cpp scheduling/environment_shares.cpp)

ppokit_distributed_module(protection protection/pairing_code.cpp protection/sodium_protection.cpp)
target_link_libraries(ppokit_distributed_protection PRIVATE ppostudio_sodium)

ppokit_distributed_module(protocol protocol/wire.cpp protocol/greeting.cpp protocol/manifest.cpp protocol/messages.cpp)

ppokit_distributed_module(transport transport/memory_stream.cpp transport/network.cpp transport/channel.cpp transport/failures.cpp)
target_link_libraries(ppokit_distributed_transport PUBLIC ppokit_distributed_protocol ppokit_distributed_protection Threads::Threads)
# socket_platform.hpp: the differences between Winsock and POSIX, written once.
target_include_directories(ppokit_distributed_transport PRIVATE "${PROJECT_SOURCE_DIR}/PPOKit/src/live")
if (WIN32)
    target_link_libraries(ppokit_distributed_transport PUBLIC ws2_32)
endif()

ppokit_distributed_module(host host/this_computer.cpp host/program_files.cpp)
target_link_libraries(ppokit_distributed_host PUBLIC ppokit_engine)
target_compile_definitions(ppokit_distributed_host PRIVATE PPOSTUDIO_VERSION="${PROJECT_VERSION}")
if (WIN32)
    target_link_libraries(ppokit_distributed_host PRIVATE advapi32)
endif()

ppokit_distributed_module(coordinator coordinator/paired_computers.cpp coordinator/project_files.cpp coordinator/hub.cpp
    coordinator/meeting.cpp coordinator/assessment.cpp coordinator/remote_computer.cpp coordinator/network_computers.cpp
    coordinator/computer_watch.cpp coordinator/folder_transfer.cpp)
target_link_libraries(ppokit_distributed_coordinator PUBLIC ppokit_distributed_transport ppokit_distributed_host PPOKit::Artifacts)
target_link_libraries(ppokit_distributed_coordinator PRIVATE nlohmann_json::nlohmann_json)
# json_validation.hpp: reading a JSON file with errors that name the key, written once.
target_include_directories(ppokit_distributed_coordinator PRIVATE "${PROJECT_SOURCE_DIR}/PPOKit/src/schema")

ppokit_distributed_module(worker worker/notebook.cpp worker/desk.cpp worker/code_digest.cpp worker/project_store.cpp worker/job_program.cpp
    worker/session.cpp worker/service.cpp worker/view.cpp worker/options.cpp)
target_link_libraries(ppokit_distributed_worker PUBLIC ppokit_distributed_transport ppokit_distributed_host PPOKit::Artifacts)
target_link_libraries(ppokit_distributed_worker PRIVATE nlohmann_json::nlohmann_json)
target_include_directories(ppokit_distributed_worker PRIVATE "${PROJECT_SOURCE_DIR}/PPOKit/src/schema")

ppokit_distributed_module(local local/local_computers.cpp)
target_link_libraries(ppokit_distributed_local PUBLIC ppokit_distributed_coordinator ppokit_distributed_worker)

# For the commands of ppokit-run that ppokit-worker starts: nothing but their standard input and output.
ppokit_distributed_module(program program/program_messages.cpp)

# ppokit-worker, beside ppokit-run: it starts that one and no other.
add_executable(ppokit-worker worker/main.cpp worker/terminal.cpp "${PROJECT_SOURCE_DIR}/Tools/run/stop_request.cpp")
set_target_properties(ppokit-worker PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
target_include_directories(ppokit-worker PRIVATE "${PROJECT_SOURCE_DIR}/Tools/run")
target_link_libraries(ppokit-worker PRIVATE ppokit_distributed_worker)
if (WIN32)
    target_sources(ppokit-worker PRIVATE worker/window_win32.cpp)
    target_link_libraries(ppokit-worker PRIVATE user32 gdi32)
endif()
ppokit_use_utf8_paths(ppokit-worker)
