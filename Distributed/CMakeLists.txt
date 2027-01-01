# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# The work on several computers (docs/distributed-architecture.md): one library per module, so that a module can only use
# what it names in its CMakeLists.txt. Nothing of this is installed but ppokit-worker.
# The modules include each other from this folder ("transport/channel.hpp"), so the compiler sees all of them:
# tests/distributed_includes.py checks who includes whom.

# ppokit_distributed_module(<name> <Alias> <sources>...): ppokit_distributed_<name>, or PPOStudio::Distributed<Alias>.
function(ppokit_distributed_module name alias)
    add_library(ppokit_distributed_${name} STATIC ${ARGN})
    add_library(PPOStudio::Distributed${alias} ALIAS ppokit_distributed_${name})
    target_include_directories(ppokit_distributed_${name} PUBLIC "${CMAKE_CURRENT_FUNCTION_LIST_DIR}"
        "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/include")
    target_compile_features(ppokit_distributed_${name} PUBLIC cxx_std_17)
endfunction()

add_subdirectory(scheduling)
add_subdirectory(protection)
add_subdirectory(protocol)
add_subdirectory(transport)
add_subdirectory(host)
add_subdirectory(coordinator)
add_subdirectory(worker)
add_subdirectory(local)
add_subdirectory(program)
if (PPOSTUDIO_BUILD_TESTS)
    add_subdirectory(tests)
endif()
