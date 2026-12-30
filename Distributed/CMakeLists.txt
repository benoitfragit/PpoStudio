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
