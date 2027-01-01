# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# --- ppokit::live : the frames of a running game, for whoever watches (loopback socket) ---
add_library(ppokit_live STATIC datagram.cpp)
add_library(PPOKit::Live ALIAS ppokit_live)
target_include_directories(ppokit_live PUBLIC ${PPOKIT_INCLUDE_DIRS})
target_compile_features(ppokit_live PUBLIC cxx_std_17)
target_link_libraries(ppokit_live PUBLIC PPOKit::Training PRIVATE nlohmann_json::nlohmann_json Threads::Threads)
if (WIN32)
    target_link_libraries(ppokit_live PRIVATE ws2_32)
endif()

# socket_platform.hpp, for our own code: the differences between Winsock and POSIX, written once.
add_library(ppokit_socket_platform INTERFACE)
add_library(PPOKit::SocketPlatform ALIAS ppokit_socket_platform)
target_include_directories(ppokit_socket_platform INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}")
if (WIN32)
    target_link_libraries(ppokit_socket_platform INTERFACE ws2_32)
endif()
