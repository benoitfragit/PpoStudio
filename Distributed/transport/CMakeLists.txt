# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
ppokit_distributed_module(transport Transport memory_stream.cpp network.cpp channel.cpp failures.cpp)
target_link_libraries(ppokit_distributed_transport
    PUBLIC PPOStudio::DistributedProtocol PPOStudio::DistributedProtection Threads::Threads
    PRIVATE PPOKit::SocketPlatform)
