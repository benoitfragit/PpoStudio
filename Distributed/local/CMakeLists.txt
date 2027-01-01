# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
ppokit_distributed_module(local Local local_computers.cpp)
target_link_libraries(ppokit_distributed_local PUBLIC PPOStudio::DistributedCoordinator PPOStudio::DistributedWorker)
