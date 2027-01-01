# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
ppokit_distributed_module(coordinator Coordinator
    assessment.cpp
    computer_watch.cpp
    folder_transfer.cpp
    hub.cpp
    meeting.cpp
    network_computers.cpp
    paired_computers.cpp
    project_files.cpp
    remote_computer.cpp)
target_link_libraries(ppokit_distributed_coordinator
    PUBLIC PPOStudio::DistributedTransport PPOStudio::DistributedHost PPOKit::Artifacts
    PRIVATE PPOKit::JsonValidation nlohmann_json::nlohmann_json)
