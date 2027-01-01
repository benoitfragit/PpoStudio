# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
ppokit_distributed_module(worker Worker
    code_digest.cpp
    desk.cpp
    job_program.cpp
    notebook.cpp
    options.cpp
    project_store.cpp
    service.cpp
    session.cpp
    view.cpp)
target_link_libraries(ppokit_distributed_worker
    PUBLIC PPOStudio::DistributedTransport PPOStudio::DistributedHost PPOKit::Artifacts
    PRIVATE PPOKit::JsonValidation nlohmann_json::nlohmann_json)

# ppokit-worker, beside ppokit-run: it starts that one and no other.
add_executable(ppokit-worker main.cpp terminal.cpp)
target_link_libraries(ppokit-worker PRIVATE PPOStudio::DistributedWorker PPOKit::StopRequest)
if (WIN32)
    target_sources(ppokit-worker PRIVATE window_win32.cpp)
    target_link_libraries(ppokit-worker PRIVATE user32 gdi32)
endif()
ppostudio_program(ppokit-worker)
