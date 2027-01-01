# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# --- ppokit::network : clients of the network and environment DLLs (stable C APIs) ---
# ../network adds the client of the network DLLs.
add_library(ppokit_network STATIC environment_library.cpp python_environment.cpp python_process.cpp)
add_library(PPOKit::Network ALIAS ppokit_network)
target_include_directories(ppokit_network PUBLIC ${PPOKIT_INCLUDE_DIRS})
target_compile_features(ppokit_network PUBLIC cxx_std_17)
# Only for the declaration of the functions that ppokit-run alone calls (ppokit/environment/python_requests.hpp).
target_include_directories(ppokit_network PRIVATE "${PPOKIT_ENGINE_DIR}")
target_link_libraries(ppokit_network PUBLIC PPOKit::Component PRIVATE PPOKit::Schema nlohmann_json::nlohmann_json)
# The Python side of the games written in Python travels inside the library.
ppokit_embed_files(TARGET ppokit_network HEADER python_worker.hpp NAMESPACE ppokit::environment::detail::python
    FILES Worker python_worker.py)
