# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# --- ppokit::schema and ppokit::eval : task, graph and evaluation files ------
# ../eval adds the evaluation suites, which share the JSON validation of the schema files.
add_library(ppokit_schema STATIC json_validation.cpp task_schema.cpp project.cpp policy_reference.cpp)
add_library(PPOKit::Schema ALIAS ppokit_schema)
add_library(PPOKit::Evaluation ALIAS ppokit_schema)
target_include_directories(ppokit_schema PUBLIC ${PPOKIT_INCLUDE_DIRS} PRIVATE "${PPOKIT_ENGINE_DIR}")
target_compile_features(ppokit_schema PUBLIC cxx_std_17)
target_link_libraries(ppokit_schema PUBLIC PPOKit::Component PPOKit::Artifacts PRIVATE nlohmann_json::nlohmann_json)

# json_validation.hpp, for our own code: reading a JSON file with errors that name the key, written once.
add_library(ppokit_json_validation INTERFACE)
add_library(PPOKit::JsonValidation ALIAS ppokit_json_validation)
target_include_directories(ppokit_json_validation INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(ppokit_json_validation INTERFACE PPOKit::Schema nlohmann_json::nlohmann_json)

target_sources(ppokit_engine PRIVATE task_codegen.cpp network_schema.cpp train_schema.cpp block_graph_schema.cpp)
