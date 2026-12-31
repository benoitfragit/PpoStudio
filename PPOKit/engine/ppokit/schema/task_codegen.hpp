// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Generation of the C++ layout header of a task from its validated schema.
 * @details The generated header only contains constants: offsets and sizes of every
 * observation, critic and action group, named slot enums, reward channel names,
 * labels and default weights, and the shape hash. Example code includes it instead
 * of hard-coding offsets, and can `static_assert` that its own constants agree.
 *
 * CMake: `ppokit_generate_task_layout(TARGET <consumer> TASK task.json HEADER <name>.hpp)`
 * (PPOKit/cmake/PPOKitTask.cmake) regenerates the header whenever the task file changes.
 */
#pragma once

#include "ppokit/schema/task_schema.hpp"

#include <string>
#include <string_view>

namespace ppokit::schema {

/**
 * @brief Converts a snake_case or CamelCase identifier to PascalCase ("glide_path_error" -> "GlidePathError").
 */
std::string ToPascalCase(std::string_view identifier);

/** @brief Converts it to camelCase, as the fields of the generated code are named ("wind_kt" -> "windKt"). */
std::string ToCamelCase(std::string_view identifier);

/** @brief True for a word C++17 keeps for itself, alternative operators included ("class", "int", "and"). */
bool IsCppKeyword(std::string const& word);

/**
 * @brief Generates the layout header of `schema`.
 * @param schema The validated task.
 * @param sourceName Task file name quoted in the "generated from" comment.
 * @throws SchemaError when two names map to the same C++ identifier.
 */
std::string GenerateTaskLayoutHeader(TaskSchema const& schema, std::string_view sourceName);

/**
 * @brief Refuses the names that the C++ of a new project (tools::WriteTaskProject) cannot take: those the layout header
 *        refuses, and the macros of the standard headers that project includes, such as EOF or NAN.
 * @details GenerateTaskLayoutHeader accepts these macros: a project that includes none of their headers compiles.
 * @throws SchemaError, with the key and the word.
 */
void RequireNewProjectNames(TaskSchema const& schema);

} // namespace ppokit::schema
