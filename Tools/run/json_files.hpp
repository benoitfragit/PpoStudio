// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/json_files.hpp
 * @brief JSON documents as the commands of ppokit-run read and write them.
 */
#pragma once

#include <nlohmann/json.hpp>

#include <filesystem>

namespace ppokit::tools {

/** @brief The keys keep their order: a file that is written again stays readable. */
using Json = nlohmann::ordered_json;

/** @throws std::runtime_error naming the file, when it cannot be read or is not JSON. */
Json ReadJson(std::filesystem::path const& path);

/**
 * @brief Writes a JSON document into `path` atomically (WriteText), indented as people read it.
 * @param what What the file is, in the messages.
 */
void WriteJson(std::filesystem::path const& path, Json const& value, char const* what);

} // namespace ppokit::tools
