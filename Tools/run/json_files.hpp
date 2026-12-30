// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/json_files.hpp
 * @brief The files of the commands of ppokit-run, JSON documents above all: replaced whole, or not at all.
 */
#pragma once

#include <nlohmann/json.hpp>

#include <filesystem>
#include <string>

namespace ppokit::tools {

/** @brief The keys keep their order: a file that is written again stays readable. */
using Json = nlohmann::ordered_json;

/**
 * @brief Writes `text` into `path` atomically (artifacts::WriteFileAtomically): a reader finds the
 *        former file or the new one, whole, flushed to disk; a file named like its backup is the
 *        user's and is left alone.
 * @param path File to write; its folder is created.
 * @param text Its whole content, written byte for byte.
 * @param what What the file is, in the messages.
 * @throws artifacts::ArtifactWriteError when the file cannot be written or replaced.
 */
void WriteText(std::filesystem::path const& path, std::string const& text, char const* what);

/** @throws std::runtime_error naming the file, when it cannot be read or is not JSON. */
Json ReadJson(std::filesystem::path const& path);

/**
 * @brief Writes a JSON document into `path` atomically (WriteText), indented as people read it.
 * @param what What the file is, in the messages.
 */
void WriteJson(std::filesystem::path const& path, Json const& value, char const* what);

} // namespace ppokit::tools
