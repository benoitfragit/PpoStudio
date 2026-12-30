// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/worker/code_digest.hpp
 * @brief One digest of everything in a project that can act on this computer.
 */
#pragma once

#include "protocol/manifest.hpp"

#include <filesystem>
#include <string>

namespace ppokit::distributed::worker {

/**
 * @brief The digest of the programs of a project: it changes when one of them does, when one comes or goes, or moves.
 * @details The user allowed what the project does, not its numbers. A file is a program unless its name says that it is
 * data (json, csv, onnx...) and nothing shows the contrary: it may be started, or it begins as a library or a program does.
 * @param files Where the files of `manifest` are.
 * @throws std::runtime_error for a file that cannot be read.
 */
std::string CodeDigest(protocol::Manifest const& manifest, std::filesystem::path const& files);

} // namespace ppokit::distributed::worker
