// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/host/program_files.hpp
 * @brief Telling the files that can act on a computer from its data.
 */
#pragma once

#include <filesystem>

namespace ppokit::distributed::host {

/**
 * @brief Whether a file only holds data: its name says so (json, csv, onnx...) and nothing shows the contrary, for it may not
 * be started and does not begin as a library or a program does. Any other file is a program.
 * @param executable Whether the computer that sent it may start it.
 * @throws std::runtime_error when it cannot be read.
 */
bool IsData(std::filesystem::path const& file, bool executable);

} // namespace ppokit::distributed::host
