// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/coordinator/project_files.hpp
 * @brief The files of a folder as another computer is told about them.
 */
#pragma once

#include "protocol/manifest.hpp"

#include <filesystem>

namespace ppokit::distributed::coordinator {

/**
 * @brief Lists and hashes every file of `folder`, links to files read as what they point to.
 * @throws protocol::ManifestRefused for what another computer would refuse, such as a name that Windows does not allow, and
 *         for a link to a folder or to nothing; std::runtime_error for a file that cannot be read.
 */
protocol::Manifest ListFiles(std::filesystem::path const& folder);

} // namespace ppokit::distributed::coordinator
