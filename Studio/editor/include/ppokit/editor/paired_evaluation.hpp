// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once

#include "ppokit/runtime/run_log.hpp"

#include <filesystem>
#include <string>
#include <vector>

namespace ppokit::editor {

/** Append paired observations only on success. Otherwise return the reason for abstaining. */
std::string CheckEvaluations(std::filesystem::path const& checkpointsA, std::filesystem::path const& checkpointsB,
    std::string const& suite, runtime::RunLog const& a, runtime::RunLog const& b, std::vector<std::string>& observations);

} // namespace ppokit::editor
