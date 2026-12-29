// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once

#include "ppokit/schema/project.hpp"

#include <filesystem>
#include <string>
#include <vector>

namespace ppokit::editor {

/** @brief Bind a closed replay to the report of the same campaign without changing either format. */
void SaveEvaluationReplaySource(std::filesystem::path const& report, std::string const& policyDigest);

/** @brief Empty only if Watch can open the replay for the exact result shown in Studio. */
std::string EvaluationReplayProblem(std::filesystem::path const& report, std::string const& displayedDigest,
    std::string const& policyDigest);

/** @brief Reproduce the displayed campaign only while its suite and agent are still available. */
std::vector<std::string> EvaluationRecordingArguments(schema::Project const& project, std::string const& suite,
    std::string const& displayedDigest);

} // namespace ppokit::editor
