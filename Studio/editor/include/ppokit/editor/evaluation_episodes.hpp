// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once

#include "ppokit/eval/evaluation.hpp"

#include <nlohmann/json_fwd.hpp>

#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

namespace ppokit::editor {

struct EpisodeRow final
{
    /** @brief Position in the report and replay, starting at zero even when sorted by score. */
    std::size_t index;
    std::string reason;
};

struct EvaluationEpisodes final
{
    eval::SavedEvaluation saved;
    std::string digest;
    bool hasFlags = false;
    bool completeFlags = true;
    /** @brief Episodes with at least one measured yes/no condition. */
    std::size_t assessed = 0;
    std::size_t failed = 0;
    /** @brief One row per missed episode, or lowest returns first without a yes/no gate. */
    std::vector<EpisodeRow> rows;
};

/** @brief Read one consistent snapshot, using the gates recorded when the suite was played. */
EvaluationEpisodes ReadEvaluationEpisodes(std::filesystem::path const& path,
    std::vector<schema::EpisodeMetric> const& metrics, nlohmann::ordered_json* document = nullptr);

} // namespace ppokit::editor
