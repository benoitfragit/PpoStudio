// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once

#include "ppokit/eval/evaluation.hpp"

#include <nlohmann/json_fwd.hpp>

namespace ppokit::eval::detail {

/** @brief Keep the parsed document when Studio also needs the rows behind the summary. */
SavedEvaluation ReadSavedEvaluation(std::filesystem::path const& path, nlohmann::ordered_json& document,
    std::string* digest = nullptr);

} // namespace ppokit::eval::detail
