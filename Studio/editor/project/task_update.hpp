// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once

#include "ppokit/editor/task_actions.hpp"

#include <nlohmann/json_fwd.hpp>

namespace ppokit::editor::detail {

/** @brief Remove only the options incompatible with the new head. */
void SetActionKind(nlohmann::ordered_json& group, ActionKind const& kind);

/** @brief Replace the validated task and, only for a weight change, remember it for Resume. */
void WriteTaskChange(schema::Project const& project, std::string const& before, std::string const& after,
    std::string const& pendingWeight = {});

} // namespace ppokit::editor::detail
