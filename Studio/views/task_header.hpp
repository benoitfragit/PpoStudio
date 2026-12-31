// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file task_header.hpp
 * @brief Actions and result at the top of Environment > Task.
 */
#pragma once

#include "ppokit/editor/environment_check.hpp"

#include <optional>

namespace ppokit::studio {

enum class TaskAction { None, OpenFile, Check, Stop };

/**
 * @brief The check is available only to projects using ppokit-run.
 * @param refusal Why the check cannot start, the tooltip of its dimmed button; null when it can.
 */
TaskAction DrawTaskHeader(bool runner, bool checking, std::optional<editor::EnvironmentReport> const& report,
    char const* refusal = nullptr);

} // namespace ppokit::studio
