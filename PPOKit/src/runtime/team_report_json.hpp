// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once

#include "ppokit/runtime/team_diagnostics.hpp"

#include <nlohmann/json_fwd.hpp>

namespace ppokit::runtime {
nlohmann::ordered_json TeamReportJson(TeamReport const& report);
TeamReport ReadTeamReport(nlohmann::ordered_json const& value);
} // namespace ppokit::runtime
