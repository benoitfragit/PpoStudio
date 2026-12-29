// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once

#include "ppokit/runtime/team_diagnostics.hpp"

#include <nlohmann/json_fwd.hpp>

namespace ppokit::runtime {
inline bool ValidTeamLabel(std::string const& name)
{
    return !name.empty() && name.size() <= 64 && name.find_first_not_of(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-") == std::string::npos;
}

nlohmann::ordered_json TeamReportJson(TeamReport const& report);
TeamReport ReadTeamReport(nlohmann::ordered_json const& value);
} // namespace ppokit::runtime
