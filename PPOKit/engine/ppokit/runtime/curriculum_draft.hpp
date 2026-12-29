// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once

#include "ppokit/runtime/curriculum.hpp"
#include <nlohmann/json_fwd.hpp>

namespace ppokit::runtime {

/** The runner's reader for an unsaved common plan. Historical formats stay file-only. */
OrchestrationPlan ParseCurriculumDraft(nlohmann::ordered_json const& document);

} // namespace ppokit::runtime
