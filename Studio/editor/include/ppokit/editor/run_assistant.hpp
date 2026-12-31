// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once

#include "ppokit/editor/run_health.hpp"

namespace ppokit::editor {

struct RunComparison;

// Use the cards and questions of the same snapshot. Empty means no supported lead.
// With rehearsals, the updates of the stage being learned are judged, as in the card of the return.
std::vector<std::string> LearningAssistant(runtime::RunLog const& log, std::vector<HealthCard> const& cards,
    std::vector<LearningQuestion> const& questions);

// Why an absence of findings says nothing about this run, and what to do; empty when its last updates were screened.
std::string WhyNotJudged(runtime::RunLog const& log);

runtime::ProbeRecord const* RecentCriticProbe(runtime::RunLog const& log, std::vector<HealthCard> const& cards);

// The findings in plain words. Without any, the text tells a screened run from one that cannot be judged yet.
std::vector<std::string> AssistantText(runtime::RunLog const& log, std::vector<std::string> const& findings,
    RunComparison const* reference, std::string const& xray);

} // namespace ppokit::editor
