#pragma once

#include "ppokit/editor/run_health.hpp"

namespace ppokit::editor {

struct RunComparison;

// Use the cards and questions of the same snapshot. Empty means no supported lead.
std::vector<std::string> LearningAssistant(runtime::RunLog const& log, std::vector<HealthCard> const& cards,
    std::vector<LearningQuestion> const& questions);

runtime::ProbeRecord const* RecentCriticProbe(runtime::RunLog const& log, std::vector<HealthCard> const& cards);

std::vector<std::string> AssistantText(std::vector<std::string> const& findings,
    RunComparison const* reference, std::string const& xray);

} // namespace ppokit::editor
