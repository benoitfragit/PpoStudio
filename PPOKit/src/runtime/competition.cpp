// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "ppokit/runtime/competition.hpp"
#include "../schema/json_validation.hpp"
#include <fstream>
#include <limits>
#include <stdexcept>

namespace ppokit::runtime {
using namespace schema::detail;
namespace {
constexpr char Schema[] = "ppokit.competition/1";
}

CompetitionPlan ParseCompetition(std::string const& text)
{
    ErrorReporter const errors("competition");
    auto const doc = ParseRootObject(text, errors);
    RequireKnownKeys(doc, {"schema", "every", "keep", "scripted", "script"}, "", errors);
    if (doc.value("schema", "") != Schema) errors.Fail("schema", "expected ppokit.competition/1");
    CompetitionPlan plan;
    auto count = [&](char const* key, int fallback, int limit) {
        if (!doc.contains(key)) return fallback;
        auto const n = RequirePositiveInteger(doc.at(key), key, errors);
        if (n > static_cast<std::size_t>(limit)) errors.Fail(key, "maximum is " + std::to_string(limit));
        return static_cast<int>(n);
    };
    plan.every = count("every", plan.every, 1000000);
    plan.keep = count("keep", plan.keep, 64);
    if (doc.contains("scripted")) plan.scripted = RequireFiniteNumber(doc.at("scripted"), "scripted", errors);
    if (plan.scripted < 0 || plan.scripted > 1) errors.Fail("scripted", "use a probability from 0 to 1");
    if (doc.contains("script")) plan.script = RequireIdentifier(doc.at("script"), "script", errors);
    return plan;
}

CompetitionPlan LoadCompetition(std::filesystem::path const& path)
{
    return ParseCompetition(ReadTextFile(path));
}

std::string CompetitionText(CompetitionPlan const& plan)
{
    Json doc{{"schema", Schema}, {"every", plan.every}, {"keep", plan.keep},
             {"scripted", plan.scripted}, {"script", plan.script}};
    return doc.dump(2) + "\n";
}

bool IsOpponentPool(std::filesystem::path const& folder)
{
    auto const path = folder / OpponentPoolMarker;
    if (std::filesystem::is_symlink(folder) || !std::filesystem::is_regular_file(std::filesystem::symlink_status(path))) return false;
    std::ifstream input(path);
    std::string marker;
    return std::getline(input, marker) && marker == MatchmakingSchema;
}

double MatchRecord::Score() const noexcept
{
    return Games() == 0 ? 0.5 : (static_cast<double>(wins) + 0.5 * static_cast<double>(draws))
        / static_cast<double>(Games());
}

void MatchRecord::Add(int result)
{
    if (Games() == std::numeric_limits<std::uint64_t>::max()) throw std::overflow_error("too many games");
    switch (result)
    {
    case 1: ++wins; break;
    case 0: ++draws; break;
    case -1: ++losses; break;
    default: throw std::invalid_argument("the match result must be -1, 0 or 1");
    }
}
} // namespace ppokit::runtime
