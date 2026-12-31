// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
#include <cstdint>
#include <filesystem>
#include <string>

namespace ppokit::runtime {

struct CompetitionPlan final
{
    int every = 10;
    int keep = 8;
    double scripted = 0.2;
    std::string script = "default";
};

CompetitionPlan ParseCompetition(std::string const& text);
CompetitionPlan LoadCompetition(std::filesystem::path const& path);
std::string CompetitionText(CompetitionPlan const& plan);

/** @brief Schema of the state of a self-play; the marker of its folder of opponents holds it too. */
inline constexpr char MatchmakingSchema[] = "ppokit.matchmaking/1";
/** @brief The file that says that ppokit-run made a folder of opponents. */
inline constexpr char OpponentPoolMarker[] = ".ppokit-pool";

/** @brief Whether ppokit-run made `folder` for its opponents: any other folder there is the user's. */
bool IsOpponentPool(std::filesystem::path const& folder);

struct MatchRecord final
{
    std::uint64_t wins = 0, draws = 0, losses = 0;
    std::uint64_t Games() const noexcept { return wins + draws + losses; }
    double Score() const noexcept;
    void Add(int result);
};

} // namespace ppokit::runtime
