// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
#include "ppokit/schema/project.hpp"
#include "ppokit/runtime/competition.hpp"
#include <array>
#include <optional>

namespace ppokit::studio {
class CompetitionPanel final
{
public:
    void Draw(schema::Project const& project, std::vector<std::filesystem::path> const& programs = {});
    /** @brief Whether the game has matches: nothing is drawn without them. */
    bool Visible() const noexcept { return offered_.value_or(false); }
    /** @brief Unfolds the settings of the opponents. */
    void SetShown(bool shown) noexcept { shown_ = shown; }
    void Apply(schema::ProjectCommand command, std::vector<std::string>& arguments) const;
    /** @brief The policy an evaluation plays against, as typed; empty without one. */
    std::string Opponent() const { return offered_ == false ? std::string() : std::string(opponent_.data()); }

private:
    void Load(schema::Project const& project);
    void Save(schema::Project const& project);
    void Results(schema::Project const& project);
    void ReadResults(schema::Project const& project);
    void DrawChoice();
    void DrawOpponent(schema::Project const& project);
    void DrawScores(schema::Project const& project);
    /** @brief The plan of the opponents, folded: how often one joins them, how many, the share of the script. Its line says when it is not saved. */
    void DrawSettings(schema::Project const& project);
    std::optional<bool> offered_;
    bool enabled_ = false, explicitChoice_ = false;
    std::filesystem::path file_;
    std::optional<std::string> original_;
    runtime::CompetitionPlan plan_;
    std::array<char, 128> script_{};
    std::array<char, 1024> opponent_{};
    bool dirty_ = false, valid_ = false, shown_ = false;
    std::string message_, results_;
};
} // namespace ppokit::studio
