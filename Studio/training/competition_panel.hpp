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
    void Draw(schema::Project const& project);
    void Apply(schema::ProjectCommand command, std::vector<std::string>& arguments) const;

private:
    void Load(schema::Project const& project);
    void Save(schema::Project const& project);
    void Results(schema::Project const& project);
    std::optional<bool> enabled_;
    std::filesystem::path file_;
    std::optional<std::string> original_;
    runtime::CompetitionPlan plan_;
    std::array<char, 128> script_{};
    std::array<char, 1024> opponent_{};
    bool dirty_ = false, valid_ = false;
    std::string message_, results_;
};
} // namespace ppokit::studio
