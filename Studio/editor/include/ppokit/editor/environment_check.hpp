// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once

#include "ppokit/editor/process.hpp"

#include <chrono>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::editor {

struct EnvironmentFinding final
{
    bool problem;
    std::string signal;
    std::string advice;
};

struct EnvironmentReport final
{
    std::vector<EnvironmentFinding> findings;
    bool insufficient = false;
    std::size_t episodes = 0;
    std::size_t steps = 0;
};

/** @brief The child writes a complete report in its temporary folder, separate from game output. */
std::string EnvironmentReportText(EnvironmentReport const& report);

/** @brief Both Studio and the terminal run the game in a child. A crash or hang cannot take either down. */
class EnvironmentCheck final
{
public:
    /** @brief The child creates this directory once both games have loaded. */
    static constexpr char PlayingMarker[] = "playing";
    ~EnvironmentCheck();
    void Start(std::filesystem::path const& runner, std::filesystem::path const& project);
    void Stop();
    void Poll();
    bool Running() const noexcept { return child_ != nullptr; }
    std::optional<EnvironmentReport> const& Report() const noexcept { return report_; }

private:
    void CleanUp() noexcept;
    std::unique_ptr<Process> child_;
    std::filesystem::path folder_;
    bool loading_ = false;
    std::chrono::steady_clock::time_point deadline_;
    std::optional<EnvironmentReport> report_;
};

} // namespace ppokit::editor
