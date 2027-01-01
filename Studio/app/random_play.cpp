// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The random play that measures the points of each reward: when it is played, and what is read of it.
 */
#include "random_play.hpp"

#include "project_window_parts.hpp"

#include "ppokit/editor/file_texts.hpp"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <exception>
#include <system_error>
#include <utility>

namespace ppokit::studio {
namespace {

/** @brief The random play lasts two seconds; past this, the game does not answer. */
constexpr auto RewardProbeTimeout = std::chrono::seconds(15);
/** @brief Lines kept of a game that prints a lot: the measure is on one of the last. */
constexpr std::ptrdiff_t RewardProbeLinesKept = 1000;

} // namespace

bool RandomPlay::Due()
{
    auto const now = std::chrono::steady_clock::now();
    if (runs_ || process_.Running() || (checkedAt_ && now - *checkedAt_ < ReadAgainPeriod)) return false;
    checkedAt_ = now;
    return true;
}

void RandomPlay::Measure(schema::Project const& project, std::vector<std::filesystem::path> const& programs)
{
    std::filesystem::path const program = schema::FindProgram(project, schema::ProjectCommand::Train, programs);
    if (program.empty()) return;
    // What random play depends on: these files, and task.json without the weights, which the page multiplies itself.
    std::string game;
    for (auto const& [file, text] : editor::TextsOnDisk({project.Task()})) game += WithoutRewardWeights(text).dump();
    for (std::filesystem::path const& file : {schema::FindLibrary(project, project.environmentLibrary, programs),
             project.root / project.externalCurriculum, project.root / project.settings, project.Manifest()})
    {
        std::error_code unknown;
        auto const written = std::filesystem::last_write_time(file, unknown);
        if (unknown || !std::filesystem::is_regular_file(file, unknown)) continue;
        game += "\n" + file.u8string() + " " + std::to_string(written.time_since_epoch().count());
    }
    if (game == game_) return;
    game_ = std::move(game);
    try
    {
        std::filesystem::path const played = project.manifestName.empty() ? project.root : project.Manifest();
        process_.Start(program, {"rewards", "--project", played.u8string(), "--probe"}, project.root);
        started_ = std::chrono::steady_clock::now();
        runs_ = true;
    }
    catch (std::exception const&)
    {
        result_.reset(); // The game could not be played: the page of the rewards says so.
    }
}

bool RandomPlay::Poll()
{
    if (!runs_) return false;
    bool const running = process_.Running();
    for (std::string& line : process_.TakeLines()) lines_.push_back(std::move(line));
    if (running)
    {
        // A game that prints at every step: only the last line is ours.
        if (lines_.size() > editor::Process::MaximumLines) lines_.erase(lines_.begin(), lines_.end() - RewardProbeLinesKept);
        if (std::chrono::steady_clock::now() - started_ > RewardProbeTimeout) process_.Kill();
        return false;
    }
    runs_ = false;
    // Nothing when the game could not be played: the page of the rewards says so.
    result_ = editor::FindRewardProbe(lines_);
    lines_.clear();
    return result_.has_value();
}

void RandomPlay::ForgetResult()
{
    result_.reset();
    game_.clear();
}

void RandomPlay::Forget()
{
    if (runs_) process_.Kill();
    runs_ = false;
    lines_.clear();
    ForgetResult();
    checkedAt_.reset();
}

} // namespace ppokit::studio
