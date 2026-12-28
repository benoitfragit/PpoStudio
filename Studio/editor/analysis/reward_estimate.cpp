// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file reward_estimate.cpp
 * @brief The rewards of one episode, estimated from a short random play.
 */
#include "ppokit/editor/reward_estimate.hpp"

#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/schema/json_count.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <ostream>
#include <stdexcept>

namespace ppokit::editor {
namespace {
using schema::detail::CountOf;

constexpr char Schema[] = "ppokit.reward-probe/1";
/** @brief Share of the steps from which a reward counts as given at every step. */
constexpr double EveryStepShare = 0.95;
constexpr char LongestEpisodeKey[] = "longest_episode";

std::filesystem::path EstimateFile(schema::Project const& project)
{
    return project.Checkpoints() / "reward_estimate.json";
}

/** @brief 1 + gamma + ... + gamma^(steps - 1). */
double DiscountedSteps(double gamma, std::size_t steps) noexcept
{
    double const count = static_cast<double>(steps);
    return gamma >= 1.0 ? count : (1.0 - std::pow(gamma, count)) / (1.0 - gamma);
}

} // namespace

RewardTiming TimingOf(RewardSample const& sample) noexcept
{
    if (sample.given == 0 || sample.steps == 0) return RewardTiming::NeverSeen;
    if (static_cast<double>(sample.given) >= EveryStepShare * static_cast<double>(sample.steps)) return RewardTiming::EveryStep;
    if (sample.givenAtTheEnd == sample.given) return RewardTiming::AtTheEnd;
    return sample.mostTimes <= 1 ? RewardTiming::Once : RewardTiming::Sometimes;
}

RewardEstimate EstimateReward(RewardSample const& sample, double weight, double gamma, std::size_t steps) noexcept
{
    RewardEstimate estimate;
    estimate.timing = TimingOf(sample);
    if (estimate.timing == RewardTiming::NeverSeen || steps == 0) return estimate;
    estimate.each = weight * sample.points / static_cast<double>(sample.given);
    estimate.least = std::min(weight * sample.least, weight * sample.most);
    estimate.most = std::max(weight * sample.least, weight * sample.most);
    double const atLastStep = std::pow(gamma, static_cast<double>(steps - 1));
    if (estimate.timing == RewardTiming::AtTheEnd || estimate.timing == RewardTiming::Once)
    {
        estimate.sum = estimate.each;
        estimate.fromStart = estimate.each * atLastStep;
        return estimate;
    }
    std::size_t const middle = sample.steps - sample.endSteps;
    double const perStep = middle == 0 ? 0.0 : weight * (sample.points - sample.pointsAtTheEnd) / static_cast<double>(middle);
    // No episode ended: its last step is as good as another.
    double const last = sample.endSteps == 0 ? perStep : weight * sample.pointsAtTheEnd / static_cast<double>(sample.endSteps);
    estimate.sum = perStep * static_cast<double>(steps - 1) + last;
    estimate.fromStart = perStep * DiscountedSteps(gamma, steps - 1) + last * atLastStep;
    return estimate;
}

std::string RewardProbeJson(RewardProbe const& probe)
{
    nlohmann::ordered_json channels = nlohmann::ordered_json::array();
    for (RewardSample const& sample : probe.channels)
    {
        channels.push_back({{"name", sample.name}, {"steps", sample.steps}, {"end_steps", sample.endSteps},
            {"given", sample.given}, {"given_at_the_end", sample.givenAtTheEnd}, {"most_times", sample.mostTimes},
            {"episodes", sample.episodes}, {"not_finite", sample.notFinite}, {"points", sample.points},
            {"points_at_the_end", sample.pointsAtTheEnd}, {"least", sample.least}, {"most", sample.most},
            {"potential", sample.potential}});
    }
    return nlohmann::ordered_json{{"schema", Schema}, {"episodes", probe.episodes}, {"longest_episode", probe.longestEpisode},
        {"reached_time_limit", probe.reachedTimeLimit}, {"channels", channels}}.dump();
}

RewardProbe ParseRewardProbe(std::string const& text)
{
    try
    {
        nlohmann::json const document = nlohmann::json::parse(text);
        if (document.at("schema") != Schema) throw std::runtime_error("unknown schema");
        RewardProbe probe;
        probe.episodes = CountOf<std::size_t>(document.at("episodes"));
        probe.longestEpisode = CountOf<std::size_t>(document.at("longest_episode"));
        probe.reachedTimeLimit = document.at("reached_time_limit").get<bool>();
        for (nlohmann::json const& channel : document.at("channels"))
        {
            RewardSample sample;
            sample.name = channel.at("name").get<std::string>();
            sample.steps = CountOf<std::size_t>(channel.at("steps"));
            sample.given = CountOf<std::size_t>(channel.at("given"));
            sample.givenAtTheEnd = CountOf<std::size_t>(channel.at("given_at_the_end"));
            sample.endSteps = CountOf<std::size_t>(channel.at("end_steps"));
            sample.mostTimes = CountOf<std::size_t>(channel.at("most_times"));
            sample.episodes = CountOf<std::size_t>(channel.at("episodes"));
            sample.notFinite = CountOf<std::size_t>(channel.at("not_finite"));
            sample.points = channel.at("points").get<double>();
            sample.pointsAtTheEnd = channel.at("points_at_the_end").get<double>();
            sample.least = channel.at("least").get<double>();
            sample.most = channel.at("most").get<double>();
            sample.potential = channel.at("potential").get<bool>();
            probe.channels.push_back(std::move(sample));
        }
        return probe;
    }
    catch (nlohmann::json::exception const& error)
    {
        throw std::runtime_error(std::string("reward probe: ") + error.what());
    }
}

std::optional<RewardProbe> FindRewardProbe(std::vector<std::string> const& lines)
{
    std::string const start = std::string("{\"schema\":\"") + Schema + "\"";
    for (auto line = lines.rbegin(); line != lines.rend(); ++line)
    {
        // Another thread of the game may print on the same line.
        std::size_t const at = line->find(start);
        if (at == std::string::npos) continue;
        try
        {
            return ParseRewardProbe(line->substr(at));
        }
        catch (std::runtime_error const&)
        {
            return std::nullopt;
        }
    }
    return std::nullopt;
}

std::optional<std::size_t> SavedLongestEpisode(schema::Project const& project)
{
    std::ifstream input(EstimateFile(project), std::ios::binary);
    if (!input) return std::nullopt;
    nlohmann::json const document = nlohmann::json::parse(input, nullptr, false);
    if (!document.is_object() || !document.contains(LongestEpisodeKey)) return std::nullopt;
    nlohmann::json const& steps = document.at(LongestEpisodeKey);
    if (!steps.is_number_unsigned() || steps.get<std::size_t>() == 0) return std::nullopt;
    return steps.get<std::size_t>();
}

void SaveLongestEpisode(schema::Project const& project, std::optional<std::size_t> steps)
{
    std::filesystem::path const file = EstimateFile(project);
    if (!steps)
    {
        std::error_code absent;
        std::filesystem::remove(file, absent);
        return;
    }
    std::filesystem::create_directories(file.parent_path());
    std::string const text = nlohmann::ordered_json{{LongestEpisodeKey, *steps}}.dump(2) + "\n";
    artifacts::WriteFileAtomically(
        file, [&text](std::ostream& out) { out << text; }, artifacts::AtomicWriteOptions::Binary(), "reward estimate");
}

} // namespace ppokit::editor
