// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/editor/sac_journal.hpp
 * @brief What the journal of a SAC run tells, shared by the health cards, the report and the assistant.
 */
#pragma once

#include "ppokit/runtime/run_log.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::editor {

/** @brief A temperature at or under this leaves no exploration: exp(log alpha) has all but vanished. */
inline constexpr double VanishedTemperature = 1e-4;
/** @brief The largest initial temperature of the catalog: a learned one above it outweighs any reward. */
inline constexpr double OverwhelmingTemperature = 100.0;

inline std::optional<double> JournalValue(runtime::NamedValues const& values, std::string const& name)
{
    for (auto const& [key, value] : values)
    {
        if (key == name) return value;
    }
    return std::nullopt;
}

/** @brief Only SAC journals a temperature. */
inline bool IsSacJournal(runtime::RunLog const& log)
{
    return !log.updates.empty() && JournalValue(log.updates.back().ppo, "temperature").has_value();
}

/**
 * @brief The largest action value the rewards seen can add up to: (largest reward of a step + largest entropy
 * term) / (1 - gamma), and the largest reward of one step as a margin of scale.
 * @details A soft action value is an expected discounted sum of rewards and of temperature times entropy, so
 * a critic far above this sum is diverging. The rewards are bounded by the extremes of each channel with the
 * largest weight it had. Nothing without gamma below 1 or the statistics of the rewards.
 */
struct ValueBound final
{
    double reachable = 0.0;
    double step = 0.0;
};

inline std::optional<ValueBound> ActionValueBound(runtime::RunLog const& log)
{
    auto const gamma = JournalValue(log.header.settings, "gamma");
    std::size_t const channels = log.header.channels.size();
    if (!gamma || !(*gamma >= 0.0 && *gamma < 1.0) || channels == 0) return std::nullopt;
    std::vector<double> highest(channels, 0.0);
    std::vector<double> lowest(channels, 0.0);
    double entropy = 0.0;
    for (runtime::UpdateRecord const& update : log.updates)
    {
        auto const temperature = JournalValue(update.ppo, "temperature");
        auto const spread = JournalValue(update.ppo, "entropy");
        if (temperature && spread && std::isfinite(*temperature * *spread))
            entropy = std::max(entropy, *temperature * *spread);
        if (update.rewards.episodes == 0 && update.rewards.channels.empty()) continue;
        if (!update.rewards.analyzed || update.rewards.channels.size() != channels) return std::nullopt;
        for (std::size_t index = 0; index < channels; ++index)
        {
            auto const& channel = update.rewards.channels[index];
            if (!std::isfinite(channel.stepMinimum) || !std::isfinite(channel.stepMaximum)) return std::nullopt;
            highest[index] = std::max(highest[index], channel.stepMaximum);
            lowest[index] = std::min(lowest[index], channel.stepMinimum);
        }
    }
    double most = 0.0;
    double least = 0.0;
    for (std::size_t index = 0; index < channels; ++index)
    {
        most += highest[index];
        least += lowest[index];
    }
    return ValueBound{(most + entropy) / (1.0 - *gamma), std::max(most, -least)};
}

/** @brief Above twice what the rewards allow, plus one step of their scale: no estimation error explains it. */
inline bool BeyondTheRewards(double actionValue, ValueBound const& bound) noexcept
{
    return actionValue > 2.0 * bound.reachable + bound.step;
}

} // namespace ppokit::editor
