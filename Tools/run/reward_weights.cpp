// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Reads the file of --reward-weights.
 */
#include "reward_weights.hpp"

#include "ppokit/schema/task_schema.hpp"

#include <nlohmann/json.hpp>

#include <cmath>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>

namespace ppokit::tools {

namespace fs = std::filesystem;

namespace {

/** @brief Position of the reward channel `name` in task.json; nothing when there is none. */
std::optional<std::size_t> ChannelIndex(std::vector<schema::RewardChannel> const& rewards, std::string const& name)
{
    for (std::size_t index = 0; index < rewards.size(); ++index)
    {
        if (rewards[index].name == name) return index;
    }
    return std::nullopt;
}

} // namespace

std::vector<double> LibraryWeights(RunSetup const& setup, environment::Environment& environment)
{
    std::vector<double> weights(setup.task.rewards.size());
    environment.Weights(weights.data());
    return weights;
}

std::vector<double> RequestedWeights(RunSetup const& setup, std::vector<double> weights, fs::path const& file)
{
    std::vector<schema::RewardChannel> const& rewards = setup.task.rewards;
    if (weights.size() != rewards.size())
        throw std::runtime_error("the reward weights of the run do not fit the rewards of task.json");
    std::ifstream input(file);
    if (!input) throw std::runtime_error("cannot read the reward weights " + file.string());
    nlohmann::json const requested = nlohmann::json::parse(input, nullptr, false);
    if (!requested.is_object())
        throw std::runtime_error(file.string() + ": the reward weights are a JSON object {\"Channel\": weight}");
    for (auto const& [name, value] : requested.items())
    {
        std::optional<std::size_t> const channel = ChannelIndex(rewards, name);
        if (!channel || !value.is_number() || !std::isfinite(value.get<double>()))
            throw std::runtime_error(file.string() + ": '" + name
                + "' is not a reward channel of task.json, or its weight is not a finite number");
        // An environment that stores floats reports 0.1 as 0.10000000149: the same weight changes nothing.
        double const weight = value.get<double>();
        if (static_cast<float>(weight) != static_cast<float>(weights[*channel])) weights[*channel] = weight;
    }
    return weights;
}

} // namespace ppokit::tools
