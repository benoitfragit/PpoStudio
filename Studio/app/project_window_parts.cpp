// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief What the files of the window of a project share.
 */
#include "project_window_parts.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <iterator>

namespace ppokit::studio {

std::unique_ptr<ipc::Supervisor> NewSession()
{
    auto session = std::make_unique<ipc::Supervisor>();
    session->KeepAlive();
    return session;
}

nlohmann::ordered_json WithoutRewardWeights(std::string const& task)
{
    nlohmann::ordered_json json = nlohmann::ordered_json::parse(task, nullptr, false);
    if (json.is_object() && json.contains("rewards") && json.at("rewards").is_object())
    {
        for (nlohmann::ordered_json& reward : json.at("rewards"))
        {
            if (reward.is_object()) reward.erase("weight");
        }
    }
    return json;
}

std::string MissingProgramText(std::string const& name)
{
    return name.rfind("ppokit-", 0) == 0 ? name + " is missing beside ppokit-studio: install PPOStudio again."
                                         : "Program '" + name + "' not found: put it beside project.json.";
}

void SelectSuite(std::vector<std::string>& arguments, std::string const& suite)
{
    auto const named = std::find(arguments.begin(), arguments.end(), "--suite");
    if (named != arguments.end())
    {
        arguments.erase(named, std::next(named) == arguments.end() ? arguments.end() : std::next(named, 2));
    }
    arguments.insert(arguments.end(), {"--suite", suite});
}

char const* Verb(schema::ProjectCommand command) noexcept
{
    switch (command)
    {
    case schema::ProjectCommand::Train:
        return "Training";
    case schema::ProjectCommand::Evaluate:
        return "Evaluating";
    case schema::ProjectCommand::Inference:
        return "Playing";
    }
    return "Running";
}

} // namespace ppokit::studio
