// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/compute/project_task.cpp
 * @brief Puts the computed groups in the observation of a task, and the computed rewards after its own.
 */
#include "ppokit/compute/project_task.hpp"

#include "../schema/json_validation.hpp"
#include "ppokit/compute/frozen_policy.hpp"
#include "ppokit/compute/recipe.hpp"

#include <string>
#include <system_error>
#include <utility>

namespace ppokit::compute {
namespace {

using schema::detail::Json;

ProjectTask Read(std::filesystem::path const& root, std::string const& computeFile)
{
    std::filesystem::path const file = root / "task.json";
    std::string const text = schema::detail::ReadTextFile(file);
    ProjectTask task;
    task.native = schema::ParseTaskSchema(text, file.filename().string());
    task.effective = task.native;
    if (computeFile.empty())
    {
        if (task.native.observation.groups.empty())
            throw schema::SchemaError(file.filename().string()
                + ": observation: expected at least one group, or a computation of it (\"compute\" in project.json)");
        if (task.native.rewards.empty())
            throw schema::SchemaError(file.filename().string()
                + ": rewards: expected at least one reward channel, or a computation of it (\"compute\" in project.json)");
        return task;
    }
    task.compute = schema::ParseCompute(schema::detail::ReadTextFile(root / computeFile), computeFile, task.native);
    VerifyPolicies(root, *task.compute);
    task.effective = EffectiveTask(text, computeFile, *task.compute);
    return task;
}

} // namespace

schema::TaskSchema EffectiveTask(std::string const& text, std::string const& source, schema::ComputeSchema const& compute)
{
    Json root = Json::parse(text);
    Json groups = Json::object();
    for (schema::ComputeGroup const& group : compute.groups)
    {
        if (group.native || group.replaces)
        {
            groups[group.name] = root.at("observation").at(group.name);
            continue;
        }
        Json names = Json::array();
        for (schema::ComputeField const& field : group.fields) names.push_back(field.name);
        Json fields{{"fields", std::move(names)}};
        if (group.entities)
        {
            fields["capacity"] = group.capacity;
            fields["mask"] = group.fields[group.mask.value()].name;
            fields = Json{{"set", std::move(fields)}};
        }
        groups[group.name] = std::move(fields);
    }
    root["observation"] = std::move(groups);
    for (schema::ComputeReward const& reward : compute.rewards.channels)
    {
        if (reward.replaces) continue;
        Json channel{{"label", reward.label}, {"weight", reward.weight}};
        if (reward.potential) channel["potential"] = true;
        root["rewards"][reward.name] = std::move(channel);
    }
    if (root.at("rewards").empty()) throw schema::SchemaError(source + ": rewards: expected at least one reward, given by the game (task.json) or computed here");
    schema::TaskSchema task = schema::ParseTaskSchema(root.dump(), source);
    task.computation = ComputationHash(compute);
    return task;
}

ProjectTask LoadProjectTask(schema::Project const& project)
{
    return Read(project.root, project.compute);
}

schema::TaskSchema LoadEffectiveTask(std::filesystem::path const& folder)
{
    std::string computeFile;
    std::filesystem::path const manifest = folder / "project.json";
    std::error_code unknown;
    if (std::filesystem::is_regular_file(manifest, unknown))
    {
        Json const document = Json::parse(schema::detail::ReadTextFile(manifest), nullptr, false);
        if (document.is_object() && document.contains("compute") && document.at("compute").is_string())
            computeFile = document.at("compute").get<std::string>();
    }
    return Read(folder, computeFile).effective;
}

} // namespace ppokit::compute
