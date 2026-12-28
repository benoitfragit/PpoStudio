// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/compute/frozen_policy.cpp
 * @brief A project owns the exact copy it plays. No manifest, run directory or model alias is consulted at run time.
 */
#include "ppokit/compute/frozen_policy.hpp"

#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/compute/policy_actor.hpp"
#include "ppokit/schema/project.hpp"

#include <nlohmann/json.hpp>

#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ppokit::compute {
namespace {

namespace fs = std::filesystem;
using Json = nlohmann::ordered_json;
using Pins = std::map<std::string, std::string>;

void RequireSnapshot(fs::path const& path)
{
    for (auto const& part : path)
    {
        std::string name = part.u8string();
        for (char& letter : name)
            if (letter >= 'A' && letter <= 'Z') letter = static_cast<char>(letter - 'A' + 'a');
        if (name == "latest" || name == "latest.ppokit")
            throw std::runtime_error("policy: choose a specific policy.ppokit outside any 'latest' folder");
    }
}

fs::path Directory(fs::path const& root, std::string const& model)
{
    if (root.empty()) throw std::runtime_error("policy: a project directory is required");
    if (!schema::IsPolicyName(model)) throw std::runtime_error("policy: use a model identifier, never a path or 'latest'");
    fs::path const policies = root / "policies";
    if (fs::is_symlink(policies) || fs::is_symlink(policies / model))
        throw std::runtime_error("policy: policies/" + model + " must be a directory in this project, not a link");
    return policies / model;
}

Pins Digests(fs::path const& folder)
{
    Pins pins;
    for (char const* name : {"policy.ppokit", "network.json", "task.json", "compute.json"})
    {
        fs::path const file = folder / name;
        auto const status = fs::symlink_status(file);
        if (!fs::exists(status) && file.filename() == "compute.json") continue;
        if (!fs::is_regular_file(status))
            throw std::runtime_error("policy: missing file or not a regular file: " + file.string());
        pins.emplace(name, artifacts::Sha256OfFile(file));
    }
    return pins;
}

std::vector<std::string> Outputs(schema::TaskSchema const& task)
{
    std::vector<std::string> names;
    for (auto const& group : task.actions)
        names.insert(names.end(), group.componentNames.begin(), group.componentNames.end());
    return names;
}

Json Node(std::string const& model, Pins const& pins, schema::TaskSchema const& task)
{
    Json inputs = Json::object();
    for (auto const& group : task.observation.groups)
        inputs[group.name] = group.featureNames.empty() ? Json(group.Size()) : Json(group.featureNames);
    return {{"type", "policy"}, {"model", model}, {"sha256", pins}, {"inputs", std::move(inputs)},
        {"outputs", Outputs(task)}, {"every", 1}};
}

void CheckPorts(schema::PolicySpec const& spec, schema::TaskSchema const& task)
{
    auto const& groups = task.observation.groups;
    if (spec.inputs.size() != groups.size())
        throw std::runtime_error("policy '" + spec.model + "': inputs must match its observation groups");
    for (std::size_t i = 0; i < groups.size(); ++i)
    {
        auto const& group = groups[i];
        auto const names = spec.featureNames.find(group.name);
        if (spec.inputs[i].first != group.name || spec.inputs[i].second != group.Size()
            || (names == spec.featureNames.end() ? !group.featureNames.empty() : names->second != group.featureNames))
            throw std::runtime_error("policy '" + spec.model + "': expected input group '" + group.name
                + "' with its original size, names and order");
    }
    if (spec.outputs != Outputs(task))
        throw std::runtime_error("policy '" + spec.model + "': outputs must match its action names in order");
}

} // namespace

Json ImportPolicy(fs::path const& projectRoot, std::string const& model, fs::path const& sourceRoot, fs::path const& policyFile)
{
    fs::path const destination = Directory(projectRoot, model);
    if (sourceRoot.empty() || !fs::is_regular_file(policyFile))
        throw std::runtime_error("policy: choose a project and its trained policy.ppokit file");
    RequireSnapshot(sourceRoot);
    RequireSnapshot(policyFile);

    // A project may name its computation differently or keep an inactive draft beside the task.
    // A standalone bundle has no manifest and uses the conventional name.
    fs::path computation;
    if (fs::exists(sourceRoot / "project.json"))
        computation = schema::LoadProject(sourceRoot).compute;
    else if (fs::exists(fs::symlink_status(sourceRoot / "compute.json")))
        computation = "compute.json";

    fs::create_directories(destination.parent_path());
    fs::path const staged = artifacts::detail::UniqueTemporaryPath(destination, ".importing");
    if (!fs::create_directory(staged)) throw std::runtime_error("policy: cannot create " + staged.string());
    struct Cleanup final
    {
        fs::path const& folder;
        ~Cleanup()
        {
            std::error_code ignored;
            fs::remove_all(folder, ignored);
        }
    } cleanup{staged};
    for (char const* file : {"network.json", "task.json"}) fs::copy_file(sourceRoot / file, staged / file);
    if (!computation.empty())
    {
        RequireSnapshot(computation);
        fs::copy_file(sourceRoot / computation, staged / "compute.json");
    }
    fs::copy_file(policyFile, staged / "policy.ppokit");
    Pins const pins = Digests(staged);
    PolicyActor const actor(staged, pins);
    Json node = Node(model, pins, actor.Task());
    // Check the editor and computation size limits before publishing the directory.
    (void)schema::ParsePolicy(node.dump());
    if (fs::exists(destination))
    {
        if (Digests(destination) != pins)
            throw std::runtime_error("policy: policies/" + model + " already holds another model: choose another name");
    }
    else
        fs::rename(staged, destination);
    return node;
}

std::shared_ptr<PolicyActor const> LoadFrozenPolicy(fs::path const& root, schema::PolicySpec const& spec)
{
    fs::path const folder = Directory(root, spec.model);
    auto actor = std::make_shared<PolicyActor>(folder, spec.sha256);
    CheckPorts(spec, actor->Task());
    return actor;
}

void VerifyPolicyNode(fs::path const& project, Json const& node)
{
    LoadFrozenPolicy(project, schema::ParsePolicy(node.dump()));
}

void VerifyPolicies(fs::path const& root, schema::ComputeSchema const& compute)
{
    for (auto const& block : compute.blocks)
    {
        if (!block.policy) continue;
        try
        {
            LoadFrozenPolicy(root, *block.policy);
        }
        catch (std::exception const& error)
        {
            throw schema::SchemaError("compute.json", "observation.nodes." + block.name, error.what());
        }
    }
}

} // namespace ppokit::compute
