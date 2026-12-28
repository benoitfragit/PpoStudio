// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once

#include "ppokit/schema/compute_schema.hpp"

#include <filesystem>
#include <memory>
#include <string>

#include <nlohmann/json_fwd.hpp>

namespace ppokit::compute {

class PolicyActor;

/** @brief Copies and checks an explicit policy before publishing its folder. Returns the node for compute.json. */
nlohmann::ordered_json ImportPolicy(std::filesystem::path const& projectRoot, std::string const& model,
    std::filesystem::path const& sourceRoot, std::filesystem::path const& policyFile);

/** @brief Checks a policy even while the draft has unconnected ports. */
void VerifyPolicyNode(std::filesystem::path const& project, nlohmann::ordered_json const& node);

/** @brief Checks every pin and every port before the editor or network accepts the computation. */
void VerifyPolicies(std::filesystem::path const& root, schema::ComputeSchema const& compute);

/** @brief The immutable starting point for the runners of a plan. */
std::shared_ptr<PolicyActor const> LoadFrozenPolicy(std::filesystem::path const& root, schema::PolicySpec const& spec);

} // namespace ppokit::compute
