// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/run_setup.hpp
 * @brief What a command of ppokit-run works on: the project, its schemas and its libraries.
 */
#pragma once

#include "xray_probe.hpp"
#include "ppokit/core/ppo_settings.hpp"
#include "ppokit/environment/environment_library.hpp"
#include "ppokit/eval/evaluation.hpp"
#include "ppokit/network/network_library.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/policy_reference.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "ppokit/schema/train_schema.hpp"
#include <cstddef>
#include <memory>
#include <optional>
#include <vector>

namespace ppokit::tools {

/** @brief A project, its task and observers, and its two libraries, checked together. */
using RunSetupNetwork = std::shared_ptr<network::NetworkLibrary const>;

struct RunSetup final
{
    schema::Project project;
    schema::TaskSchema task;
    schema::BlockGraphSchema graphs;
    /** @brief training.json, or its defaults without one; the values below are read from it. */
    schema::TrainingPlan plan;
    core::PpoSettings settings;
    /** @brief training.json "sequence_length": the sequences a network with memory is trained through. */
    std::size_t sequenceLength = tools::XrayProbeSetup::DefaultSequenceLength;
    /** @brief Environments a training run steps together (training.json "environments"). */
    std::size_t environments = 1;
    /** @brief Environment steps collected per update, all environments together (training.json "rollout_steps"). */
    std::size_t rolloutSteps = core::PpoParameterValues{}.RolloutSteps();
    std::optional<PpokitRunProfileV1> profile;
    std::shared_ptr<environment::EnvironmentLibrary const> environment;
    std::shared_ptr<network::NetworkLibrary const> network;
    /** @brief Suites of eval/, in file-name order. */
    std::vector<eval::EvaluationSuite> suites;
    std::vector<schema::PolicyReference> references;
};

} // namespace ppokit::tools
