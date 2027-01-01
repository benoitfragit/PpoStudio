// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief What a training starts from: the checkpoint of the project with the states saved beside it, or nothing.
 */
#pragma once

#include "collection.hpp"
#include "run_options.hpp"
#include "run_setup.hpp"
#include "trainee.hpp"
#include "training_state.hpp"
#include "ppokit/runtime/curriculum.hpp"
#include "ppokit/runtime/publication.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <vector>

namespace ppokit::tools {

/**
 * @brief The states saved beside a checkpoint that was published without them.
 * @return Nothing when none was ever saved: the environments keep the state they read themselves.
 * @throws std::runtime_error when states were saved but none of the checkpoint's update.
 */
std::optional<TrainingStateEnvelope> StatesBesideCheckpoint(std::filesystem::path const& checkpoints, std::uint64_t updates);

/**
 * @brief The environments of a training whose generators are its own (training.json "random"), as they start.
 * @param resumed A training that goes on; a new one forgets what the environments may have read of an earlier one.
 * @param saved What its environments were at; nothing for those that keep the state they read themselves.
 */
CollectionStart StartOfEnvironments(RunSetup const& setup, std::uint64_t seed, bool resumed,
    std::optional<TrainingStateEnvelope> const& saved, runtime::CurriculumEngine const* curriculum);

/** @brief Seed of the environments of a training that starts, or starts again, at update `update`. */
std::uint64_t EnvironmentSeedAt(RunSetup const& setup, std::uint64_t update);

/**
 * @brief Whether a training goes on from the checkpoint of the project; it starts a new run otherwise.
 * @throws std::runtime_error when the checkpoint is missing, or when the BEST files belong to another suite.
 */
bool ResumesTraining(RunSetup const& setup, Options const& options);

/** @brief What a training starts from: the checkpoint it resumes, or nothing. */
struct TrainingStart final
{
    bool resume = false;
    /** @brief Update of the checkpoint; 0 for a new run. */
    std::uint64_t update = 0;
    /** @brief The generation of the checkpoint; nothing for one that predates them. */
    std::optional<runtime::PublishedGeneration> generation;
    /** @brief The state of that generation. */
    std::optional<TrainingStateEnvelope> state;
};

/** @brief Loads the checkpoint of a training that resumes, and says so. */
TrainingStart LoadStart(RunSetup const& setup, Trainee& trainee, bool resume);

/** @brief The reward weights the checkpoint was trained with; empty for a new run, which takes those of the environment library. */
std::vector<double> FormerWeights(RunSetup const& setup, TrainingStart const& start);

} // namespace ppokit::tools
