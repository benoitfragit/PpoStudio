// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/runtime/publication.hpp
 * @brief Recoverable publication of a learner, its policy and their environment state.
 */
#pragma once

#include "ppokit/schema/project.hpp"

#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

namespace ppokit::runtime {

struct PublishedGeneration final
{
    std::uint64_t update;
    std::string trainingDigest;
    std::string policyDigest;
    std::string state;
    /** @brief Reward weights in force from the next collection of this generation; never empty. */
    std::vector<double> rewardWeights;
    /**
     * @brief Evaluation suites whose campaign on this generation is still to run ("pending_campaigns");
     *        empty once they are complete, and in the manifests written before it was recorded.
     */
    std::vector<std::string> pendingCampaigns;
};

/**
 * @brief Requires ownership of the training outputs. A prepared generation is replayable after process exit.
 * @param pendingCampaigns Suites to run on this generation, committed with it: a run interrupted
 *        before they are complete leaves them to the next one.
 */
void PublishGeneration(schema::Project const& project, std::uint64_t update, std::string const& state,
    std::vector<double> const& weights, std::function<void(std::filesystem::path const&, std::filesystem::path const&)> const& save,
    std::vector<std::string> const& pendingCampaigns = {});

/** @brief Records the campaigns still to run on the published generation, which is otherwise unchanged. */
void SetPendingCampaigns(schema::Project const& project, std::vector<std::string> const& pendingCampaigns);

/**
 * @brief Finish a prepared generation before fresh training or resume, holding the writer lock;
 *        the temporary files that killed runs left beside the run's files are removed.
 */
void RecoverPublication(schema::Project const& project);

/** @brief Whether a save is being installed, or was interrupted while it was. */
bool SaveInProgress(schema::Project const& project);

/**
 * @brief Runs `read`, which opens the published generation, for a command that does not train.
 * @details A failure may only mean that a save is in progress. While a training holds the
 * writer lock, `read` is tried again for a moment. Otherwise a save that a killed training
 * left halfway is finished under that lock and `read` runs a last time.
 * @param outputs The files a training owns, as it gives them to its WriterLock.
 * @throws What the last `read` threw; std::runtime_error when the save was interrupted and the
 *         folder cannot be written.
 */
void ReadPublished(schema::Project const& project, std::vector<std::filesystem::path> const& outputs,
    std::function<void()> const& read);

/**
 * @brief Read the committed manifest for display, without opening the learner or actor.
 * @return Empty when the project has no published manifest.
 * @throws std::runtime_error if publication is in progress or the output paths differ.
 */
std::optional<PublishedGeneration> ReadPublicationManifest(schema::Project const& project);

/** @brief Verify the manifest against both artifacts and the environment sidecar before using a generation. */
std::optional<PublishedGeneration> VerifyPublication(schema::Project const& project);

} // namespace ppokit::runtime
