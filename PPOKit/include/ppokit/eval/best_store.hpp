// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/eval/best_store.hpp
 * @brief The BEST of a project: `checkpoints/best/<suite>.json`, the policy it evaluated and
 *        the training checkpoint of the same update.
 * @details A campaign that passes every gate of its suite and ranks above the current BEST
 * (eval::RanksAbove on the suite's "best" criteria) replaces it. The BEST keeps the networks
 * and their optimizers, not only the actor: `best/policy.<ext>` is the policy that was
 * evaluated and `best/training.<ext>` the training checkpoint published with it, so a training
 * can be taken up again from the BEST. Both files have fixed names: other programs (an
 * opponent of another project, a workflow) read the BEST policy at a path that does not
 * change from one promotion to the next.
 *
 * A promotion is committed by its manifest. The new files are first written whole beside the
 * current ones (`<name>.new`) and checked against their SHA-256; the manifest, which names
 * both digests, is then replaced atomically; the new files finally take their fixed names.
 * A promotion interrupted before the manifest leaves the previous BEST untouched; one
 * interrupted after it is finished by the next reader or writer (the `.new` file whose
 * digest the manifest names takes its place). ReadBest checks both files against the manifest.
 *
 * @code{.json}
 * { "schema": "ppokit.best/2", "suite": "validation", "update": 250,
 *   "policy": "policy.ppokit", "sha256": "3f2a9c0d...",
 *   "training": "training.ppokit", "training_sha256": "9b1e44c7...",
 *   "report": { ... EvaluationReport::ToJson ... } }
 * @endcode
 *
 * "training" is absent when a BEST was promoted without its training checkpoint (a policy
 * converted from an archive, a manifest written before the BEST kept it). Manifests written
 * before the fixed names call their policy by its content (`<suite>_<update>_<digest>`); they
 * are still read, and the file they name is removed when a promotion replaces it.
 *
 * A project keeps one BEST: the fixed names belong to the suite that declares "best".
 *
 * Under a common curriculum the BEST follows the stage being learned (eval::RanksAbove): the
 * metrics of two stages do not compare, so a campaign of a later stage replaces the BEST of
 * an earlier one. The BEST of the stage the project leaves is not lost: it is kept, policy,
 * training checkpoint and manifest, in `best/stages/<stage>/` (StageBestDirectory), one per
 * stage. best/ itself stays the BEST of the furthest stage reached, at its fixed names.
 * Switching the curriculum on or off compares no better: the BEST replaced then is kept the
 * same way, in the folder of its stage or, when it was trained without a curriculum, in
 * `best/stages/standard.training/` (StandardBestDirectory).
 */
#pragma once

#include "ppokit/eval/evaluation.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::eval {

/**
 * @brief The curriculum stage a campaign applied on top of the environment state (its name and
 *        payload, as the environment received them): replaying the campaign needs both.
 */
struct CampaignStage final
{
    std::string name;
    std::string payload;
};

/** @brief The current BEST of a suite. */
struct BestRecord final
{
    std::uint64_t update = 0;
    /** @brief Absolute path of its policy file. */
    std::filesystem::path policy;
    /** @brief SHA-256 of the policy file. */
    std::string sha256;
    /** @brief Absolute path of the training checkpoint of the same update; empty when the BEST has none. */
    std::filesystem::path training;
    /** @brief SHA-256 of the training checkpoint; empty when the BEST has none. */
    std::string trainingSha256;
    EvaluationReport report;
    /** @brief The environment state used for this campaign (absent in legacy records). */
    std::optional<std::string> environmentState;
    /**
     * @brief The curriculum stage the campaign applied on top of environmentState; absent when
     *        it applied none, and in records written before it was kept.
     * @details environmentState stays the training state (what a training resumed from the BEST
     *          restores); this stage is what a replay of the campaign applies after it.
     */
    std::optional<CampaignStage> campaignStage;
    std::vector<double> rewardWeights;
};

/** @brief What a campaign offers as the BEST: the policy it evaluated and the training checkpoint of that update. */
struct BestCandidate final
{
    /** @brief The policy file the campaign's actor was opened from. */
    std::filesystem::path policy;
    /** @brief The training checkpoint published with that policy (networks and optimizers). */
    std::filesystem::path training;
    /** @brief SHA-256 of the training checkpoint, as published with the policy. */
    std::string trainingSha256;
};

/** @brief `checkpoints/best/<suite>.json`. */
std::filesystem::path BestManifest(std::filesystem::path const& checkpoints, std::string const& suite);

/**
 * @brief `checkpoints/best/stages/<stage>`: where the BEST of a curriculum stage is kept once
 *        the project's BEST has moved to a later stage.
 * @details The folder is named after the stage when its name is made of letters, digits,
 *          '_' and '-' (at most 64), and "stage-<position from 1>" otherwise.
 */
std::filesystem::path StageBestDirectory(std::filesystem::path const& checkpoints, CurriculumStage const& stage);

/**
 * @brief `checkpoints/best/stages/standard.training`: where the best BEST trained without a
 *        curriculum is kept once a curriculum took its place. No stage folder has this name.
 */
std::filesystem::path StandardBestDirectory(std::filesystem::path const& checkpoints);

/**
 * @brief The BEST kept for `stage`, if the project's BEST left that stage.
 * @throws std::runtime_error for a damaged manifest, a missing file, or a file that does
 *         not match the manifest's SHA-256.
 */
std::optional<BestRecord> ReadStageBest(std::filesystem::path const& checkpoints, std::string const& suite,
    CurriculumStage const& stage);

/** @brief The BEST of `suite` kept from the training without a curriculum, checked as ReadStageBest checks. */
std::optional<BestRecord> ReadStandardBest(std::filesystem::path const& checkpoints, std::string const& suite);

/**
 * @brief Removes the temporary files that promotions of killed runs left in best/ and its stage
 *        folders, beside the files their manifests name; nothing else. What cannot be removed stays.
 */
void RemoveAbandonedBestFiles(std::filesystem::path const& checkpoints) noexcept;

/**
 * @brief Enumerate the run's BEST manifests and the files they keep, for archiving on a fresh start.
 * @param checkpoints Directory containing best/.
 * @param configured Current suites. Manifests also identify suites removed from eval/.
 * @param policyFile Published actor path. Its extension identifies former generations of configured suites.
 * @return Files owned by PPOKit, once each, every manifest after the files it names, and the best/stages folder when there is one.
 *         Native gate directories have their own lifecycle.
 */
std::vector<std::filesystem::path> BestRunFiles(std::filesystem::path const& checkpoints,
    std::vector<EvaluationSuite> const& configured, std::filesystem::path const& policyFile);

/**
 * @brief The BEST of `suite`, if it has one.
 * @details Finishes a promotion that was interrupted after its manifest was written.
 * @throws std::runtime_error for a damaged manifest, a missing file, or a file that does
 *         not match the manifest's SHA-256.
 */
std::optional<BestRecord> ReadBest(std::filesystem::path const& checkpoints, std::string const& suite);

/**
 * @brief Refuses to rank the BEST with `suite` while its files belong to another suite, one that was renamed or ranks no more.
 * @details OfferBest refuses it too, but only at the first campaign that passes: a training that goes on asks before it starts.
 * @param candidate The files its campaigns will offer; the BEST files take their extensions.
 * @throws std::runtime_error naming the suite that keeps the files, and what to do.
 */
void RequireFreeBest(std::filesystem::path const& checkpoints, std::string const& suite, BestCandidate const& candidate);

/**
 * @brief Makes the candidate of `update` the BEST of `suite` when `report` passed every gate
 *        and ranks above the current BEST (always when there is none).
 * @param checkpoints The project's checkpoints folder.
 * @param suite The suite of the campaign; each suite has its own BEST.
 * @param update Update the candidate was saved at.
 * @param candidate The evaluated policy and its training checkpoint; both are copied after
 *        their bytes are checked (the policy against the evaluated actor, the training
 *        checkpoint against the digest published with it).
 * @param report The campaign result, including the SHA-256 captured when its actor was opened.
 * @param environmentState Environment training state used for the campaign, kept with the BEST.
 * @param rewardWeights Reward weights in force at that update, kept with the BEST.
 * @param campaignStage Curriculum stage the campaign applied on top of environmentState, kept
 *        with the BEST ("campaign_stage") so that a replay plays what the campaign scored.
 * @return True when the manifest now names it.
 * @throws std::runtime_error when a copy cannot be made or checked, when the current BEST
 *         cannot be read, or when the BEST files belong to another suite; the previous
 *         manifest and its files are then unchanged.
 */
bool OfferBest(std::filesystem::path const& checkpoints, EvaluationSuite const& suite, std::uint64_t update,
    BestCandidate const& candidate, EvaluationReport const& report,
    std::optional<std::string> const& environmentState = std::nullopt,
    std::vector<double> const& rewardWeights = {}, std::optional<CampaignStage> const& campaignStage = std::nullopt);

} // namespace ppokit::eval
