// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The policy a command plays, and the curriculum stage it plays it in.
 */
#pragma once

#include "actors.hpp"
#include "campaign.hpp"
#include "run_options.hpp"
#include "run_setup.hpp"
#include "ppokit/eval/evaluation.hpp"
#include "ppokit/schema/policy_reference.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::tools {

/**
 * @brief The stage play or eval was asked to play (--curriculum-stage NAME), read from the
 *        project's curriculum whether it is switched on or not; nothing without the option.
 * @details The policy keeps its saved context (the environment's training state); the stage
 * is applied on top of it, as a training applies it between two episodes.
 * @throws UsageError when the project declares no curriculum or has no such stage.
 */
std::optional<CurriculumEvaluationContext> RequestedStage(RunSetup const& setup, Options const& options);

/**
 * @brief The HISTORICAL_BEST of models.json: the BEST of its suite until a campaign promotes one.
 * @return Null when the project declares none.
 */
schema::PolicyReference const* PackagedBest(std::vector<schema::PolicyReference> const& references) noexcept;

/**
 * @brief Requires the file of a model of models.json to be the one declared there.
 * @throws std::runtime_error when it is missing, or when its SHA-256 or its update is another.
 */
void RequireReference(schema::PolicyReference const& reference);

/** @brief Policy generation and evaluation context resolved together. */
struct SelectedPolicy final
{
    std::filesystem::path file;
    std::optional<std::uint64_t> update;
    std::optional<std::string> state;
    std::string source;
    std::string digest;
    std::string role;
    schema::PolicyReference const* reference = nullptr;
    std::vector<double> weights;
    /** @brief The curriculum stage applied on top of `state`: the one its BEST campaign played, if any. */
    std::optional<CurriculumEvaluationContext> stage;
    /**
     * @brief Set when the BEST loaded is not the one of the suite played, which keeps none: the
     *        suite that keeps it. The model is then announced as "BEST of '<suite>'".
     */
    std::string bestOf;
};

/**
 * @brief The curriculum stage applied on top of the selected context: the one asked
 *        (--curriculum-stage), else the one the selected BEST's campaign applied, else none.
 */
std::optional<CurriculumEvaluationContext> PlayedStage(RunSetup const& setup,
    std::optional<CurriculumEvaluationContext> const& requested, SelectedPolicy const& selected);

SelectedPolicy ChoosePolicy(RunSetup const& setup, Options const& options, eval::EvaluationSuite const* suite);

/**
 * @brief The policy play or eval uses, chosen and opened together: a training may save a new
 *        generation between the two, or have been killed during its last save
 *        (runtime::ReadPublished).
 */
std::unique_ptr<Actor> OpenSelectedPolicy(RunSetup const& setup, Options const& options, eval::EvaluationSuite const* suite,
    SelectedPolicy& selected);

} // namespace ppokit::tools
