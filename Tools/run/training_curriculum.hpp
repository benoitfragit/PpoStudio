// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The curriculum of a training: the one that starts or goes on, or the progress of the one that is switched off.
 */
#pragma once

#include "run_options.hpp"
#include "run_setup.hpp"
#include "training_start.hpp"
#include "training_state.hpp"
#include "ppokit/runtime/curriculum.hpp"

#include <filesystem>
#include <optional>

namespace ppokit::tools {

/** @brief Apply CI/client selections to configuration before the common engine owns it. */
runtime::OrchestrationPlan SelectedCurriculumPlan(runtime::OrchestrationPlan plan, Options const& options);

/** @brief The curriculum of a training: the one that runs, or the progress of the one that is switched off. */
struct StartedCurriculum final
{
    /** @brief File of the one that runs; empty when none does. */
    std::filesystem::path file;
    std::optional<runtime::CurriculumEngine> engine;
    std::optional<PausedCurriculum> paused;
};

/** @brief The curriculum a training runs, where it goes on or starts, or the progress it only carries. */
StartedCurriculum StartCurriculum(RunSetup const& setup, Options const& options, TrainingStart const& start);

} // namespace ppokit::tools
