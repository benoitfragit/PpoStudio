// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/training_state.hpp
 * @brief The training state published with a generation: environments, curriculum, self-play.
 */
#pragma once

#include "opponents.hpp"
#include "ppokit/editor/run_training_state.hpp"
#include "ppokit/runtime/curriculum.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace ppokit::tools {

/** @brief Transactional training state stored in one publication generation: the Studio reads it with the same reader. */
using TrainingStateEnvelope = editor::RunTrainingState;

/**
 * @brief Progress of a curriculum that is switched off, carried unchanged from generation to
 *        generation so that switching it on again continues where it stopped.
 */
struct PausedCurriculum final
{
    /** @brief CurriculumEngine::StateJson of the last generation trained with the curriculum. */
    std::string state;
    /** @brief Update of that generation; the updates trained since count for no stage. */
    std::uint64_t since = 0;
};

TrainingStateEnvelope DecodeTrainingState(std::string const& text);

/**
 * @brief The state published with a generation.
 * @param environments Training state of each environment of the run, environment 0 first. A
 *        single environment is written as before several could step together.
 * @param curriculum The curriculum that runs, or nullptr.
 * @param paused Without a running curriculum: the progress of the one switched off, or nullptr.
 */
std::string EncodeTrainingState(std::vector<std::string> environments, runtime::CurriculumEngine const* curriculum,
    PausedCurriculum const* paused, tools::Competition const* competition);

} // namespace ppokit::tools
