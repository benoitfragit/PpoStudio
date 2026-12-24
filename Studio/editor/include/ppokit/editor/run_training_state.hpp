// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/editor/run_training_state.hpp
 * @brief The state ppokit-run publishes with each generation of a training
 *        ("ppokit.run-training-state/1"), read by ppokit-run when it resumes and by the Studio
 *        when it says what the next Train will do: one reader for both.
 * @details The state of each environment, and the progress of the curriculum when the project
 * ran one:
 *
 * @code{.json}
 * { "schema": "ppokit.run-training-state/1", "environment": "...", "other_environments": ["..."],
 *   "curriculum": "{ ...CurriculumEngine::StateJson... }", "curriculum_paused_since": 53 }
 * @endcode
 *
 * "curriculum_paused_since" is there while the curriculum is switched off: the progress is
 * then the one of the last generation trained with it, carried unchanged. A text that is not
 * this envelope is the state of the single environment of a run of an earlier version. No GUI.
 *
 * @code
 * RunTrainingState const state = DecodeRunTrainingState(generation.state);
 * if (state.curriculum) engine.RestoreJson(*state.curriculum);
 * @endcode
 */
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::editor {

/** @brief Schema of the state ppokit-run publishes with a generation. */
inline constexpr char RunTrainingStateSchema[] = "ppokit.run-training-state/1";

/** @brief Training state stored in one publication generation. */
struct RunTrainingState final
{
    /** @brief Training state of environment 0, the only one of a single-environment run. */
    std::string environment;
    /** @brief Training states of environments 1, 2... of a run that steps several together. */
    std::vector<std::string> otherEnvironments;
    /** @brief runtime::CurriculumEngine::StateJson of the curriculum; nothing when none ever ran. */
    std::optional<std::string> curriculum;
    /**
     * @brief Set when `curriculum` is the progress of a curriculum that is switched off: the
     *        update of the last generation trained with it.
     */
    std::optional<std::uint64_t> curriculumPausedSince;
};

/**
 * @brief Reads the state of a generation (runtime::PublishedGeneration::state).
 * @param text The published state; a text of another shape is taken as the state of the one
 *        environment of an earlier version.
 * @throws std::runtime_error when the envelope lacks its environment state or holds a field
 *         of another type.
 */
RunTrainingState DecodeRunTrainingState(std::string const& text);

} // namespace ppokit::editor
