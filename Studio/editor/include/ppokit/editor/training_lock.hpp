// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/editor/training_lock.hpp
 * @brief Whether a training writes in a project now, whoever started it: ppokit-run says it in
 *        its reports, the Studio on its pages.
 * @details A training keeps the writer lock of its checkpoints folder while it runs
 * (runtime::WriterLock). The lock is tried and released at once. No GUI.
 *
 * @code
 * bool const trains = ReadTrainingLock(project.Journal()) == TrainingLock::Held;
 * @endcode
 */
#pragma once

#include <filesystem>

namespace ppokit::editor {

/** @brief What the writer lock beside a journal says. */
enum class TrainingLock
{
    None, ///< Nothing is known: no lock file, or one this user cannot open.
    Free, ///< No program holds it: the last training has ended.
    Held  ///< A training runs.
};

/**
 * @brief Reads the writer lock of the folder of a training journal.
 * @details Nothing is created in a folder that has no lock.
 */
TrainingLock ReadTrainingLock(std::filesystem::path const& journal);

} // namespace ppokit::editor
