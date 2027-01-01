// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief What `bench` and `computers estimate` measure: a copy of the project, trained from nothing.
 */
#pragma once

#include "collection.hpp"
#include "project_copy.hpp"
#include "run_options.hpp"
#include "run_setup.hpp"
#include "temporary_folder.hpp"
#include "trainee.hpp"

#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>

namespace ppokit::tools {

/**
 * @brief A project copied as sweep and tune copy it (CopyProject: without its
 *        checkpoints, hidden folders and build trees) into a folder of its own, removed at the
 *        end, also when the bench is stopped by a signal (it then ends at an update boundary).
 */
class ProjectCopy final
{
public:
    /** @param notes Told what is not copied. */
    explicit ProjectCopy(std::filesystem::path const& project, std::ostream& notes = std::cout)
    {
        if (!std::filesystem::is_directory(project)) throw std::runtime_error("no project folder at " + project.string());
        // The runs of the project stay where they are: the bench starts from nothing.
        PackedProject const copy = CopyProject(project, folder_.Path() / "project");
        notes << copy.notes << std::flush;
        project_ = copy.loaded.root;
    }
    ProjectCopy(ProjectCopy const&) = delete;
    ProjectCopy& operator=(ProjectCopy const&) = delete;

    /** @brief The copied project, in the folder this removes. */
    std::filesystem::path const& Project() const noexcept { return project_; }

private:
    TemporaryFolder folder_{"bench"};
    std::filesystem::path project_;
};

/** @brief The seed of a fresh training run that does not draw its own. */
std::uint64_t BenchSeed(RunSetup const& setup);

/** @brief The stage a new training of this project starts with; nothing without a curriculum. */
std::optional<StageToPlay> FirstStage(RunSetup const& setup, Options const& options);

#if PPOSTUDIO_DISTRIBUTED
/** @brief A new learner of `setup`, on the threads asked for. */
std::unique_ptr<Trainee> MeasuredTrainee(RunSetup const& setup, Options const& options);
#endif

} // namespace ppokit::tools
