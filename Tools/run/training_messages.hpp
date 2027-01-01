// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief What a training tells the person on the console, before its first update and after its last one.
 */
#pragma once

#include "run_options.hpp"
#include "run_setup.hpp"
#include "training_environments.hpp"
#include "ppokit/schema/project.hpp"

#include <cstddef>

namespace ppokit::tools {

/**
 * @brief Says that the live view will show nothing of this project: a frame of its world is larger
 *        than a datagram, so none is sent. A replay takes it.
 */
void AnnounceLiveView(RunSetup const& setup);

/** @brief Says how many threads play the environments of a training apart from its learner. */
void AnnounceApart(std::size_t environments, std::size_t threads);

/** @brief Says how a run of several environments collects; a run of one prints what it always did. */
void AnnounceCollection(RunSetup const& setup, TrainingEnvironments const& environments);

/**
 * @brief What to do after a training, for someone at a terminal: the lines of the project's
 *        README.md that evaluate the agent and show it, with the project as it was given.
 * @details Evaluated on the suite kept for the final check when there is one (it does not run
 * during training: the confirmation suite of the templates), else on the suites of eval/.
 * Watched, for a project with a Visualiseur: a replay of the suite that followed the
 * training, then the viewer on it. Without one, or without a suite to replay, play prints
 * what each episode returned.
 */
void PrintNextSteps(RunSetup const& setup, Options const& options);

/**
 * @brief What a training by imitation learns from, before it starts.
 * @throws std::exception for demonstrations that cannot be used, and for a curriculum, which only changes what is played.
 */
void AnnounceImitation(RunSetup const& setup, Options const& options);

/** @brief Says how many updates of this session only fill the replay memory, when some do. */
void AnnounceFilling(RunSetup const& setup, bool resumed);

/** @brief Says what the copy of a teacher is worth, at the end of a training by imitation. */
void PrintCopyScore(schema::Project const& project);

} // namespace ppokit::tools
