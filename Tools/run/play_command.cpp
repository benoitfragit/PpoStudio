// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Plays episodes of a policy in front of the observers.
 */
#include "play_command.hpp"

#include "campaign.hpp"
#include "policy_choice.hpp"
#include "process_control.hpp"
#include "project_setup.hpp"
#include "step_signals.hpp"
#include "training_messages.hpp"
#include "training_state.hpp"
#include "ppokit/environment/environment_library.hpp"
#include "ppokit/environment/python_game.hpp"
#include "ppokit/eval/evaluation.hpp"
#include "ppokit/runtime/observers.hpp"
#include "ppokit/runtime/step_end.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

namespace ppokit::tools {

int Play(RunSetup const& setup, Options const& options, ipc::Worker* control)
{
    eval::EvaluationSuite const* suite = FindSuite(setup.suites, options.suite);
    SelectedPolicy selected;
    auto const actor = OpenSelectedPolicy(setup, options, suite, selected);
    std::cout << "Policy " << selected.digest << ", context " << selected.source << ".\n";
    auto const episodes = options.episodes.value_or(setup.profile ? setup.profile->inferenceEpisodes : 5U);
    auto const initialSeed = setup.profile ? setup.profile->inferenceSeed : setup.settings.seed + 7919;
    if (setup.profile && (episodes > std::numeric_limits<std::uint32_t>::max()
        || episodes - 1 > std::numeric_limits<std::uint32_t>::max() - initialSeed))
        throw UsageError("inference episode count or seed exceeds the native profile range");
    // A game written in Python plays in its own window, which it opens itself.
    environment::ShowPythonGames(true);
    environment::Environment environment(setup.environment, setup.project.root, initialSeed);
    // Playing shows the policy: what only training moves (a curriculum) stays as it is, at
    // the last save of the training run.
    environment.SetLearning(false);
    if (selected.state)
    {
        environment.RestoreTrainingState(DecodeTrainingState(*selected.state).environment);
    }
    if (auto const stage = PlayedStage(setup, RequestedStage(setup, options), selected))
    {
        environment.ApplyCurriculumStage(stage->name, stage->payload);
    }
    (void)EffectiveWeights(environment, setup.task.rewards.size(), selected.weights);
    runtime::ObserverSet observers(
        setup.task, setup.graphs.observers, setup.environment->Info().agentCapacity, setup.settings.seed);
    AnnounceLiveView(setup);
    StepSignals signals(setup.environment->Info(), setup.task);
    ProcessControl playing(control);
    double returnSum = 0.0;
    std::size_t played = 0;
    while (played < episodes)
    {
        playing.Check();
        if (setup.profile)
        {
            auto const index = static_cast<std::uint32_t>(played);
            environment.ResetInference(initialSeed + index, index, static_cast<std::uint32_t>(episodes),
                signals.current.data(), signals.currentAvailable.data(), signals.World());
        }
        else
        {
            signals.Reset(environment);
        }
        PlayedEpisode const episode =
            PlayEpisode(environment, *actor, signals, observers, Pace{options.realtime, options.stepSeconds}, playing);
        returnSum += episode.episodeReturn;
        ++played;
        std::cout << "episode " << played << ": return " << episode.episodeReturn << ", " << episode.steps
                  << " steps, " << (episode.end == runtime::StepEnd::Terminated ? "terminated" : "truncated")
                  << std::endl;
    }
    std::cout << "mean return over " << played << " episodes: " << returnSum / static_cast<double>(played)
              << std::endl;
    for (std::size_t index = 0; index < observers.Size(); ++index)
    {
        if (!observers.Active(index))
        {
            std::cout << "observer '" << observers.Name(index) << "' stopped: " << observers.Error(index) << '\n';
        }
    }
    return 0;
}

} // namespace ppokit::tools
