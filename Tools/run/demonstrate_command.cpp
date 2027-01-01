// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Records the decisions of a policy or of the teacher as demonstrations.
 */
#include "demonstrate_command.hpp"

#include "actors.hpp"
#include "campaign.hpp"
#include "demonstration_tools.hpp"
#include "policy_choice.hpp"
#include "process_control.hpp"
#include "reward_weights.hpp"
#include "step_signals.hpp"
#include "training_state.hpp"
#include "ppokit/demonstrations/demonstrations.hpp"
#include "ppokit/environment/environment_library.hpp"
#include "ppokit/eval/evaluation.hpp"
#include "ppokit/runtime/observers.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "ppokit/schema/train_schema.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::tools {

namespace fs = std::filesystem;

int Demonstrate(RunSetup const& setup, Options const& options, ipc::Worker* control)
{
    if (setup.task.maximumAgents > 1) throw UsageError("demonstrate records one agent, and this project is a team");
    for (eval::EvaluationSuite const& suite : setup.suites)
    {
        // A Python game starts episode e of the seed s with s x 1000003 + e, folded to 31 bits (PythonSeed): refused too.
        auto const folded = [](std::uint64_t seed) { return (seed ^ (seed >> 32U)) & 0x7FFFFFFFU; };
        bool const played = std::any_of(suite.seeds.begin(), suite.seeds.end(), [&](std::uint64_t seed) {
            if (options.demonstrationSeed == seed) return true;
            for (std::uint64_t episode = 0; episode < suite.Episodes(); ++episode)
                if (folded(options.demonstrationSeed) == folded(seed * 1000003U + episode)) return true;
            return false;
        });
        if (played)
            throw UsageError("--seed " + std::to_string(options.demonstrationSeed) + " is a seed of the suite '" + suite.name
                + "': the agent would be scored on episodes it was shown");
    }
    Options source = options;
    source.teacher = !options.best && options.model.empty() && options.policy.empty();
    std::string const name = !options.demonstrationName.empty() ? options.demonstrationName : source.teacher ? "teacher" : "model";
    fs::path const file = tools::RecordingPath(setup.project, name);
    tools::RequireRecording(file);
    SelectedPolicy selected;
    std::unique_ptr<Actor> const actor = OpenSelectedPolicy(setup, source, nullptr, selected);

    environment::Environment environment(setup.environment, setup.project.root, options.demonstrationSeed);
    environment.SetLearning(false);
    if (selected.state) environment.RestoreTrainingState(DecodeTrainingState(*selected.state).environment);
    if (selected.stage) environment.ApplyCurriculumStage(selected.stage->name, selected.stage->payload);
    std::vector<double> requestedWeights;
    if (!options.rewardWeights.empty()) requestedWeights = RequestedWeights(setup, LibraryWeights(setup, environment), options.rewardWeights);
    // The rewards of the file are counted with them.
    std::vector<double> const weights = EffectiveWeights(environment, setup.task.rewards.size(), requestedWeights);
    runtime::ObserverSet observers(setup.task, {}, 1, setup.settings.seed);
    StepSignals signals(setup.environment->Info(), setup.task);
    demonstrations::Recorder recorder(setup.task);
    std::uint64_t const episodes = options.episodes.value_or(DefaultDemonstrationEpisodes);
    ProcessControl playing(control);
    double returns = 0.0;
    for (std::uint64_t episode = 0; episode < episodes; ++episode)
    {
        signals.Reset(environment);
        EpisodeRecording recording;
        recording.decisions = &recorder;
        returns += PlayEpisode(environment, *actor, signals, observers, Pace{}, playing, recording).episodeReturn;
    }
    returns /= static_cast<double>(episodes);
    tools::SaveRecording(file, recorder, setup.task,
        {source.teacher ? "teacher" : selected.role, selected.digest, options.demonstrationSeed, episodes, returns,
            weights});
    std::cout << "Recorded " << episodes << (episodes == 1 ? " episode" : " episodes") << ", mean return " << returns << ": "
              << file.string() << '\n';
    tools::PrintDemonstrations(std::cout, demonstrations::LoadDemonstrations(setup.project.root, setup.task), setup.task);
    if (!setup.plan.Imitates())
        std::cout << "To learn from them, write \"algorithm\": \"imitation\" in training.json, then ppokit-run train.\n";
    return 0;
}

} // namespace ppokit::tools
