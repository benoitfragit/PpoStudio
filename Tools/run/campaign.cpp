// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "campaign.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <thread>

namespace ppokit::tools {

namespace {
/** @brief An evaluation episode longer than this is an error: the environment must end its episodes. */
constexpr std::size_t MaximumEvaluationSteps = 10000000;
} // namespace

void PaceStep(Pace const& pace, PlayControl& control)
{
    if (!pace.realtime) return;
    auto const duration = std::chrono::duration<double>(pace.stepSeconds);
    auto const end = std::chrono::steady_clock::now() + duration;
    auto now = std::chrono::steady_clock::now();
    while (now < end)
    {
        control.Check();
        std::this_thread::sleep_until(std::min<decltype(end)>(end, now + std::chrono::milliseconds(10)));
        now = std::chrono::steady_clock::now();
    }
}

PlayedEpisode PlayEpisode(environment::Environment& environment, Actor& actor, StepSignals& signals,
    runtime::ObserverSet& observers, Pace const& pace, PlayControl& control,
    EpisodeRecording const& recording, tools::Opponent* opponent)
{
    PlayedEpisode played;
    actor.Enter(environment, signals);
    actor.StartEpisode();
    if (recording.decisions) recording.decisions->StartEpisode();
    if (recording.xray) recording.xray->StartEpisode(recording.episode);
    recording.Record(signals, 0);
    while (!runtime::EndsEpisode(played.end))
    {
        control.Check();
        if (played.steps == MaximumEvaluationSteps)
        {
            throw std::runtime_error("an episode exceeded " + std::to_string(MaximumEvaluationSteps)
                + " steps: the environment must terminate or truncate its episodes");
        }
        actor.Act(signals);
        if (opponent) opponent->Decide(environment);
        if (recording.xray)
            recording.xray->Decide(signals.current.data(), signals.currentAvailable.data(), signals.action.data());
        played.end = signals.Step(environment, observers);
        if (recording.decisions)
            recording.decisions->Add(signals.current.data(), signals.Commands(), static_cast<float>(signals.TeamReward()),
                played.end == runtime::StepEnd::Terminated);
        // Before Advance: the probe reads the state the step led to when it ended the episode.
        if (recording.xray)
            recording.xray->Close(signals.rewards.data(), signals.channels.empty() ? nullptr : signals.channels.data(),
                played.end, signals.observation.data(), signals.available.data());
        played.episodeReturn += signals.TeamReward();
        ++played.steps;
        recording.Record(signals, played.steps);
        if (!runtime::EndsEpisode(played.end))
        {
            signals.Advance();
        }
        PaceStep(pace, control);
    }
    return played;
}

std::string BlockForOneThread(schema::BlockNetworkSpec const& network)
{
    for (schema::BlockSpec const& block : network.blocks)
        if (block.type == schema::BlockType::Component && !block.component.manifest->capabilities.threadSafe) return block.name;
    return {};
}

std::vector<double> EffectiveWeights(environment::Environment& environment, std::size_t channels,
    std::vector<double> const& requested)
{
    std::vector<double> weights(channels);
    environment.Weights(weights.data());
    if (requested.empty() || requested == weights) return weights;
    if (requested.size() != channels || !std::all_of(requested.begin(), requested.end(),
            [](double value) { return std::isfinite(value); }))
        throw std::runtime_error("evaluation reward vector is incompatible with the task");
    environment.SetWeights(requested.data());
    environment.Weights(weights.data());
    return weights;
}

} // namespace ppokit::tools
