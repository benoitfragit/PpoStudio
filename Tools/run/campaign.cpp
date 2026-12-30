// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "campaign.hpp"
#include "stop_request.hpp"
#include "training_state.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <thread>
#include <utility>

namespace ppokit::tools {

namespace {
/** @brief An evaluation episode longer than this is an error: the environment must end its episodes. */
constexpr std::size_t MaximumEvaluationSteps = 10000000;
} // namespace

void CheckPlaying(ipc::Worker* control)
{
    if (tools::StopSignals::Requested()) throw RunStopped{};
    if (control && !control->Continue(&tools::StopSignals::Requested)) throw RunStopped{};
}

void PaceStep(Pace const& pace, ipc::Worker* control)
{
    if (!pace.realtime) return;
    auto const duration = std::chrono::duration<double>(pace.stepSeconds);
    if (!control) { std::this_thread::sleep_for(duration); return; }
    auto const end = std::chrono::steady_clock::now() + duration;
    auto now = std::chrono::steady_clock::now();
    while (now < end)
    {
        CheckPlaying(control);
        std::this_thread::sleep_until(std::min<decltype(end)>(end, now + std::chrono::milliseconds(10)));
        now = std::chrono::steady_clock::now();
    }
}

PlayedEpisode PlayEpisode(environment::Environment& environment, Actor& actor, StepSignals& signals,
    runtime::ObserverSet& observers, Pace const& pace, ipc::Worker* control,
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
        CheckPlaying(control);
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
eval::EvaluationReport RunCampaign(RunSetup const& setup, eval::EvaluationSuite const& suite, Actor& actor,
    runtime::ObserverSet& observers, std::optional<std::string> const& trainingState,
    std::vector<double> const& weights, ipc::Worker* control, nlohmann::json* context,
    CurriculumEvaluationContext const* curriculum, view::ReplayWriter* replay,
    std::uint64_t recordedEpisodes, tools::XrayProbe* xray,
    tools::Opponent* opponent)
{
    eval::EvaluationReport report;
    report.suite = suite.name;
    runtime::MatchRecord matches;
    if (curriculum) report.curriculum = eval::CurriculumStage{curriculum->index, curriculum->name};
    StepSignals signals(setup.environment->Info(), setup.task);
    std::vector<double> metrics(setup.task.metrics.size());
    auto const total = static_cast<std::uint32_t>(suite.Episodes());
    std::uint32_t index = 0;
    std::unique_ptr<environment::Environment> instance;
    for (std::uint32_t const seed : suite.seeds)
    {
        CheckPlaying(control);
        if (!instance || !suite.campaignEnvironment)
        {
            instance = std::make_unique<environment::Environment>(setup.environment, setup.project.root, seed);
            instance->SetLearning(false);
            if (trainingState) instance->RestoreTrainingState(DecodeTrainingState(*trainingState).environment);
            if (curriculum) instance->ApplyCurriculumStage(curriculum->name, curriculum->payload);
            auto const effective = EffectiveWeights(*instance, setup.task.rewards.size(), weights);
            if (context && index == 0)
            {
                (*context)["effective_environment_state"] = instance->TrainingState();
                (*context)["reward_weights"] = effective;
            }
        }
        auto& environment = *instance;
        for (std::size_t repeat = 0; repeat < suite.episodesPerSeed; ++repeat)
        {
            if (opponent) opponent->Begin(environment, seed, {});
            environment.ResetEvaluation(
                seed, index, total, signals.current.data(), signals.currentAvailable.data(), signals.World());
            bool const recorded = index < recordedEpisodes;
            PlayedEpisode const played =
                PlayEpisode(environment, actor, signals, observers, Pace{}, control,
                    EpisodeRecording{recorded ? replay : nullptr, index, recorded ? xray : nullptr}, opponent);
            if (opponent)
            {
                matches.Add(opponent->Result(environment));
                if (context) (*context)["opponent"] = {{"sha256", opponent->Digest()}, {"wins", matches.wins},
                    {"draws", matches.draws}, {"losses", matches.losses}};
            }
            eval::EpisodeResult result;
            result.seed = seed;
            result.episodeReturn = played.episodeReturn;
            result.length = played.steps;
            result.terminated = played.end == runtime::StepEnd::Terminated;
            if (!metrics.empty())
            {
                environment.EpisodeMetrics(metrics.data());
                result.metrics = metrics;
            }
            report.episodes.push_back(std::move(result));
            ++index;
        }
    }
    eval::Summarize(suite, report);
    return report;
}

} // namespace ppokit::tools
