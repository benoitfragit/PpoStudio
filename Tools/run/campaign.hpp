// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/campaign.hpp
 * @brief Plays episodes without learning: one episode, or the campaign of an evaluation suite.
 */
#pragma once

#include "actors.hpp"
#include "opponents.hpp"
#include "run_setup.hpp"
#include "step_signals.hpp"
#include "xray_probe.hpp"
#include "ppokit/demonstrations/demonstrations.hpp"
#include "ppokit/eval/evaluation.hpp"
#include "ppokit/ipc/control.hpp"
#include "ppokit/runtime/observers.hpp"
#include "ppokit/runtime/step_end.hpp"
#include "ppokit/view/replay.hpp"
#include <nlohmann/json.hpp>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace ppokit::tools {

/** @brief How one played episode went. */
struct PlayedEpisode final
{
    double episodeReturn = 0.0;
    std::size_t steps = 0;
    runtime::StepEnd end = runtime::StepEnd::Running;
};

/** @brief Pacing of a played episode: as fast as possible, or one step every `stepSeconds`. */
struct Pace final
{
    bool realtime = false;
    double stepSeconds = 0.0;
};

/** @brief Safe cancellation of play or a campaign. Partial episodes are never reported or promoted. */
struct RunStopped {};

/**
 * @brief At a step of play or of a campaign: stops on a Studio stop, or on a stop signal of a
 *        training (StopSignals), which then needs no full campaign to be heard.
 * @throws RunStopped when a stop is requested.
 */
void CheckPlaying(ipc::Worker* control);

/** @brief Keep a stopped or paused real-time simulation responsive even with a long step interval. */
void PaceStep(Pace const& pace, ipc::Worker* control);

/** @brief Where the world frames of an episode are recorded, and the episode's place in its campaign. */
struct EpisodeRecording final
{
    view::ReplayWriter* writer = nullptr;
    std::uint32_t episode = 0;
    /** @brief The decision X-ray of the recorded episodes; null: none. Record i is replay frame i. */
    tools::XrayProbe* xray = nullptr;
    /** @brief Takes what the agent sees and what the environment receives, decision by decision. */
    demonstrations::Recorder* decisions = nullptr;

    /** @brief Records the world after step `step` of the episode (0: its first state). */
    void Record(StepSignals const& signals, std::size_t step) const
    {
        if (writer == nullptr || signals.world.empty()) return;
        if (!writer->Write(episode, static_cast<std::uint32_t>(step), static_cast<std::uint32_t>(signals.agents),
                signals.world.data()))
            throw std::runtime_error("the replay file can no longer be written");
    }
};

/**
 * @brief Plays one episode from `signals.current` (the first state) with the policy's
 *        deterministic actions; the observers see every step.
 * @throws std::runtime_error when the episode does not end within MaximumEvaluationSteps.
 */
PlayedEpisode PlayEpisode(environment::Environment& environment, Actor& actor, StepSignals& signals,
    runtime::ObserverSet& observers, Pace const& pace, ipc::Worker* control,
    EpisodeRecording const& recording = EpisodeRecording{}, tools::Opponent* opponent = nullptr);

/** @brief Apply weight overrides only after validating the full channel vector. */
std::vector<double> EffectiveWeights(environment::Environment& environment, std::size_t channels,
    std::vector<double> const& requested);

/** @brief The curriculum stage a campaign is played at. */
struct CurriculumEvaluationContext final
{
    std::string name;
    std::string payload;
    /** @brief Place of the stage in the curriculum, as reports record it. */
    std::size_t index = 0;
};

/**
 * @brief One campaign of `suite`: for each seed, an environment created with it; each episode
 *        starts with reset_evaluation (its place in the campaign) and reports its metrics.
 * @param trainingState The environment's training state the campaign is played at (the
 *        training run's, e.g. its curriculum level); nothing: as the environment starts.
 * @param recordedEpisodes Episodes of the campaign whose frames go to `replay`, from the
 *        first: the score covers the whole suite, the recording only these.
 * @param xray Decision X-ray of the recorded episodes (the probe never changes a signal);
 *        null: none. It follows the replay, so that its record i is replay frame i.
 */
eval::EvaluationReport RunCampaign(RunSetup const& setup, eval::EvaluationSuite const& suite, Actor& actor,
    runtime::ObserverSet& observers, std::optional<std::string> const& trainingState,
    std::vector<double> const& weights, ipc::Worker* control, nlohmann::json* context = nullptr,
    CurriculumEvaluationContext const* curriculum = nullptr, view::ReplayWriter* replay = nullptr,
    std::uint64_t recordedEpisodes = std::numeric_limits<std::uint64_t>::max(), tools::XrayProbe* xray = nullptr,
    tools::Opponent* opponent = nullptr);

} // namespace ppokit::tools
