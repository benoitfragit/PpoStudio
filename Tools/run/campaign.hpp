// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/campaign.hpp
 * @brief Plays one episode without learning; campaign_player.hpp plays the suites made of them.
 * @details Knows neither the command line, nor Studio: what stops an episode is a PlayControl.
 */
#pragma once

#include "actors.hpp"
#include "opponents.hpp"
#include "play_control.hpp"
#include "run_setup.hpp"
#include "step_signals.hpp"
#include "xray_probe.hpp"
#include "ppokit/demonstrations/demonstrations.hpp"
#include "ppokit/runtime/observers.hpp"
#include "ppokit/runtime/step_end.hpp"
#include "ppokit/view/replay.hpp"
#include <cstddef>
#include <cstdint>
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

/** @brief Keep a stopped or paused real-time simulation responsive even with a long step interval. */
void PaceStep(Pace const& pace, PlayControl& control);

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
    runtime::ObserverSet& observers, Pace const& pace, PlayControl& control,
    EpisodeRecording const& recording = EpisodeRecording{}, tools::Opponent* opponent = nullptr);

/** @brief Apply weight overrides only after validating the full channel vector. */
std::vector<double> EffectiveWeights(environment::Environment& environment, std::size_t channels,
    std::vector<double> const& requested);

/** @brief The name of a component of `network` that does not declare itself thread safe: two threads never run it together; empty when none. */
std::string BlockForOneThread(schema::BlockNetworkSpec const& network);

/** @brief The curriculum stage a campaign is played at. */
struct CurriculumEvaluationContext final
{
    std::string name;
    std::string payload;
    /** @brief Place of the stage in the curriculum, as reports record it. */
    std::size_t index = 0;
};

} // namespace ppokit::tools
