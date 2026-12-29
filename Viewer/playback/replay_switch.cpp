// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file viewer/replay_switch.cpp
 * @brief Switching replay at the same moment (documented in the header).
 */
#include "replay_switch.hpp"
#include "viewer_options.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ppokit::viewer {

std::string NoFramesReason(ViewerOptions const& options, std::size_t index)
{
    return options.replays[index].file + " has no frames to show";
}

void StartPlayback(Playback& playback, ViewerOptions const& options)
{
    auto const& frames = playback.replays[options.replayStart];
    if (frames.empty())
    {
        throw std::runtime_error(NoFramesReason(options, options.replayStart));
    }
    auto player = std::make_unique<view::ReplayPlayer>(frames.size(), options.replayRate);
    if (options.replayEpisode)
    {
        auto const first = std::find_if(frames.begin(), frames.end(),
            [&](view::ReplayFrame const& frame) { return frame.episode == *options.replayEpisode; });
        if (first == frames.end())
            throw std::runtime_error(options.replays[options.replayStart].file + " has no frames for --replay-episode "
                + std::to_string(*options.replayEpisode));
        auto const offset = first - frames.begin();
        if (offset > std::numeric_limits<long>::max())
            throw std::runtime_error("The requested episode is beyond the viewer's frame limit");
        player->Step(static_cast<long>(offset));
        player->TogglePause(); // Step pauses. Watch starts playing.
    }
    playback.current = options.replayStart;
    playback.player = std::move(player);
}

bool SwitchReplay(Playback& playback, int direction, ViewerOptions const& options,
    std::shared_ptr<view::ViewLibrary const> const& library, std::optional<view::ViewerSession>& session)
{
    if (direction == 0 || playback.replays.size() < 2)
    {
        return false;
    }

    playback.refused.reset();
    auto const& shown = playback.Frames()[playback.player->Index()];
    // A replay without frames is named and passed over: those after it stay within reach.
    auto next = NeighbourReplay(playback.current, playback.replays.size(), direction);
    while (next != playback.current && playback.replays[next].empty())
    {
        if (!playback.refused) playback.refused = next;
        next = NeighbourReplay(next, playback.replays.size(), direction);
    }
    if (next == playback.current)
    {
        return false;
    }
    auto const& frames = playback.replays[next];
    auto const frame = FrameFor(frames, shown.episode, shown.step);
    auto const player = ContinuePlayer(*playback.player, frames.size(), options.replayRate, frame);
    // Keep only one plugin instance. Replay views use an ephemeral port and do not poll it.
    // Reinitialising here also drops state such as trails from the previous source.
    session.emplace(library, options.viewName, std::uint16_t{0}, options.config);
    playback.current = next;
    *playback.player = player;
    return true;
}

std::size_t NeighbourReplay(std::size_t current, std::size_t count, int direction) noexcept
{
    if (count < 2)
    {
        return 0;
    }
    if (direction >= 0)
    {
        return (current + 1) % count;
    }
    return (current + count - 1) % count;
}

std::size_t FrameFor(std::vector<view::ReplayFrame> const& frames, std::uint32_t episode, std::uint32_t step) noexcept
{
    std::size_t best = 0;
    for (std::size_t index = 0; index < frames.size(); ++index)
    {
        view::ReplayFrame const& frame = frames[index];
        if (frame.episode > episode || (frame.episode == episode && frame.step > step))
        {
            break; // Past the moment asked: the frame kept is the closest before it.
        }
        best = index;
    }
    return best;
}

view::ReplayPlayer ContinuePlayer(view::ReplayPlayer const& previous, std::size_t frameCount, double framesPerSecond,
    std::size_t frame)
{
    view::ReplayPlayer player(frameCount, framesPerSecond);
    player.ScaleSpeed(previous.Speed());
    // Step pauses: a playback that was running is started again.
    player.Step(static_cast<long>(frame));
    if (!previous.Paused())
    {
        player.TogglePause();
    }
    return player;
}

} // namespace ppokit::viewer
