/**
 * @file viewer/replay_switch.cpp
 * @brief Switching replay at the same moment (documented in the header).
 */
#include "replay_switch.hpp"

namespace ppokit::viewer {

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
