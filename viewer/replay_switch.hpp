/**
 * @file viewer/replay_switch.hpp
 * @brief Going from one replay to another in the viewer while staying at the same moment:
 *        the snapshots of a training timeline play the same seeded episodes, so the same
 *        episode and step show what another policy did there.
 * @details Pure logic, no window: the viewer calls it on PageUp and PageDown.
 */
#pragma once

#include "ppokit/view/replay.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ppokit::viewer {

/**
 * @brief The replay PageDown (+1) or PageUp (-1) goes to; after the last comes the first, so
 *        that two replays flip with either key.
 * @param current Position of the replay shown.
 * @param count Number of replays (at least 1).
 * @param direction +1 for the next, -1 for the previous.
 * @return The position of the replay to show.
 */
std::size_t NeighbourReplay(std::size_t current, std::size_t count, int direction) noexcept;

/**
 * @brief The frame of a replay closest to a moment of another one.
 * @details The frame of that episode and step when the replay has it. An episode that ended
 * earlier here gives its last frame; an episode this replay does not have gives the last
 * frame of its last episode before it (its first frame when there is none).
 * @param frames Frames of the replay, in episode then step order; not empty.
 * @param episode Episode shown before the switch.
 * @param step Step shown before the switch.
 * @return Position in `frames`.
 */
std::size_t FrameFor(std::vector<view::ReplayFrame> const& frames, std::uint32_t episode, std::uint32_t step) noexcept;

/**
 * @brief The player of the replay switched to: at `frame`, paused or playing and as fast as
 *        the one it replaces.
 * @param previous Player of the replay shown before.
 * @param frameCount Frames of the new replay (at least 1).
 * @param framesPerSecond Frames shown per second at speed 1.
 * @param frame Frame to show first.
 * @return The new player.
 */
view::ReplayPlayer ContinuePlayer(view::ReplayPlayer const& previous, std::size_t frameCount, double framesPerSecond,
    std::size_t frame);

} // namespace ppokit::viewer
