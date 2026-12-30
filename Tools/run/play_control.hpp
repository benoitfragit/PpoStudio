// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/play_control.hpp
 * @brief Whether the episodes being played go on: asked before each of their steps.
 */
#pragma once

namespace ppokit::tools {

/** @brief Safe cancellation of play or a campaign. Partial episodes are never reported or promoted. */
struct RunStopped {};

/**
 * @brief What may pause or stop the episodes being played.
 * @details Called by one thread only, the one that started them: a campaign on several threads
 * passes a pause or a stop on to the others (campaign_player.hpp).
 */
class PlayControl
{
public:
    virtual ~PlayControl() = default;
    /**
     * @brief Whether a pause is requested. Never waits.
     * @throws RunStopped when a stop is requested.
     */
    virtual bool Paused() = 0;
    /**
     * @brief Waits for the end of the pause, if there still is one.
     * @throws RunStopped when a stop is requested meanwhile.
     */
    virtual void WaitForResume() = 0;
    /** @brief Before a step: both. @throws RunStopped when a stop is requested. */
    void Check()
    {
        if (Paused()) WaitForResume();
    }
};

} // namespace ppokit::tools
