// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/process_control.hpp
 * @brief The control of the episodes this process plays: Studio's, when it started them, and the terminal's.
 */
#pragma once

#include "play_control.hpp"
#include "ppokit/ipc/control.hpp"

namespace ppokit::tools {

/**
 * @brief Stops on a Studio stop, or on a stop signal of a training (StopSignals), which then
 *        needs no full campaign to be heard; waits while Studio pauses.
 */
class ProcessControl final : public PlayControl
{
public:
    /** @param studio The control channel, which outlives this; null without Studio. */
    explicit ProcessControl(ipc::Worker* studio) noexcept : studio_(studio) {}
    bool Paused() override;
    void WaitForResume() override;

private:
    ipc::Worker* studio_;
};

} // namespace ppokit::tools
