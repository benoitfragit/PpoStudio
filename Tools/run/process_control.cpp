// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "process_control.hpp"
#include "stop_request.hpp"

namespace ppokit::tools {

bool ProcessControl::Paused()
{
    if (StopSignals::Requested()) throw RunStopped{};
    if (!studio_) return false;
    ipc::Directive const asked = studio_->Poll();
    if (asked == ipc::Directive::Stop) throw RunStopped{};
    return asked == ipc::Directive::Pause;
}

void ProcessControl::WaitForResume()
{
    // A signal also ends the pause: the next Paused() says so.
    if (studio_ && !studio_->Continue(&StopSignals::Requested)) throw RunStopped{};
}

} // namespace ppokit::tools
