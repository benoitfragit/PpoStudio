// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/** @file shift_controller.hpp
 * @brief A single, non-blocking sensitivity request for the paused replay frame.
 */
#pragma once

#include "viewer_options.hpp"
#include "xray_panel.hpp"
#include "xray_shift.hpp"
#include "ppokit/view/replay.hpp"

#include <functional>
#include <future>
#include <optional>

namespace ppokit::viewer {

/** @brief Reject an overlay whose records do not line up with the replay in memory. */
void ValidateShiftReplay(view::Xray const& xray, std::vector<view::ReplayFrame> const& frames,
    ShiftOptions const& options);

enum class ShiftKey { None, Decrease, Increase, Reset };

class ShiftController final
{
public:
    using Measure = std::function<tools::XrayShiftResult(ShiftOptions const&, view::XrayHeader const&,
        view::XrayRecord const&, float)>;

    explicit ShiftController(ShiftOptions options, Measure measure = {});
    /** @brief Poll on the render thread. A hidden panel or running player invalidates the comparison. */
    XrayPanelSection const* Update(view::Xray const& xray, std::size_t index, bool active, ShiftKey key);
    bool Busy() const noexcept { return pending_.valid(); }

private:
    void Reset();
    ShiftOptions options_;
    Measure measure_;
    std::optional<std::size_t> index_;
    std::future<tools::XrayShiftResult> pending_;
    bool discard_ = false;
    int steps_ = 0;
    XrayPanelSection panel_;
};
} // namespace ppokit::viewer
