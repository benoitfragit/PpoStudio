// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once

#include "ppokit/environment/environment_library.hpp"

namespace ppokit::environment {

/** @brief Internal extension of the observation source. A transition and the next decision share one game tick. */
class EpisodeObservation : public ObservationSource
{
public:
    enum class Phase { Reset, Transition, Decision };

    void Observe(Environment& environment, float const* written, std::uint8_t const* available, float* row) final
    {
        ObserveAt(Phase::Decision, environment, written, available, row);
    }

    virtual void ObserveAt(Phase phase, Environment& environment, float const* written,
        std::uint8_t const* available, float* row) = 0;
};

} // namespace ppokit::environment
