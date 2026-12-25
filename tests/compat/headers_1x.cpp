// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/compat/headers_1x.cpp
 * @brief A program written for 1.x: it includes one header and uses what that header always brought.
 * @details Compiled once per header (HEADER_1X), as a 1.x project does: without PPOKIT_PUBLIC_ONLY.
 * To be removed with the names, in a major version.
 */
#include HEADER_1X

#if defined(BRINGS_ROLLOUT)
// A 1.x game may own this name: only ppokit/runtime/collector.hpp declared it then.
using namespace ppokit::runtime;
struct StepOutcome final
{
    float reward;
    StepEnd end;
};

double Uses1x()
{
    std::array<float, 1> advantages{1.0F};
    std::vector<double> values(1, std::sqrt(4.0));
    RolloutBuffer<float, 2, 1> const* const rollout = nullptr;
    StepOutcome const outcome{ppokit::core::GaeStep(1.0F, 0.0F, 0.0F, 0.0F, 0.99F, 0.95F, false, false), StepEnd::Running};
    return rollout == nullptr && !EndsEpisode(outcome.end) ? outcome.reward + advantages[0] + values[0] : 0.0;
}
#else
double Uses1x(ppokit::core::ObservationNormalizer const&, ppokit::core::RunningMoments const&)
{
    ppokit::core::ObservationNormalizationSpec const spec{};
    return spec.Enabled() ? std::sqrt(4.0) : 0.0;
}
#endif
