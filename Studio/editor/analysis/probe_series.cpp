// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/editor/probe_series.cpp
 * @brief Probe curves and plain-language diagnostics of the blocks of a network.
 */
#include "ppokit/editor/probe_series.hpp"

#include "ppokit/editor/ppo_help.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>

namespace ppokit::editor {
namespace {

constexpr double Missing = std::numeric_limits<double>::quiet_NaN();

// Screening thresholds on a single probed update. None establishes a training failure.
constexpr double ZeroShareThreshold = 0.5;
constexpr double SaturationThreshold = 0.5;
constexpr double SmallSpread = 1e-6;
constexpr double SmallGradient = 1e-8;
constexpr double LargeGradient = 1e3;

double Value(runtime::BlockProbe const& probe, ProbeStatistic statistic) noexcept
{
    // Samples count output values. The gradient field is recorded separately.
    if (probe.samples == 0 && statistic != ProbeStatistic::GradientNorm)
    {
        return Missing;
    }
    switch (statistic)
    {
    case ProbeStatistic::Deviation:
        return probe.deviation;
    case ProbeStatistic::Mean:
        return probe.mean;
    case ProbeStatistic::DeadShare:
        return probe.deadShare;
    case ProbeStatistic::SaturatedShare:
        return probe.saturatedShare;
    case ProbeStatistic::GradientNorm:
        return probe.hasGradient ? probe.gradientNorm : Missing;
    }
    return Missing;
}

std::string Percent(double share)
{
    std::ostringstream text;
    text << std::fixed << std::setprecision(0) << share * 100.0 << " %";
    return text.str();
}

std::string Shown(double value)
{
    std::ostringstream text;
    text << std::setprecision(3) << value;
    return text.str();
}

/** @brief The latest record of `network`, or null. */
runtime::ProbeRecord const* Latest(runtime::RunLog const& log, std::string const& network)
{
    for (auto record = log.probes.rbegin(); record != log.probes.rend(); ++record)
    {
        if (record->network == network)
        {
            return &*record;
        }
    }
    return nullptr;
}

/** @brief Only explicit activation names give the magnitude threshold a saturation meaning. */
bool CanSaturate(std::string const& type)
{
    return type == "dense tanh" || type == "dense sigmoid" || type == "mlp tanh" || type == "mlp sigmoid";
}

} // namespace

char const* ProbeStatisticName(ProbeStatistic statistic) noexcept
{
    switch (statistic)
    {
    case ProbeStatistic::Deviation:
        return "probe_std";
    case ProbeStatistic::Mean:
        return "probe_mean";
    case ProbeStatistic::DeadShare:
        return "probe_dead";
    case ProbeStatistic::SaturatedShare:
        return "probe_saturated";
    case ProbeStatistic::GradientNorm:
        return "probe_gradient_norm";
    }
    return "";
}

std::vector<std::string> ProbeNetworks(runtime::RunLog const& log)
{
    std::vector<std::string> networks;
    for (runtime::ProbeRecord const& record : log.probes)
    {
        if (std::find(networks.begin(), networks.end(), record.network) == networks.end())
        {
            networks.push_back(record.network);
        }
    }
    return networks;
}

std::vector<std::string> ProbeBlocks(runtime::RunLog const& log, std::string const& network)
{
    std::vector<std::string> blocks;
    for (runtime::ProbeRecord const& record : log.probes)
    {
        if (record.network != network)
        {
            continue;
        }
        for (runtime::BlockProbe const& probe : record.blocks)
        {
            blocks.push_back(probe.block);
        }
        break;
    }
    return blocks;
}

Series ProbeSeries(runtime::RunLog const& log, std::string const& network, std::string const& block,
    ProbeStatistic statistic)
{
    Series curve;
    curve.name = block;
    curve.label = block;
    for (runtime::ProbeRecord const& record : log.probes)
    {
        if (record.network != network)
        {
            continue;
        }
        auto const probe = std::find_if(record.blocks.begin(), record.blocks.end(),
            [&block](runtime::BlockProbe const& entry) { return entry.block == block; });
        curve.updates.push_back(static_cast<double>(record.update));
        curve.values.push_back(probe != record.blocks.end() ? Value(*probe, statistic) : Missing);
    }
    return curve;
}

bool HasSaturatedOutputs(runtime::BlockProbe const& probe)
{
    return probe.samples && probe.hasGradient && probe.saturatedShare > SaturationThreshold
        && probe.saturatedShare <= 1 && CanSaturate(probe.type);
}

std::vector<ProbeRemark> CheckProbes(runtime::RunLog const& log, std::string const& network)
{
    std::vector<ProbeRemark> remarks;
    runtime::ProbeRecord const* const latest = Latest(log, network);
    if (latest == nullptr)
    {
        return remarks;
    }
    for (runtime::BlockProbe const& probe : latest->blocks)
    {
        if (probe.samples == 0 || !probe.hasGradient)
        {
            continue;
        }
        if (!std::isfinite(probe.gradientNorm) || !std::isfinite(probe.deviation)
            || !std::isfinite(probe.deadShare) || !std::isfinite(probe.saturatedShare)
            || !std::isfinite(probe.mean) || !std::isfinite(probe.minimum) || !std::isfinite(probe.maximum))
        {
            remarks.push_back({probe.block, "'" + probe.block + "' has incomplete probe data."});
        }
        if (probe.gradientNorm < SmallGradient || probe.gradientNorm > LargeGradient)
        {
            std::string const size = probe.gradientNorm < SmallGradient ? "small" : "large";
            remarks.push_back({probe.block, "'" + probe.block + "' has a " + size + " mean gradient norm ("
                + Shown(probe.gradientNorm) + ")."});
        }
        if (probe.deadShare > ZeroShareThreshold)
        {
            remarks.push_back({probe.block, Percent(probe.deadShare) + " of the outputs of '" + probe.block
                + "' are exactly zero."});
        }
        if (HasSaturatedOutputs(probe))
        {
            remarks.push_back({probe.block, Percent(probe.saturatedShare) + " of the outputs of '" + probe.block
                + "' reach |x| >= 0.99 (" + probe.type + "). Compare input ranges across updates."});
        }
        if (probe.deviation < SmallSpread)
        {
            remarks.push_back({probe.block, "'" + probe.block + "' has a small output spread (standard deviation "
                + Shown(probe.deviation) + ")."});
        }
    }
    return remarks;
}

} // namespace ppokit::editor
