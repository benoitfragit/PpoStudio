// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tools/value_recorder.cpp
 * @brief Implementation of tools/value_recorder.hpp.
 */
#include "value_recorder.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace ppokit::tools {
namespace {

std::vector<double> const& Require(std::vector<double> const* values)
{
    if (values == nullptr) throw std::logic_error("value recorder: this environment computes nothing");
    return *values;
}

environment::StateSource const& SourceOf(environment::Environment const& environment)
{
    if (environment.Source() == nullptr) throw std::logic_error("value recorder: this environment computes nothing");
    return *environment.Source();
}

} // namespace

ValueRecorder::ValueRecorder(std::filesystem::path const& file, schema::ComputeSchema const& compute)
    : values_(compute), file_(file, values_.Columns()), row_(values_.Size())
{
}

void ValueRecorder::StartEpisode(std::uint32_t episode)
{
    episode_ = episode;
    step_ = 0;
}

void ValueRecorder::Decide(environment::Environment const& environment)
{
    std::fill(row_.begin(), row_.end(), std::numeric_limits<double>::quiet_NaN());
    environment::StateSource const& source = SourceOf(environment);
    values_.Observe(values_.SignalsOf(Require(source.ObservationInputs()), Require(source.Signals())), row_.data(), source.PolicyValues());
}

void ValueRecorder::Close(environment::Environment const& environment, bool ended)
{
    environment::StateSource const& source = SourceOf(environment);
    values_.Act(Require(source.ActionInputs()), row_.data());
    values_.Reward(Require(source.RewardInputs()), row_.data());
    file_.Write(episode_, step_++, row_);
    if (!ended) return;
    Decide(environment);
    file_.Write(episode_, step_, row_);
}

} // namespace ppokit::tools
