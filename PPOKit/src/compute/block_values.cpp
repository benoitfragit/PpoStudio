// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/compute/block_values.cpp
 * @brief Implementation of ppokit/compute/block_values.hpp.
 */
#include "ppokit/compute/block_values.hpp"

#include <algorithm>
#include <stdexcept>

namespace ppokit::compute {
namespace {

/** @brief The names of the values of each entity, one entity after the other: "2.x". */
std::vector<std::string> NamesOfPlaces(std::size_t capacity, std::vector<std::string> const& each)
{
    std::vector<std::string> names;
    for (std::size_t entity = 0; entity < capacity; ++entity)
        for (std::string const& name : each) names.push_back(std::to_string(entity) + "." + name);
    return names;
}

ValueColumn ColumnOf(schema::SignalSpec const& signal)
{
    if (signal.kind == schema::SignalKind::Set)
    {
        std::vector<std::string> names = NamesOfPlaces(signal.capacity, signal.names);
        std::vector<std::string> const present = NamesOfPlaces(signal.capacity, {"present"});
        names.insert(names.end(), present.begin(), present.end());
        return {ValueKind::Signal, signal.name, signal.size, std::move(names), signal.unit};
    }
    return {ValueKind::Signal, signal.name, signal.size, signal.size > 1 ? signal.names : std::vector<std::string>{}, signal.unit};
}

void AddBlocks(Recipe const& recipe, std::vector<schema::ComputeBlock> const& blocks, ValueKind kind, std::vector<ValueColumn>& columns)
{
    for (std::size_t place = 0; place < blocks.size(); ++place)
    {
        schema::ComputeBlock const& block = blocks[place];
        ValueColumn column;
        if (block.type == schema::ComputeType::Input) column = ColumnOf(recipe.signals[block.signal]);
        if (block.entities) column.names = block.names.size() == block.size ? NamesOfPlaces(block.capacity, block.names) : std::vector<std::string>{};
        column.kind = kind;
        column.name = block.name;
        column.size = recipe.values[place].size();
        columns.push_back(std::move(column));
    }
}

std::size_t SizeOf(std::vector<schema::SignalSpec> const& signals)
{
    std::size_t size = 0;
    for (schema::SignalSpec const& signal : signals) size += signal.size;
    return size;
}

void Write(Recipe const& recipe, double const* signals, double* row, std::vector<double> const& policies = {})
{
    std::vector<double> const values = Evaluate(recipe, signals, policies);
    for (std::vector<std::uint32_t> const& block : recipe.values)
        for (std::uint32_t const term : block) *row++ = values[term];
}

void RequireSize(std::vector<double> const& values, std::size_t size)
{
    if (values.size() != size)
        throw std::invalid_argument("block values: " + std::to_string(size) + " values are read, not " + std::to_string(values.size()));
}

} // namespace

BlockValues::BlockValues(schema::ComputeSchema const& compute)
    : observation_(Expand(compute)), actions_(ExpandActions(compute.actions)), rewards_(ExpandRewards(compute.rewards))
{
    for (std::size_t input = 0; input < compute.inputs.size(); ++input)
    {
        columns_.push_back(ColumnOf(compute.signals[input]));
        if (schema::OfTheGame(compute.inputs[input].moment)) observationSignals_ += columns_.back().size;
    }
    observationSize_ = signalSize_ = SizeOf(compute.signals);
    // As computed_environment.cpp asks for them: those only the actions read, then those only the rewards read.
    auto const add = [this](std::vector<schema::SignalSpec> const& signals, std::vector<schema::ZoneInput> const& inputs) {
        for (std::size_t input = 0; input < inputs.size(); ++input)
        {
            std::string const& name = inputs[input].name;
            if (!schema::OfTheGame(inputs[input].moment)) continue;
            if (std::any_of(columns_.begin(), columns_.end(), [&name](ValueColumn const& known) { return known.name == name; })) continue;
            columns_.push_back(ColumnOf(signals[input]));
            columns_.back().name = name;
            signalSize_ += columns_.back().size;
        }
    };
    add(compute.actions.signals, compute.actions.inputs);
    add(compute.rewards.signals, compute.rewards.inputs);
    size_ = signalSize_;
    auto const blocks = [this](Recipe const& recipe, std::vector<schema::ComputeBlock> const& written, ValueKind kind) {
        std::size_t const first = size_;
        AddBlocks(recipe, written, kind, columns_);
        for (std::vector<std::uint32_t> const& values : recipe.values) size_ += values.size();
        return first;
    };
    blocks(observation_, compute.blocks, ValueKind::Observation);
    firstCommand_ = blocks(actions_, compute.actions.blocks, ValueKind::Command);
    firstReward_ = blocks(rewards_, compute.rewards.blocks, ValueKind::Reward);
}

std::vector<double> BlockValues::SignalsOf(std::vector<double> const& read, std::vector<double> const& signals) const
{
    if (read.size() < observationSize_) RequireSize(read, observationSize_);
    RequireSize(signals, signalSize_ - observationSize_ + observationSignals_);
    std::vector<double> values(read.begin(), read.begin() + static_cast<std::ptrdiff_t>(observationSize_));
    values.insert(values.end(), signals.begin() + static_cast<std::ptrdiff_t>(observationSignals_), signals.end());
    return values;
}

void BlockValues::Observe(std::vector<double> const& signals, double* row, std::vector<double> const& policies) const
{
    RequireSize(signals, signalSize_);
    // The observation reads the first ones.
    Write(observation_, signals.data(), std::copy(signals.begin(), signals.end(), row), policies);
}

void BlockValues::Act(std::vector<double> const& read, double* row) const
{
    RequireSize(read, SizeOf(actions_.signals));
    Write(actions_, read.data(), row + firstCommand_);
}

void BlockValues::Reward(std::vector<double> const& read, double* row) const
{
    RequireSize(read, SizeOf(rewards_.signals));
    Write(rewards_, read.data(), row + firstReward_);
}

} // namespace ppokit::compute
