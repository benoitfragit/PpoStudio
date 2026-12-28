// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/compute/block_values.hpp
 * @brief What each signal and each block of compute.json is worth at one state: for recordings and Studio.
 */
#pragma once

#include "ppokit/compute/recipe.hpp"
#include "ppokit/schema/compute_schema.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ppokit::compute {

enum class ValueKind : std::uint8_t
{
    /** @brief A signal of the game, or a "previous.<name>" that the observation reads, before any computation. */
    Signal,
    /** @brief A block of the observation. */
    Observation,
    /** @brief A block of the actions. */
    Command,
    /** @brief A block of the rewards. */
    Reward
};

/** @brief The values of one signal or of one block, which follow each other in a row. */
struct ValueColumn final
{
    ValueKind kind = ValueKind::Signal;
    std::string name;
    std::size_t size = 1;
    /** @brief The names of the values of a vector, when they have some. */
    std::vector<std::string> names;
    std::string unit;
};

/** @brief Runs each operation of the recipes, those the training skips too: never in a hot loop. */
class BlockValues final
{
public:
    explicit BlockValues(schema::ComputeSchema const& compute);

    /** @brief What the observation reads, the signals that only the other zones read, then the blocks of the observation, of the actions and of the rewards. */
    std::vector<ValueColumn> const& Columns() const noexcept { return columns_; }
    /** @brief Values of all the columns. */
    std::size_t Size() const noexcept { return size_; }
    std::size_t SignalSize() const noexcept { return signalSize_; }

    /**
     * @brief The values of the first SignalSize() columns.
     * @param read environment::StateSource::ObservationInputs, whose first values are read. @param signals environment::StateSource::Signals.
     * @throws std::invalid_argument for another number of values, as the three calls below.
     */
    std::vector<double> SignalsOf(std::vector<double> const& read, std::vector<double> const& signals) const;
    /**
     * @brief Writes the signals, given as SignalsOf, and the blocks of the observation in their columns of `row`.
     * @param policies environment::StateSource::PolicyValues. Without them, what a frozen policy gives is not a number.
     */
    void Observe(std::vector<double> const& signals, double* row, std::vector<double> const& policies = {}) const;
    /** @brief Writes the blocks of the actions. @param read environment::StateSource::ActionInputs. */
    void Act(std::vector<double> const& read, double* row) const;
    /** @brief Writes the blocks of the rewards. @param read environment::StateSource::RewardInputs. */
    void Reward(std::vector<double> const& read, double* row) const;

private:
    Recipe observation_;
    Recipe actions_;
    Recipe rewards_;
    std::vector<ValueColumn> columns_;
    std::size_t signalSize_ = 0;
    /** @brief What the observation reads, and what of it the game writes. */
    std::size_t observationSize_ = 0;
    std::size_t observationSignals_ = 0;
    /** @brief The first columns of the blocks of the actions and of the rewards. */
    std::size_t firstCommand_ = 0;
    std::size_t firstReward_ = 0;
    std::size_t size_ = 0;
};

} // namespace ppokit::compute
