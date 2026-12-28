// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/compute/signal_row.hpp
 * @brief The memory a game writes its signals in, and the row of `double` a computation reads, one for each agent.
 * @details Its caller, at each state of the game:
 *
 * @code
 * environment.SelectSignals(row.Wanted(), row.Count());                  // once
 * row.Clear();
 * environment.WriteSignals(asked, row.Buffers(), row.Count());
 * row.Collect(asked);                                                    // then row.Row(agent) of those asked
 * @endcode
 */
#pragma once

#include "ppokit/environment/environment_abi.h"
#include "ppokit/schema/signal_catalog.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ppokit::compute {

/** @brief Everything is allocated by the constructor. Holds pointers to its own memory: neither copied nor moved. */
class SignalRow final
{
public:
    /**
     * @brief Room for the signals named, in this order: their values follow each other in the row of an agent.
     * @throws std::runtime_error for a name that `catalog` does not hold.
     */
    SignalRow(schema::SignalCatalog catalog, std::vector<std::string> const& names, std::size_t agents = 1);
    SignalRow(SignalRow const&) = delete;
    SignalRow& operator=(SignalRow const&) = delete;

    /** @brief The signals of the library: the size of Wanted() and Buffers(). */
    std::size_t Count() const noexcept { return wanted_.size(); }
    std::uint8_t const* Wanted() const noexcept { return wanted_.data(); }
    PpokitSignalBufferV1 const* Buffers() const noexcept { return buffers_.data(); }

    /** @brief Marks every place as not written, so that no value of the state before remains. */
    void Clear() noexcept;
    /**
     * @brief Makes the rows of the agents asked for of what the library wrote: a flag is 0 or 1, a category its index,
     *        a signal of the team the same in each row. The other rows mean nothing.
     * @param asked One byte per agent, as WriteSignals got them.
     * @throws std::runtime_error naming a signal that was not written, or whose value is not one of its kind.
     */
    void Collect(std::uint8_t const* asked);
    /** @brief For one agent. */
    void Collect()
    {
        std::uint8_t const one = 1;
        Collect(&one);
    }
    /** @brief The rows of all the agents, RowSize() values each. */
    std::vector<double> const& Values() const noexcept { return values_; }
    std::size_t RowSize() const noexcept { return rowSize_; }
    double const* Row(std::size_t agent) const noexcept { return values_.data() + agent * rowSize_; }

private:
    struct Place final
    {
        std::size_t signal = 0;
        /** @brief First value in a row. */
        std::size_t first = 0;
        /** @brief For a set: its first entity in present_, those of an agent after those of the agent before. */
        std::size_t present = 0;
    };

    /** @brief One signal of one row. @throws std::runtime_error. */
    void Read(std::size_t place, std::size_t agent);
    [[noreturn]] void Fail(schema::SignalSpec const& signal, std::size_t agent, std::string const& what) const;

    schema::SignalCatalog catalog_;
    std::vector<Place> places_;
    std::vector<std::uint8_t> wanted_;
    std::vector<PpokitSignalBufferV1> buffers_;
    std::size_t agents_;
    std::size_t rowSize_ = 0;
    /** @brief One place per signal read and per agent, used by its kind alone. A signal of the team uses that of the first agent. */
    std::vector<std::uint8_t> flags_;
    std::vector<std::int32_t> categories_;
    std::vector<std::uint8_t> present_;
    std::vector<double> values_;
};

} // namespace ppokit::compute
