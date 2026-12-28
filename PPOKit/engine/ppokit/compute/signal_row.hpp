// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/compute/signal_row.hpp
 * @brief The memory a game writes its signals in, and the row of `double` a computation reads.
 * @details For one agent. Its caller, at each state of the game:
 *
 * @code
 * environment.SelectSignals(row.Wanted(), row.Count());                  // once
 * row.Clear();
 * environment.WriteSignals(available, row.Buffers(), row.Count());
 * row.Collect();                                                         // then row.Values()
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
     * @brief Room for the signals named, in this order: their values follow each other in Values().
     * @throws std::runtime_error for a name that `catalog` does not hold.
     */
    SignalRow(schema::SignalCatalog catalog, std::vector<std::string> const& names);
    SignalRow(SignalRow const&) = delete;
    SignalRow& operator=(SignalRow const&) = delete;

    /** @brief The signals of the library: the size of Wanted() and Buffers(). */
    std::size_t Count() const noexcept { return wanted_.size(); }
    std::uint8_t const* Wanted() const noexcept { return wanted_.data(); }
    PpokitSignalBufferV1 const* Buffers() const noexcept { return buffers_.data(); }

    /** @brief Marks every place as not written, so that no value of the state before remains. */
    void Clear() noexcept;
    /**
     * @brief Makes the row of what the library wrote: a flag is 0 or 1, a category its index.
     * @throws std::runtime_error naming a signal that was not written, or whose value is not one of its kind.
     */
    void Collect();
    std::vector<double> const& Values() const noexcept { return values_; }

private:
    struct Place final
    {
        std::size_t signal = 0;
        /** @brief First value in values_. */
        std::size_t first = 0;
    };

    schema::SignalCatalog catalog_;
    std::vector<Place> places_;
    std::vector<std::uint8_t> wanted_;
    std::vector<PpokitSignalBufferV1> buffers_;
    /** @brief One place per signal read, used by its kind alone. */
    std::vector<std::uint8_t> flags_;
    std::vector<std::int32_t> categories_;
    std::vector<double> values_;
};

} // namespace ppokit::compute
