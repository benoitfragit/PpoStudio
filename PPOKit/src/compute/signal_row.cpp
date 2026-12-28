// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/compute/signal_row.cpp
 * @brief Checks what a library wrote before anything is computed from it.
 */
#include "ppokit/compute/signal_row.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace ppokit::compute {
namespace {

using schema::SignalKind;
using schema::SignalSpec;

/**
 * @brief What Clear leaves: a NaN no computation gives, a flag and a category that do not exist.
 * @details The SDK already refuses a signal that Write leaves out. A library written against the C functions
 *          may not, and its forgotten signal would keep the value of the state before.
 */
constexpr std::uint64_t NotWritten = 0x7ff8'5050'4f4b'4954ULL;
constexpr std::uint8_t FlagNotWritten = 0xff;
constexpr std::int32_t CategoryNotWritten = -1;

constexpr char const* Forgotten = "is described and read, but the game did not write it";

} // namespace

SignalRow::SignalRow(schema::SignalCatalog catalog, std::vector<std::string> const& names, std::size_t agents)
    : catalog_(std::move(catalog)), wanted_(catalog_.signals.size(), 0), buffers_(catalog_.signals.size()), agents_(agents),
      flags_(names.size() * agents, 0), categories_(names.size() * agents, 0)
{
    for (std::string const& name : names)
    {
        SignalSpec const* const signal = catalog_.Find(name);
        if (signal == nullptr) throw std::runtime_error("signal '" + name + "' is not described by the game");
        std::size_t const index = static_cast<std::size_t>(signal - catalog_.signals.data());
        if (wanted_[index] != 0) throw std::logic_error("signal '" + name + "' is asked for twice");
        wanted_[index] = 1;
        places_.push_back({index, rowSize_, present_.size()});
        present_.resize(present_.size() + signal->capacity * agents_);
        rowSize_ += signal->size;
    }
    values_.assign(rowSize_ * agents_, 0.0);
    for (std::size_t place = 0; place < places_.size(); ++place)
    {
        PpokitSignalBufferV1& buffer = buffers_[places_[place].signal];
        SignalSpec const& signal = catalog_.signals[places_[place].signal];
        switch (signal.kind)
        {
        case SignalKind::Number:
        case SignalKind::Vector:
            buffer.values = values_.data() + places_[place].first;
            buffer.rowBytes = rowSize_ * sizeof(double);
            break;
        case SignalKind::Flag:
            buffer.values = &flags_[place * agents_];
            buffer.rowBytes = sizeof(std::uint8_t);
            break;
        case SignalKind::Category:
            buffer.values = &categories_[place * agents_];
            buffer.rowBytes = sizeof(std::int32_t);
            break;
        case SignalKind::Set:
            buffer.values = values_.data() + places_[place].first;
            buffer.rowBytes = rowSize_ * sizeof(double);
            buffer.present = present_.data() + places_[place].present;
            buffer.presentStride = signal.team ? 0 : signal.capacity;
            break;
        }
        if (signal.team) buffer.rowBytes = 0;
    }
    Clear();
}

void SignalRow::Clear() noexcept
{
    for (double& value : values_) std::memcpy(&value, &NotWritten, sizeof value);
    for (std::uint8_t& flag : flags_) flag = FlagNotWritten;
    for (std::int32_t& category : categories_) category = CategoryNotWritten;
    for (std::uint8_t& present : present_) present = FlagNotWritten;
}

void SignalRow::Collect(std::uint8_t const* asked)
{
    for (std::size_t place = 0; place < places_.size(); ++place)
    {
        SignalSpec const& signal = catalog_.signals[places_[place].signal];
        if (!signal.team)
        {
            for (std::size_t agent = 0; agent < agents_; ++agent)
                if (asked[agent] != 0) Read(place, agent);
            continue;
        }
        Read(place, 0);
        double const* const values = values_.data() + places_[place].first;
        for (std::size_t agent = 1; agent < agents_; ++agent)
            if (asked[agent] != 0) std::copy_n(values, signal.size, values_.data() + agent * rowSize_ + places_[place].first);
    }
}

void SignalRow::Read(std::size_t place, std::size_t agent)
{
    SignalSpec const& signal = catalog_.signals[places_[place].signal];
    double* const values = values_.data() + agent * rowSize_ + places_[place].first;
    std::size_t const cell = place * agents_ + agent;
    switch (signal.kind)
    {
    case SignalKind::Number:
    case SignalKind::Vector:
        for (std::size_t index = 0; index < signal.size; ++index)
            if (std::memcmp(values + index, &NotWritten, sizeof(double)) == 0) Fail(signal, agent, Forgotten);
        break;
    case SignalKind::Flag:
        if (flags_[cell] == FlagNotWritten) Fail(signal, agent, Forgotten);
        if (flags_[cell] > 1) Fail(signal, agent, "is a flag and holds " + std::to_string(flags_[cell]) + ", not 0 or 1");
        *values = flags_[cell];
        break;
    case SignalKind::Category:
        if (categories_[cell] == CategoryNotWritten) Fail(signal, agent, Forgotten);
        if (categories_[cell] < 0 || static_cast<std::size_t>(categories_[cell]) >= signal.names.size())
            Fail(signal, agent, "holds " + std::to_string(categories_[cell]) + ": its " + std::to_string(signal.names.size())
                    + " values are numbered from 0");
        *values = categories_[cell];
        break;
    case SignalKind::Set:
    {
        std::size_t const columns = signal.names.size();
        std::uint8_t const* const present = present_.data() + places_[place].present + agent * signal.capacity;
        for (std::size_t entity = 0; entity < signal.capacity; ++entity)
        {
            if (present[entity] == FlagNotWritten) Fail(signal, agent, Forgotten);
            if (present[entity] > 1)
                Fail(signal, agent, "says " + std::to_string(present[entity]) + " for the presence of entity " + std::to_string(entity) + ", not 0 or 1");
            double* const own = values + entity * columns;
            if (present[entity] == 0) std::fill_n(own, columns, 0.0);
            for (std::size_t column = 0; column < columns; ++column)
                if (std::memcmp(own + column, &NotWritten, sizeof(double)) == 0)
                    Fail(signal, agent, "has no '" + signal.names[column] + "' for entity " + std::to_string(entity) + ": the game did not write it");
            values[signal.capacity * columns + entity] = present[entity];
        }
        break;
    }
    }
}

void SignalRow::Fail(SignalSpec const& signal, std::size_t agent, std::string const& what) const
{
    throw std::runtime_error("signal '" + signal.name + "' "
        + (agents_ > 1 && !signal.team ? "of agent " + std::to_string(agent) + " " : "") + what);
}

} // namespace ppokit::compute
