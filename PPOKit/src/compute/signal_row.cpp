// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/compute/signal_row.cpp
 * @brief Checks what a library wrote before anything is computed from it.
 */
#include "ppokit/compute/signal_row.hpp"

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

[[noreturn]] void Fail(SignalSpec const& signal, std::string const& what)
{
    throw std::runtime_error("signal '" + signal.name + "' " + what);
}

[[noreturn]] void FailNotWritten(SignalSpec const& signal)
{
    Fail(signal, "is described and read, but the game did not write it");
}

} // namespace

SignalRow::SignalRow(schema::SignalCatalog catalog, std::vector<std::string> const& names)
    : catalog_(std::move(catalog)), wanted_(catalog_.signals.size(), 0), buffers_(catalog_.signals.size()),
      flags_(names.size(), 0), categories_(names.size(), 0)
{
    std::size_t size = 0;
    for (std::string const& name : names)
    {
        SignalSpec const* const signal = catalog_.Find(name);
        if (signal == nullptr) throw std::runtime_error("signal '" + name + "' is not described by the game");
        std::size_t const index = static_cast<std::size_t>(signal - catalog_.signals.data());
        if (wanted_[index] != 0) throw std::logic_error("signal '" + name + "' is asked for twice");
        wanted_[index] = 1;
        places_.push_back({index, size});
        size += signal->size;
    }
    values_.assign(size, 0.0);
    for (std::size_t place = 0; place < places_.size(); ++place)
    {
        PpokitSignalBufferV1& buffer = buffers_[places_[place].signal];
        SignalSpec const& signal = catalog_.signals[places_[place].signal];
        switch (signal.kind)
        {
        case SignalKind::Number:
        case SignalKind::Vector:
            buffer.values = values_.data() + places_[place].first;
            buffer.rowBytes = signal.size * sizeof(double);
            break;
        case SignalKind::Flag:
            buffer.values = &flags_[place];
            buffer.rowBytes = sizeof(std::uint8_t);
            break;
        case SignalKind::Category:
            buffer.values = &categories_[place];
            buffer.rowBytes = sizeof(std::int32_t);
            break;
        }
    }
    Clear();
}

void SignalRow::Clear() noexcept
{
    for (double& value : values_) std::memcpy(&value, &NotWritten, sizeof value);
    for (std::uint8_t& flag : flags_) flag = FlagNotWritten;
    for (std::int32_t& category : categories_) category = CategoryNotWritten;
}

void SignalRow::Collect()
{
    for (std::size_t place = 0; place < places_.size(); ++place)
    {
        SignalSpec const& signal = catalog_.signals[places_[place].signal];
        double* const values = values_.data() + places_[place].first;
        switch (signal.kind)
        {
        case SignalKind::Number:
        case SignalKind::Vector:
            for (std::size_t index = 0; index < signal.size; ++index)
                if (std::memcmp(values + index, &NotWritten, sizeof(double)) == 0) FailNotWritten(signal);
            break;
        case SignalKind::Flag:
            if (flags_[place] == FlagNotWritten) FailNotWritten(signal);
            if (flags_[place] > 1) Fail(signal, "is a flag and holds " + std::to_string(flags_[place]) + ", not 0 or 1");
            *values = flags_[place];
            break;
        case SignalKind::Category:
            if (categories_[place] == CategoryNotWritten) FailNotWritten(signal);
            if (categories_[place] < 0 || static_cast<std::size_t>(categories_[place]) >= signal.names.size())
                Fail(signal, "holds " + std::to_string(categories_[place]) + ": its " + std::to_string(signal.names.size())
                        + " values are numbered from 0");
            *values = categories_[place];
            break;
        }
    }
}

} // namespace ppokit::compute
