// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/include/ppokit/distributed/computer_watch.hpp
 * @brief What a person does with the other computers: see them, add one, measure one.
 */
#pragma once

#include "ppokit/distributed/paired_computers.hpp"
#include "ppokit/distributed/progress_listener.hpp"

#include <chrono>
#include <memory>
#include <string>
#include <vector>

namespace ppokit::distributed {

enum class ComputerState
{
    /** @brief Added, there, and free. */
    Ready,
    /** @brief It helps a main program, this computer's or another. */
    Busy,
    Offline,
    /** @brief It announces itself, and its code was not typed here. */
    NotAdded,
    /** @brief A new code was drawn there since it was added. */
    CodeChanged,
    OtherVersion,
    OtherVariant,
};

struct WatchedComputer final
{
    std::string id;
    /** @brief The name it has here once added, or the one it gives itself. */
    std::string name;
    ComputerState state = ComputerState::Offline;
    /** @brief What the user can do about it; empty when nothing is needed. */
    std::string advice;
    bool added = false;
    bool enabled = false;
    /** @brief Threads used there at most, 0 for all; then those it offers, 0 when it is not there. */
    std::size_t threads = 0;
    std::size_t offeredThreads = 0;
    /** @brief Empty when it is not there. */
    std::string address;
    std::string variant;
    std::string version;

    bool operator==(WatchedComputer const& other) const;
};

struct ComputersSeen final
{
    /** @brief Those added, in their order, then the others by name. */
    std::vector<WatchedComputer> computers;
    /** @brief Those of this computer, to type on one that does not find it by itself. */
    std::vector<std::string> addresses;
    /** @brief Why nothing can be seen; empty when all is well. */
    std::string problem;

    bool operator==(ComputersSeen const& other) const
    {
        return computers == other.computers && addresses == other.addresses && problem == other.problem;
    }
};

/** @brief Watches the computers without giving them work: the announcements, and a connection to each one added. */
class ComputerWatch final
{
public:
    explicit ComputerWatch(PairedComputers paired = PairedComputers());
    ~ComputerWatch();

    /** @brief Listens for `patience`, then says what is known. A problem is told in the answer, and tried again at the next call. */
    ComputersSeen Look(std::chrono::milliseconds patience);

private:
    struct State;
    std::unique_ptr<State> state_;
};

/**
 * @brief Adds the computer that shows `code`, whichever it is among those that announce themselves.
 * @param name Its name here; empty for the one it gives itself.
 * @return It, as it was added; it keeps its threads if it was already there.
 * @throws std::invalid_argument for something that is not a code; std::runtime_error, with what to do, when no computer has it.
 */
PairedComputer AddComputer(PairedComputers& paired, std::string const& code, std::string const& name, std::chrono::milliseconds patience,
    ProgressListener const& listener = {});

struct ComputerMeasure final
{
    std::string name;
    /** @brief The median round trip of a small message. */
    std::chrono::microseconds latency{0};
    double sendMebibytesPerSecond = 0.0;
    double receiveMebibytesPerSecond = 0.0;
};

/** @brief Measures the connection to a computer that was added. @throws std::runtime_error, with what to do */
ComputerMeasure MeasureComputer(PairedComputers& paired, std::string const& name, std::chrono::milliseconds patience,
    ProgressListener const& listener = {});

} // namespace ppokit::distributed
