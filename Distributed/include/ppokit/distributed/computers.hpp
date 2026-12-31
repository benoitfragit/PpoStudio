// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/include/ppokit/distributed/computers.hpp
 * @brief The computers that help this one, as ppokit-run sees them: no socket, no cipher, no PPO.
 * @details A helping computer does one thing: it runs `ppokit-run` on a project it was sent, and
 * carries messages between that program and this one. What the messages hold (episodes to play,
 * steps collected, files of a trial) belongs to the two programs, not to this interface.
 *
 * Implementations: the network (Distributed/coordinator), and the programs of this computer
 * (LocalComputers), which the tests use to play several computers without a network.
 */
#pragma once

#include "ppokit/distributed/bytes.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace ppokit::distributed {

/** @brief A computer went away, or stopped answering: its work is to be given to another. */
class ComputerLost final : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

/** @brief A computer refuses the work (not allowed, another version, no room): giving it again would not help. */
class ComputerRefused final : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

/**
 * @brief What a program of another computer says, such as why it failed, as it can be printed and written in a JSON file.
 * @details Its lines stay; '?' takes the place of what would command a terminal, or is not UTF-8. A long text is cut.
 */
std::string ShownText(std::string const& text);

/** @brief What a computer says of itself. */
struct ComputerDescription final
{
    /** @brief Stable identity, drawn once by the worker (32 hexadecimal characters). */
    std::string id;
    /** @brief The name its user gave it. */
    std::string name;
    std::string system;
    std::string processor;
    /** @brief "linux-x64", "linux-x86", "windows-x64" or "windows-x86": the same for every computer of a job. */
    std::string variant;
    /** @brief Version of PPOStudio: the same for every computer of a job. */
    std::string version;
    std::size_t threads = 1;
    std::uint64_t memoryBytes = 0;
};

/** @brief The traffic with a computer since the job started, for the screen and the bench. */
struct TrafficReport final
{
    std::uint64_t sentBytes = 0;
    std::uint64_t receivedBytes = 0;
    /** @brief Round trip of a small message. */
    std::chrono::microseconds latency{0};
};

/** @brief A program running on a computer. Its standard input and output carry whole messages. */
class RemoteProgram
{
public:
    /** @brief Kills the program if it still runs. */
    virtual ~RemoteProgram() = default;
    /**
     * @brief Sends a message of at most MaximumProgramMessage bytes; returns once it is on its way.
     * @throws ComputerLost; std::length_error for a longer message.
     */
    virtual void Send(Bytes const& message) = 0;
    /**
     * @brief The next message of the program; nothing when `patience` ran out first.
     * @throws ComputerLost when the computer went away, or the program ended without a message
     *         left (what() then holds the last lines it wrote on its error output).
     */
    virtual std::optional<Bytes> Receive(std::chrono::milliseconds patience) = 0;
    /**
     * @brief Bytes of messages that came so far, with those of a message still on its way: on a slow network, they tell a
     *        program that speaks from one that hangs. What only says that the computer is there does not count.
     */
    virtual std::uint64_t ArrivedBytes() const noexcept = 0;
};

/** @brief One computer that accepted to help. Calls come from one thread at a time. */
class Computer
{
public:
    virtual ~Computer() = default;
    virtual ComputerDescription const& Description() const noexcept = 0;
    /** @brief Threads the user lets this job use there. */
    virtual std::size_t Threads() const noexcept = 0;
    /**
     * @brief Makes a project available there; does nothing for one it already holds.
     * @param folder A folder that holds the project and the folders beside it that it reads:
     *        what tools::PackProject made.
     * @param project The project inside `folder` (relative path of the folder of project.json).
     * @param name Its name, for the question asked on that computer.
     * @return How the programs started there name the project.
     * @throws ComputerRefused when the user there does not allow it; ComputerLost; another std::runtime_error, that names
     *         the file, for a folder that no computer would take: a name that Windows does not allow, too many files.
     */
    virtual std::string Offer(std::filesystem::path const& folder, std::filesystem::path const& project,
        std::string const& name) = 0;
    /**
     * @brief Starts `ppokit-run command --project <project> --threads <Threads()> arguments...` there.
     * @details Only the commands made for this (serve-episodes, serve-collection, serve-trial) are accepted, one
     * program at a time: starting one ends the former. The other computer writes `--project` and `--threads`
     * itself, so `arguments` holds neither. The program talks through distributed::ProgramMessages.
     * @throws ComputerRefused, with what to do; ComputerLost
     */
    virtual std::unique_ptr<RemoteProgram> Start(std::string const& project, std::string const& command,
        std::vector<std::string> const& arguments) = 0;
    virtual TrafficReport Traffic() const = 0;
};

/** @brief The computers a job may use, this one left out. */
class Computers
{
public:
    virtual ~Computers() = default;
    /**
     * @brief The enabled computers that are there now, waiting at most `patience` for the ones expected.
     * @details A computer of another version or variant is left out, with a line in `notes` that says what to do. One that
     * says it cannot help is not waited for, nor for long one that says nothing.
     */
    virtual std::vector<std::shared_ptr<Computer>> Gather(std::chrono::milliseconds patience,
        std::vector<std::string>& notes) = 0;
};

} // namespace ppokit::distributed
