// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/include/ppokit/distributed/paired_computers.hpp
 * @brief The computers the user added on this one, in a file of their own that nobody else reads.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace ppokit::distributed {

struct PairedComputer final
{
    /** @brief ComputerDescription::id. */
    std::string id;
    /** @brief The name shown here; each one is different. */
    std::string name;
    /** @brief The code typed by the user: a secret. */
    std::string code;
    /** @brief The number of that code, public: another one means that the code was changed there. */
    std::uint32_t codeSerial = 0;
    /** @brief What the computer gave this one to be recognised by: a secret, 64 hexadecimal characters. */
    std::string ticket;
    bool enabled = true;
    /** @brief Threads used there at most; 0 for all those it offers. */
    std::size_t threads = 0;
};

/**
 * @brief computers.json, read at each question and replaced whole at each change: several programs share it.
 * @throws std::runtime_error from every function when the file is damaged: it is then left as it is, and named.
 */
class PairedComputers final
{
public:
    /** @brief The file in `folder`, which is created for the user alone at the first change. */
    explicit PairedComputers(std::filesystem::path folder = DefaultFolder());

    /** @brief PPOKIT_COMPUTERS_DIR, or the folder "computers" beside the other settings of PPOStudio. */
    static std::filesystem::path DefaultFolder();

    /** @brief The identity of this computer for the others, drawn at the first question. */
    std::string Self();
    std::vector<PairedComputer> List() const;

    /** @brief The one with this name, capitals or not, or this id. @throws std::runtime_error naming those that exist. */
    PairedComputer Find(std::string const& nameOrId) const;

    /** @brief Adds `computer`, or replaces the one of the same id; its name gets a number when another one has it. @return It. */
    PairedComputer Put(PairedComputer computer);
    /** @brief Changes the one that Find finds. @return It. @throws std::runtime_error also for a name that is taken or empty. */
    PairedComputer Change(std::string const& nameOrId, std::function<void(PairedComputer&)> const& change);
    void Remove(std::string const& nameOrId);

private:
    std::filesystem::path file_;
};

} // namespace ppokit::distributed
