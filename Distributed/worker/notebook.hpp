// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/worker/notebook.hpp
 * @brief What a worker remembers: who it is, its code, the main computers it met and what its user allowed them.
 */
#pragma once

#include "protection/pairing_code.hpp"
#include "protocol/messages.hpp"

#include <filesystem>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::distributed::worker {

/** @brief What its user allowed to a main computer. */
struct Grant final
{
    /** @brief The name of the project, as the main computer calls it. */
    std::string project;
    /** @brief The CodeDigest that was allowed. */
    std::string code;
    /** @brief Whatever its code becomes. */
    bool always = false;
};

/** @brief worker.json (ppokit.worker/1), readable by its user alone. Any thread. */
class Notebook final
{
public:
    /** @brief Main computers, and projects of each one, remembered at most: the oldest are forgotten first. */
    static constexpr std::size_t MaximumMains = 32;
    static constexpr std::size_t MaximumGrants = 128;

    /** @brief Reads the one in `folder`, or starts it: an identity, a code, the name of this computer. @throws std::runtime_error when it is damaged. */
    explicit Notebook(std::filesystem::path folder);

    std::filesystem::path const& Folder() const noexcept { return folder_; }
    protocol::Identity Id() const;
    std::string Name() const;
    protection::PairingCode Code() const;
    std::uint32_t CodeSerial() const;
    /** @brief Threads lent to the main computers; 0 for all. */
    std::size_t Threads() const;

    /** @throws std::invalid_argument for a name that cannot be shown. */
    void SetName(std::string const& name);
    void SetThreads(std::size_t threads);
    /** @brief Draws another code and forgets every main computer: each one is to be told the new code. */
    void NewCode();

    /**
     * @brief A main computer that proved the code says who it is.
     * @details Its identity is public, and every main computer has the same code: the ticket tells them apart. One that shows
     * the identity of another without its ticket is met as a new one, and finds nothing that was allowed.
     * @return Its ticket.
     */
    protocol::Ticket Meet(protocol::Identity const& main, protocol::Ticket const& ticket);
    std::optional<Grant> Find(protocol::Identity const& main, std::string const& project) const;
    void Allow(protocol::Identity const& main, Grant grant);

private:
    struct Main final
    {
        protocol::Identity id{};
        protocol::Ticket ticket{};
        std::vector<Grant> grants;
    };
    void Read();
    void Save() const;

    std::filesystem::path folder_;
    mutable std::mutex mutex_;
    protocol::Identity id_{};
    std::string name_;
    protection::PairingCode code_;
    std::uint32_t codeSerial_ = 0;
    std::size_t threads_ = 0;
    std::vector<Main> mains_;
};

} // namespace ppokit::distributed::worker
