// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/worker/project_store.hpp
 * @brief The projects received from the main computers, each one whole and verified, in a folder of the worker.
 */
#pragma once

#include "ppokit/artifacts/sha256.hpp"
#include "protocol/messages.hpp"

#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace ppokit::distributed::worker {

/** @brief What arrives is not what was announced; what() is for the user of the main computer. */
class DamagedProject final : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

/** @brief The disk has no room, or cannot be written. */
class StoreFull final : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

struct StoreLimits final
{
    protocol::ManifestLimits project;
    /** @brief Of all the projects: the ones not used for the longest time go first. */
    std::uint64_t totalBytes = std::uint64_t{10} << 30U;
    /** @brief Kept of one project, for a main computer that goes back to a former version. */
    std::size_t versions = 2;
    /** @brief Left free on the disk. */
    std::uint64_t freeBytes = std::uint64_t{512} << 20U;
};

/**
 * @brief One folder for each version of a project: `files/` as it was sent, `work/` for the programs started on it.
 * @details A project is written aside and takes its place once every SHA-256 is right. The contents that a former version from
 * the same main computer has are copied, not asked: another main computer does not learn what is here. One thread at a time.
 */
class ProjectStore final
{
public:
    explicit ProjectStore(std::filesystem::path folder, StoreLimits limits = {});

    /** @brief A project that arrives; what was written goes with it when it is not finished. */
    class Arrival final
    {
    public:
        ~Arrival();
        Arrival(Arrival const&) = delete;
        Arrival& operator=(Arrival const&) = delete;

        /** @brief The files to send, in this order. */
        std::vector<std::uint32_t> const& Missing() const noexcept { return missing_; }
        /** @throws DamagedProject for a part that is not the next one, or a file whose SHA-256 is wrong; StoreFull. */
        void Take(protocol::FilePart const& part);
        bool Complete() const noexcept { return next_ == missing_.size(); }

    private:
        friend class ProjectStore;
        Arrival(std::string key, protocol::Manifest manifest) : key_(std::move(key)), manifest_(std::move(manifest)) {}

        std::string key_;
        protocol::Manifest manifest_;
        /** @brief Where it is written; empty when the project is already there. */
        std::filesystem::path aside_;
        std::vector<std::uint32_t> missing_;
        std::size_t next_ = 0;
        std::uint64_t offset_ = 0;
        std::ofstream file_;
        artifacts::Sha256 digest_;
    };

    /**
     * @brief Starts to receive a project: verifies what is already there, and prepares the rest.
     * @throws protocol::ManifestRefused; StoreFull; std::filesystem::filesystem_error.
     */
    std::unique_ptr<Arrival> Begin(protocol::Identity const& main, std::string const& name, protocol::Manifest const& manifest);

    /**
     * @brief Where the files of a complete project are before Finish: to be looked at, not started. What the user refuses never
     * takes a place in the store, where another project could name its libraries.
     */
    std::filesystem::path Arrived(Arrival const& arrival) const;

    /** @brief Puts a complete project in place, and removes the oldest ones. @return Its key. */
    std::string Finish(std::unique_ptr<Arrival> arrival);

    std::filesystem::path Files(std::string const& key) const { return folder_ / key / "files"; }
    /** @brief The working directory of its programs, which is created. */
    std::filesystem::path Work(std::string const& key) const;

private:
    struct Entry;
    std::vector<Entry> Entries() const;
    void Prune(std::string const& kept);

    std::filesystem::path folder_;
    StoreLimits limits_;
};

} // namespace ppokit::distributed::worker
