// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/include/ppokit/distributed/folder_transfer.hpp
 * @brief A folder that goes from one program to another in messages, without the files the other one already has.
 * @details Its first message is the list of the files, with their sizes and SHA-256; the contents follow. Both programs hold the
 * same KnownFiles, the project that was offered: a file whose contents are there is copied, not sent.
 *
 * What arrives is not trusted: the paths are those a project may have (never outside the folder, sound on Windows as on
 * Linux), the sizes are bounded, no program comes but those of the project where it has them, and the folder takes its place
 * only once every SHA-256 is right.
 */
#pragma once

#include "ppokit/distributed/bytes.hpp"

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>

namespace ppokit::distributed {

/** @brief The contents of a folder, by their SHA-256. */
class KnownFiles final
{
public:
    /** @brief Reads every file of `folder`, which does not change while this is used. @throws std::runtime_error */
    explicit KnownFiles(std::filesystem::path const& folder);
    ~KnownFiles();

private:
    friend class FolderSender;
    friend class FolderReceiver;
    struct State;
    std::unique_ptr<State const> state_;
};

class FolderSender final
{
public:
    /**
     * @param folder Does not change until all was sent; empty folders in it are not sent.
     * @param known Outlives this.
     * @param leftOut Whether a file, by its path in the folder, is not to be sent; empty: every file is.
     * @throws std::runtime_error naming the file, for one that another computer would refuse.
     */
    FolderSender(std::filesystem::path folder, KnownFiles const& known, std::function<bool(std::filesystem::path const&)> const& leftOut = {});
    ~FolderSender();
    /** @brief The next message, of at most a little more than 1 MiB but the first; nothing after the last. @throws std::runtime_error */
    std::optional<Bytes> Next();

private:
    struct State;
    std::unique_ptr<State> state_;
};

class FolderReceiver final
{
public:
    /**
     * @param folder Replaced once all arrived; until then it stays as it is, and what arrives is beside it.
     * @param known Outlives this.
     */
    FolderReceiver(std::filesystem::path folder, KnownFiles const& known);
    /** @brief Removes what is not complete. */
    ~FolderReceiver();
    /**
     * @brief Takes the next message.
     * @return Whether it was the last: `folder` is then in place.
     * @throws std::runtime_error for anything but the next message of a FolderSender with the same known files, or a disk that is full.
     */
    bool Take(Bytes const& message);

private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace ppokit::distributed
