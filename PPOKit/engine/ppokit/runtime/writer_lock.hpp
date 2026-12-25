// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once

#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace ppokit::runtime {

/** @brief The file a WriterLock locks in each output directory; it stays there, unlocked, once released. */
inline constexpr char WriterLockFileName[] = ".ppokit-writer.lock";

/**
 * @brief Thrown by WriterLock when another process holds the lock of a directory; any other
 *        failure (the lock file cannot be created or opened) is a std::system_error with the
 *        operating system's reason.
 */
class WriterLockHeld final : public std::runtime_error
{
public:
    explicit WriterLockHeld(std::string const& message) : std::runtime_error(message) {}
};

/** @brief An exclusive, nonblocking OS lock on each canonical output directory.
 * @details The files outlive a process. The kernel releases their locks on crash or exit.
 * Readers can open published artifacts without taking a writer lock.
 */
class WriterLock final
{
public:
    /**
     * @brief Locks the directory of each of `outputs`, creating it and its lock file if needed.
     * @throws WriterLockHeld when another process holds one of them; std::system_error when a
     *         lock file cannot be created or opened (permissions, a read-only disk...).
     */
    explicit WriterLock(std::vector<std::filesystem::path> const& outputs);
    ~WriterLock();
    WriterLock(WriterLock const&) = delete;
    WriterLock& operator=(WriterLock const&) = delete;

private:
    struct Handle;
    std::vector<std::unique_ptr<Handle>> held_;
};

} // namespace ppokit::runtime
