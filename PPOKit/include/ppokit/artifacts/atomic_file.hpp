// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/artifacts/atomic_file.hpp
 * @brief Transactional replacement of a file: write a temporary, then commit it.
 * @details A reader never observes a missing or partially written artifact.
 * The replacement uses the native atomic-replace primitive of the host OS.
 * Callers choose whether the previous generation is copied to a backup path,
 * because some workflows archive it (FlightControl3D CI uploads
 * `*.previous`). Writers targeting the same file are serialized across
 * processes and always use distinct temporary paths.
 */
#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ios>
#include <locale>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>

namespace ppokit::artifacts {

namespace detail {

/**
 * @brief Bounded cross-process exclusion associated with one normalized path.
 * @details This internal primitive lets multi-file transactions serialize
 * their preparation while each individual member still uses atomic replace.
 */
class ScopedPathLock final
{
public:
    /** @brief Acquires the path lock or throws after the bounded wait. */
    ScopedPathLock(std::filesystem::path const& path, char const* context);
    ~ScopedPathLock();
    ScopedPathLock(ScopedPathLock const&) = delete;
    ScopedPathLock& operator=(ScopedPathLock const&) = delete;

private:
    struct Handle;
    std::unique_ptr<Handle> handle_;
};

/**
 * @brief Returns a process-unique temporary path beside `path`.
 * @param path Final artifact path.
 * @param suffix Human-readable temporary suffix.
 * @return A path on the same filesystem as the final artifact.
 */
std::filesystem::path UniqueTemporaryPath(std::filesystem::path const& path, char const* suffix);

/**
 * @brief Removes the temporary files of `path` that killed processes left beside it.
 * @details Only regular files named exactly as UniqueTemporaryPath names them
 * (`<path><suffix>.<process>.<sequence>`). The caller holds the lock under which `path` is
 * written, so that no live writer owns one of them. A file that cannot be removed stays.
 * @param path Final artifact path.
 * @param suffix Suffix the writers of `path` give to UniqueTemporaryPath.
 */
void RemoveAbandonedTemporaries(std::filesystem::path const& path, char const* suffix) noexcept;

/**
 * @brief Flushes a closed file through the operating-system cache.
 * @param path File whose bytes must reach stable storage.
 * @param context Short owner name used in error messages.
 * @throws ArtifactWriteError when the file cannot be opened or synchronized.
 */
void SynchronizeFile(std::filesystem::path const& path, char const* context);

} // namespace detail

/** @brief What happens to the previous file once the new one is committed. */
enum class BackupPolicy : std::uint8_t
{
    /** No previous generation is kept; a stale backup is removed before commit. */
    RemoveAfterCommit,
    /** The backup stays on disk as the previous generation of the artifact. */
    KeepPrevious,
    /** No previous generation is kept, and a file named like a backup is left alone: it is not ours
        (a file the user chose to write, such as an exported header or a report). */
    LeaveBackupAlone,
};

/** @brief Options of WriteFileAtomically; defaults suit most checkpoints. */
struct AtomicWriteOptions final
{
    /** Suffix appended to the final path for the temporary file. */
    char const* temporarySuffix = ".tmp";
    /** Suffix appended to the final path for the previous generation. */
    char const* backupSuffix = ".bak";
    /** Whether the previous generation survives a successful commit. */
    BackupPolicy backupPolicy = BackupPolicy::RemoveAfterCommit;
    /** Create missing parent directories before writing. */
    bool createParentDirectories = true;
    /** Open mode of the temporary stream; `trunc` is always added. */
    std::ios::openmode mode = std::ios::out;

    /** @brief Copy an existing payload byte for byte, including its original line endings. */
    static AtomicWriteOptions Binary() noexcept
    {
        AtomicWriteOptions options;
        options.mode = std::ios::binary;
        return options;
    }

    /** @brief Options that keep the previous generation under `path + backupSuffix`. */
    static AtomicWriteOptions KeepingPrevious(char const* previousSuffix) noexcept
    {
        AtomicWriteOptions options;
        options.backupSuffix = previousSuffix;
        options.backupPolicy = BackupPolicy::KeepPrevious;
        return options;
    }
};

/** @brief Attempts of a file operation that another process may hold up for a moment: a scanner, or a
           reader without delete sharing, briefly holds a file or a folder on Windows. */
inline constexpr int HeldAttempts = 200;
/** @brief Pause between two of those attempts (HeldAttempts of them: two seconds in all). */
inline constexpr std::chrono::milliseconds HeldPause{10};

/**
 * @brief Runs a file operation again while it fails for a reason that may pass.
 * @tparam Attempt Callable as `std::error_code attempt()`: the error of its failure, or none.
 * @tparam Transient Callable as `bool transient(std::error_code const&)`: whether another try may succeed.
 * @param attempt The operation; it must leave things as they were when it fails.
 * @param transient Which failures are worth another try.
 * @param attempts Most tries (at least one).
 * @param pause Pause between two tries.
 * @return The error of the last try; none when one succeeded.
 */
template<typename Attempt, typename Transient>
std::error_code RetryWhileHeld(Attempt&& attempt, Transient&& transient, int attempts = HeldAttempts,
    std::chrono::milliseconds pause = HeldPause)
{
    std::error_code error = attempt();
    for (int tried = 1; error && tried < attempts && transient(error); ++tried)
    {
        std::this_thread::sleep_for(pause);
        error = attempt();
    }
    return error;
}

/**
 * @brief Whether a file operation failed because another process holds the file or the folder
 *        for a moment, so that RetryWhileHeld may try it again: the one such test of the project.
 * @details On Windows: a sharing or lock violation, a denied access (what a file that a scanner
 * holds, or that is being deleted, reports) and ReplaceFileW's "the replaced file could not be
 * removed" (both files keep their names). On POSIX none: an open file never blocks a rename
 * there, so every failure (ENOENT, EEXIST, ENOTEMPTY, EXDEV, EACCES, EBUSY...) is final.
 * @param error Failure of the operation, as the platform's file functions report it.
 * @return True when another try may succeed.
 */
bool HeldForAMoment(std::error_code const& error) noexcept;

/**
 * @brief Renames a file or a folder, trying again while another process holds it for a moment
 *        (HeldForAMoment, RetryWhileHeld).
 * @param from Path to rename.
 * @param to New path, on the same volume; a folder's must not exist.
 * @throws std::filesystem::filesystem_error naming both paths and the last failure.
 */
void RenameWhileHeld(std::filesystem::path const& from, std::filesystem::path const& to);

namespace detail {

/** @brief ERROR_UNABLE_TO_REMOVE_REPLACED of winerror.h, named on every platform for WhereReplaceFileLeft. */
inline constexpr std::uint32_t UnableToRemoveReplaced = 1175;
/** @brief ERROR_UNABLE_TO_MOVE_REPLACEMENT of winerror.h. */
inline constexpr std::uint32_t UnableToMoveReplacement = 1176;
/** @brief ERROR_UNABLE_TO_MOVE_REPLACEMENT_2 of winerror.h. */
inline constexpr std::uint32_t UnableToMoveReplacement2 = 1177;

/** @brief Where a failed ReplaceFileW, called without a backup name, leaves the replaced and replacement files. */
enum class ReplaceFileLeft : std::uint8_t
{
    /** @brief Both keep their names: the target is whole (every failure but the two below). */
    BothInPlace,
    /**
     * @brief The target's name is free (the replaced file was removed, or renamed to a name of
     *        Windows' choosing) and the replacement keeps its own name: it is the only copy left.
     */
    TargetNameFree,
};

/**
 * @brief What a ReplaceFileW failure without backup name left, as Microsoft documents it.
 * @details ERROR_UNABLE_TO_MOVE_REPLACEMENT: "the replaced file no longer exists and the
 * replacement file exists under its original name"; ERROR_UNABLE_TO_MOVE_REPLACEMENT_2: "the
 * replacement file still exists under its original name ... the file to be replaced still
 * exists with a different name"; any other code, ERROR_UNABLE_TO_REMOVE_REPLACED included:
 * both files keep their names. Pure, so that it is tested on every platform.
 * @param windowsError The code GetLastError gave after ReplaceFileW failed.
 * @return TargetNameFree for the two codes above; BothInPlace otherwise.
 */
ReplaceFileLeft WhereReplaceFileLeft(std::uint32_t windowsError) noexcept;

} // namespace detail

/** @brief Raised when an artifact cannot be written or committed. */
class ArtifactWriteError final : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

/** @brief Returns `path` with `suffix` appended to its last component. */
std::filesystem::path SuffixedPath(std::filesystem::path const& path, char const* suffix);

/**
 * @brief Replaces `path` by an already written `temporary` file.
 * @details On Windows a replacement that another process holds up for a moment (HeldForAMoment)
 * is tried again for up to HeldAttempts times HeldPause. The temporary is removed on failure,
 * except when it is the only copy left: a Windows replacement can remove `path` before it
 * fails (ReplaceFileLeft::TargetNameFree); the temporary is then kept and the error names it.
 * @param temporary The fully written temporary file.
 * @param path Final location, replaced atomically.
 * @param options Synchronization and backup of the previous file.
 * @param context Short owner name used in error messages, e.g. "FlightControl3D checkpoint".
 * @throws ArtifactWriteError when synchronization or the atomic replacement fails.
 */
void CommitTemporaryFile(std::filesystem::path const& temporary, std::filesystem::path const& path,
    AtomicWriteOptions const& options, char const* context);

/**
 * @brief Serializes into a temporary file and atomically replaces `path` with it.
 * @tparam Writer Callable invoked as `writer(std::ostream&)`. The stream writes numbers as the
 *         classic locale does, whatever the global locale of the program.
 * @param path Final artifact path.
 * @param writer Serialization step; it may throw, in which case nothing is replaced.
 * @param options Suffixes, backup policy and open mode.
 * @param context Short owner name used in error messages.
 * @throws ArtifactWriteError on I/O failure; exceptions of `writer` propagate unchanged.
 */
template<typename Writer>
void WriteFileAtomically(std::filesystem::path const& path, Writer&& writer,
    AtomicWriteOptions const& options, char const* context)
{
    if (options.createParentDirectories && path.has_parent_path())
    {
        try
        {
            std::filesystem::create_directories(path.parent_path());
        }
        catch (std::filesystem::filesystem_error const& error)
        {
            throw ArtifactWriteError(std::string(context) + ": cannot create parent directories for '"
                + path.u8string() + "' (" + error.what() + ")");
        }
    }
    auto const temporary = detail::UniqueTemporaryPath(path, options.temporarySuffix);
    try
    {
        std::ofstream stream(temporary, options.mode | std::ios::out | std::ios::trunc);
        stream.imbue(std::locale::classic());
        if (!stream)
        {
            throw ArtifactWriteError(std::string(context) + ": cannot create '" + temporary.u8string() + "'");
        }
        std::forward<Writer>(writer)(static_cast<std::ostream&>(stream));
        stream.flush();
        if (!stream)
        {
            throw ArtifactWriteError(std::string(context) + ": cannot write '" + temporary.u8string() + "'");
        }
        stream.close();
        if (!stream)
        {
            throw ArtifactWriteError(std::string(context) + ": cannot close '" + temporary.u8string() + "'");
        }
    }
    catch (...)
    {
        std::error_code ignored;
        std::filesystem::remove(temporary, ignored);
        throw;
    }
    CommitTemporaryFile(temporary, path, options, context);
}

} // namespace ppokit::artifacts
