// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "ppokit/runtime/writer_lock.hpp"

#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#if defined(_WIN32)
#include <Windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace ppokit::runtime {

struct WriterLock::Handle final
{
#if defined(_WIN32)
    HANDLE file = INVALID_HANDLE_VALUE;
    ~Handle() { if (file != INVALID_HANDLE_VALUE) CloseHandle(file); }
#else
    int file = -1;
    ~Handle() { if (file >= 0) ::close(file); }
#endif
};

namespace {

/**
 * @brief Names the lock of `directory` in a message; built only when a message is needed.
 * @details UTF-8 (`u8string`): on Windows, `string()` throws for a path the code page cannot
 *          spell, and a lock that works must not fail for its message.
 */
std::string LockPlace(std::filesystem::path const& directory)
{
    return "training writer lock in " + directory.u8string();
}

} // namespace

WriterLock::WriterLock(std::vector<std::filesystem::path> const& outputs)
{
    namespace fs = std::filesystem;
    std::set<fs::path> directories;
    for (auto const& output : outputs)
    {
        auto const directory = fs::weakly_canonical(fs::absolute(output)).parent_path();
        fs::create_directories(directory);
        directories.insert(directory);
    }
    for (auto const& directory : directories)
    {
        auto const lock = directory / WriterLockFileName;
        auto handle = std::make_unique<Handle>();
#if defined(_WIN32)
        handle->file = CreateFileW(lock.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
            nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (handle->file == INVALID_HANDLE_VALUE)
        {
            DWORD const error = GetLastError();
            throw std::system_error(static_cast<int>(error), std::system_category(),
                "cannot open the " + LockPlace(directory));
        }
        OVERLAPPED position{};
        if (!LockFileEx(handle->file, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &position))
        {
            DWORD const error = GetLastError();
            if (error == ERROR_LOCK_VIOLATION)
            {
                throw WriterLockHeld("cannot acquire " + LockPlace(directory) + ": another process holds it");
            }
            throw std::system_error(static_cast<int>(error), std::system_category(), "cannot acquire the " + LockPlace(directory));
        }
#else
        handle->file = ::open(lock.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0666);
        if (handle->file < 0)
        {
            int const error = errno;
            throw std::system_error(error, std::generic_category(), "cannot open the " + LockPlace(directory));
        }
        int result = -1;
        do { result = ::flock(handle->file, LOCK_EX | LOCK_NB); } while (result < 0 && errno == EINTR);
        if (result != 0)
        {
            int const error = errno;
            if (error == EWOULDBLOCK)
            {
                throw WriterLockHeld("cannot acquire " + LockPlace(directory) + ": another process holds it");
            }
            throw std::system_error(error, std::generic_category(), "cannot acquire the " + LockPlace(directory));
        }
#endif
        held_.push_back(std::move(handle));
    }
}

WriterLock::~WriterLock() = default;

} // namespace ppokit::runtime
