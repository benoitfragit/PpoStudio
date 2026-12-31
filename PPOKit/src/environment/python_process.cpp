// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/environment/python_process.cpp
 * @brief Starting Python and talking to it: two pipes on Windows, a socket pair on POSIX systems.
 */
#include "python_process.hpp"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#endif

namespace ppokit::environment::detail {
namespace {

#if !defined(_WIN32)
/** @brief How long an answer is watched for before the thread sleeps until it comes. */
constexpr int WatchingMicroseconds = 200;
#endif

[[noreturn]] void CannotStart(std::filesystem::path const& python, std::string const& reason)
{
    throw std::runtime_error("Python cannot be started (" + python.u8string() + "): " + reason);
}

#if defined(_WIN32)

/** @brief `text` between quotes, as the C runtime of the program reads it back. */
std::wstring Quoted(std::wstring const& text)
{
    std::wstring quoted = L"\"";
    std::size_t backslashes = 0;
    for (wchar_t const character : text)
    {
        if (character == L'\\')
        {
            ++backslashes;
            continue;
        }
        // Backslashes count only before a quote.
        quoted.append(character == L'"' ? backslashes * 2 + 1 : backslashes, L'\\');
        backslashes = 0;
        quoted += character;
    }
    quoted.append(backslashes * 2, L'\\');
    return quoted + L"\"";
}

/** @brief The ends of a pipe: `mine` stays here, `theirs` goes to the program. */
bool OpenPipe(HANDLE& mine, HANDLE& theirs, bool theyRead)
{
    SECURITY_ATTRIBUTES inherited{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    HANDLE readEnd = nullptr;
    HANDLE writeEnd = nullptr;
    if (!CreatePipe(&readEnd, &writeEnd, &inherited, 1 << 16)) return false;
    mine = theyRead ? writeEnd : readEnd;
    theirs = theyRead ? readEnd : writeEnd;
    return SetHandleInformation(mine, HANDLE_FLAG_INHERIT, 0) != 0;
}

void Close(HANDLE& handle) noexcept
{
    if (handle != nullptr) CloseHandle(handle);
    handle = nullptr;
}

#endif

} // namespace

#if defined(_WIN32)

PythonProcess::PythonProcess(std::filesystem::path const& python, std::string const& code)
{
    HANDLE theirRequests = nullptr;
    HANDLE theirAnswers = nullptr;
    // The error output is lent to the program: a duplicate that it may inherit, when there is one.
    HANDLE theirErrors = nullptr;
    HANDLE const errors = GetStdHandle(STD_ERROR_HANDLE);
    if (errors != nullptr && errors != INVALID_HANDLE_VALUE)
    {
        DuplicateHandle(GetCurrentProcess(), errors, GetCurrentProcess(), &theirErrors, 0, TRUE, DUPLICATE_SAME_ACCESS);
    }
    bool started = OpenPipe(requests_, theirRequests, true) && OpenPipe(answers_, theirAnswers, false);
    DWORD failure = started ? 0 : GetLastError();
    if (started)
    {
        // Only these handles: another program started meanwhile must not keep this channel open.
        std::vector<HANDLE> inherited{theirRequests, theirAnswers};
        if (theirErrors != nullptr) inherited.push_back(theirErrors);
        SIZE_T size = 0;
        InitializeProcThreadAttributeList(nullptr, 1, 0, &size);
        std::vector<unsigned char> storage(size);
        auto* const attributes = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(storage.data());
        started = InitializeProcThreadAttributeList(attributes, 1, 0, &size) != 0;
        if (started)
        {
            started = UpdateProcThreadAttribute(attributes, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherited.data(),
                inherited.size() * sizeof(HANDLE), nullptr, nullptr) != 0;
            STARTUPINFOEXW startup{};
            startup.StartupInfo.cb = sizeof startup;
            startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
            startup.StartupInfo.hStdInput = theirRequests;
            startup.StartupInfo.hStdOutput = theirAnswers;
            startup.StartupInfo.hStdError = theirErrors;
            startup.lpAttributeList = attributes;
            std::wstring command =
                Quoted(python.wstring()) + L" -c " + Quoted(std::wstring(code.begin(), code.end()));
            PROCESS_INFORMATION information{};
            // A process group of its own: Ctrl+C in the terminal does not reach it.
            started = started
                && CreateProcessW(python.wstring().c_str(), command.data(), nullptr, nullptr, TRUE,
                       CREATE_NEW_PROCESS_GROUP | EXTENDED_STARTUPINFO_PRESENT, nullptr, nullptr,
                       &startup.StartupInfo, &information) != 0;
            failure = started ? 0 : GetLastError();
            DeleteProcThreadAttributeList(attributes);
            if (started)
            {
                CloseHandle(information.hThread);
                process_ = information.hProcess;
                JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
                limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                job_ = CreateJobObjectW(nullptr, nullptr);
                if (job_ != nullptr
                    && SetInformationJobObject(job_, JobObjectExtendedLimitInformation, &limits, sizeof limits))
                    AssignProcessToJobObject(job_, process_);
            }
        }
        else
        {
            failure = GetLastError();
        }
    }
    Close(theirRequests);
    Close(theirAnswers);
    Close(theirErrors);
    if (!started)
    {
        Close(requests_);
        Close(answers_);
        CannotStart(python, "Windows error " + std::to_string(failure));
    }
}

bool PythonProcess::Leave(std::chrono::milliseconds moment) noexcept
{
    if (requests_ != nullptr)
    {
        Close(requests_);
        limit_ = std::chrono::steady_clock::now() + ClosingTime;
    }
    // Once the program has ended, its handle says so at every call.
    return WaitForSingleObject(process_, static_cast<DWORD>(std::max<long long>(moment.count(), 0))) == WAIT_OBJECT_0;
}

PythonProcess::~PythonProcess()
{
    Leave(std::chrono::milliseconds(0));
    if (!Leave(std::chrono::duration_cast<std::chrono::milliseconds>(limit_ - std::chrono::steady_clock::now())))
        TerminateProcess(process_, 1);
    Close(answers_);
    Close(process_);
    Close(job_);
}

bool PythonProcess::Send(void const* data, std::size_t size) noexcept
{
    auto const* bytes = static_cast<char const*>(data);
    while (size > 0)
    {
        DWORD written = 0;
        if (!WriteFile(requests_, bytes, static_cast<DWORD>(std::min<std::size_t>(size, 1U << 20)), &written, nullptr))
            return false;
        bytes += written;
        size -= written;
    }
    return true;
}

bool PythonProcess::Receive(void* data, std::size_t size) noexcept
{
    auto* bytes = static_cast<char*>(data);
    while (size > 0)
    {
        DWORD read = 0;
        if (!ReadFile(answers_, bytes, static_cast<DWORD>(std::min<std::size_t>(size, 1U << 20)), &read, nullptr)
            || read == 0)
            return false;
        bytes += read;
        size -= read;
    }
    return true;
}

#else

PythonProcess::PythonProcess(std::filesystem::path const& python, std::string const& code)
{
    int ends[2] = {-1, -1};
    int report[2] = {-1, -1};
    // Closed when a program starts: neither this program nor another one keeps the channel open.
#if defined(SOCK_CLOEXEC)
    bool const opened = ::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, ends) == 0 && ::pipe2(report, O_CLOEXEC) == 0;
#else
    bool const opened = ::socketpair(AF_UNIX, SOCK_STREAM, 0, ends) == 0 && ::pipe(report) == 0;
    for (int const end : {ends[0], ends[1], report[0], report[1]})
        if (end >= 0) ::fcntl(end, F_SETFD, FD_CLOEXEC);
#endif
    std::string const program = python.string();
    char const* const arguments[] = {program.c_str(), "-c", code.c_str(), nullptr};
    pid_t const child = opened ? ::fork() : -1;
    if (child == 0)
    {
        // Between fork and exec, only calls that are safe in a program that has threads.
        ::signal(SIGINT, SIG_IGN);
        // The flag is cleared too: dup2 leaves it when the number was already the right one.
        if (::dup2(ends[1], 0) >= 0 && ::dup2(ends[1], 1) >= 0 && ::fcntl(0, F_SETFD, 0) == 0
            && ::fcntl(1, F_SETFD, 0) == 0)
            ::execv(program.c_str(), const_cast<char* const*>(arguments));
        int const failure = errno;
        [[maybe_unused]] auto const told = ::write(report[1], &failure, sizeof failure);
        ::_exit(127);
    }
    int failure = child < 0 ? errno : 0;
    if (ends[1] >= 0) ::close(ends[1]);
    if (report[1] >= 0) ::close(report[1]);
    if (child > 0)
    {
        // Nothing to read once the program has started: exec closed the other end.
        ssize_t read = 0;
        do read = ::read(report[0], &failure, sizeof failure);
        while (read < 0 && errno == EINTR);
        if (read != static_cast<ssize_t>(sizeof failure)) failure = 0;
        if (failure != 0) ::waitpid(child, nullptr, 0);
    }
    if (report[0] >= 0) ::close(report[0]);
    if (child < 0 || failure != 0)
    {
        if (ends[0] >= 0) ::close(ends[0]);
        CannotStart(python, std::strerror(failure));
    }
#if defined(SO_NOSIGPIPE)
    int const silent = 1;
    ::setsockopt(ends[0], SOL_SOCKET, SO_NOSIGPIPE, &silent, sizeof silent);
#endif
    process_ = child;
    channel_ = ends[0];
}

bool PythonProcess::Leave(std::chrono::milliseconds moment) noexcept
{
    if (channel_ >= 0)
    {
        ::close(channel_);
        channel_ = -1;
        limit_ = std::chrono::steady_clock::now() + ClosingTime;
    }
    auto const limit = std::chrono::steady_clock::now() + moment;
    // POSIX has no wait with a limit for a program: ask again and again.
    while (process_ >= 0 && ::waitpid(process_, nullptr, WNOHANG) == 0)
    {
        if (std::chrono::steady_clock::now() >= limit) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    // The system says it once: from now on, the number may be the one of another program.
    process_ = -1;
    return true;
}

PythonProcess::~PythonProcess()
{
    Leave(std::chrono::milliseconds(0));
    if (Leave(std::chrono::duration_cast<std::chrono::milliseconds>(limit_ - std::chrono::steady_clock::now()))) return;
    ::kill(process_, SIGKILL);
    ::waitpid(process_, nullptr, 0);
}

bool PythonProcess::Send(void const* data, std::size_t size) noexcept
{
#if defined(MSG_NOSIGNAL)
    constexpr int Flags = MSG_NOSIGNAL;
#else
    constexpr int Flags = 0;
#endif
    auto const* bytes = static_cast<char const*>(data);
    while (size > 0)
    {
        ssize_t const sent = ::send(channel_, bytes, size, Flags);
        if (sent < 0 && errno == EINTR) continue;
        if (sent <= 0) return false;
        bytes += sent;
        size -= static_cast<std::size_t>(sent);
    }
    return true;
}

bool PythonProcess::Receive(void* data, std::size_t size) noexcept
{
    auto* bytes = static_cast<char*>(data);
    auto const patience = std::chrono::steady_clock::now() + std::chrono::microseconds(WatchingMicroseconds);
    while (size > 0)
    {
        // Sleeping and waking up cost more than a step of a small game: watch for the answer first.
        bool const watching = std::chrono::steady_clock::now() < patience;
        ssize_t const read = ::recv(channel_, bytes, size, watching ? MSG_DONTWAIT : 0);
        if (read < 0 && errno == EINTR) continue;
        if (read < 0 && watching && (errno == EAGAIN || errno == EWOULDBLOCK))
        {
            std::this_thread::yield();
            continue;
        }
        if (read <= 0) return false;
        bytes += read;
        size -= static_cast<std::size_t>(read);
    }
    return true;
}

#endif

} // namespace ppokit::environment::detail
