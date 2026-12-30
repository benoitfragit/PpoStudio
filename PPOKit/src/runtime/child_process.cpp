// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/runtime/child_process.cpp
 * @brief Starting, reading, writing to and ending a program, on Windows and POSIX systems.
 */
#include "ppokit/runtime/child_process.hpp"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <stdexcept>
#include <thread>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#else
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#if defined(__linux__)
#include <sys/prctl.h>
#endif
#include <unistd.h>
#endif

namespace ppokit::runtime {
namespace {

/** @brief Resolves a launch path before creating the child process. */
std::filesystem::path AbsoluteLaunchPath(std::filesystem::path const& path)
{
    if (path.empty())
    {
        return {};
    }
    std::error_code error;
    std::filesystem::path const absolute = std::filesystem::absolute(path, error);
    if (error)
    {
        throw std::runtime_error("cannot resolve launch path: " + path.u8string());
    }
    return absolute.lexically_normal();
}

#if defined(_WIN32)

std::wstring Wide(std::string const& text)
{
    if (text.empty())
    {
        return {};
    }
    int const size = MultiByteToWideChar(
        CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), static_cast<int>(text.size()), nullptr, 0);
    if (size <= 0)
    {
        throw std::runtime_error("a process argument is not valid UTF-8");
    }
    std::wstring wide(static_cast<std::size_t>(size), L'\0');
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), static_cast<int>(text.size()),
            wide.data(), size) != size)
    {
        throw std::runtime_error("cannot convert a process argument to UTF-16");
    }
    return wide;
}

bool NeedsQuotes(std::wstring const& argument)
{
    return argument.empty() || argument.find_first_of(L" \t\"") != std::wstring::npos;
}

/** @brief Quotes one UTF-16 argument according to CommandLineToArgvW rules. */
std::wstring QuoteWideArgument(std::wstring const& argument)
{
    if (!NeedsQuotes(argument))
    {
        return argument;
    }
    std::wstring quoted = L"\"";
    std::size_t backslashes = 0;
    for (wchar_t const character : argument)
    {
        if (character == L'\\')
        {
            ++backslashes;
            continue;
        }
        quoted.append(backslashes * (character == L'"' ? 2 : 1), L'\\');
        if (character == L'"')
        {
            quoted += L'\\';
        }
        backslashes = 0;
        quoted += character;
    }
    quoted.append(backslashes * 2, L'\\');
    quoted += L'"';
    return quoted;
}

/** @brief Builds the exact UTF-16 command line passed to CreateProcessW. */
std::wstring WideCommandLine(std::filesystem::path const& program, std::vector<std::string> const& arguments)
{
    std::wstring command = QuoteWideArgument(program.wstring());
    for (std::string const& argument : arguments)
    {
        command += L' ';
        command += QuoteWideArgument(Wide(argument));
    }
    return command;
}

/** @brief A pipe whose end `mine` stays here and `theirs` goes to the program. */
bool OpenPipe(HANDLE& mine, HANDLE& theirs, bool theyRead)
{
    SECURITY_ATTRIBUTES inherited{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    HANDLE readEnd = nullptr;
    HANDLE writeEnd = nullptr;
    if (!CreatePipe(&readEnd, &writeEnd, &inherited, 1U << 16U)) return false;
    mine = theyRead ? writeEnd : readEnd;
    theirs = theyRead ? readEnd : writeEnd;
    return SetHandleInformation(mine, HANDLE_FLAG_INHERIT, 0) != FALSE;
}

void Close(HANDLE& handle) noexcept
{
    if (handle != nullptr && handle != INVALID_HANDLE_VALUE) CloseHandle(handle);
    handle = nullptr;
}

#else

/** @brief The longest wait without a look at whether the program ended. */
constexpr std::chrono::milliseconds Slice{100};

void Close(int& descriptor) noexcept
{
    if (descriptor >= 0) ::close(descriptor);
    descriptor = -1;
}

/** @brief Two descriptors that a program started meanwhile does not inherit: a pipe, or two linked sockets. */
bool OpenPair(int (&ends)[2], bool sockets) noexcept
{
#if defined(__linux__)
    return (sockets ? ::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, ends) : ::pipe2(ends, O_CLOEXEC)) == 0;
#else
    if ((sockets ? ::socketpair(AF_UNIX, SOCK_STREAM, 0, ends) : ::pipe(ends)) != 0) return false;
    for (int const end : ends) ::fcntl(end, F_SETFD, FD_CLOEXEC);
    return true;
#endif
}

#endif

} // namespace

struct ChildProcess::State final
{
    std::mutex mutex;
    std::optional<int> exitCode;
    std::atomic<bool> killed{false};
#if defined(_WIN32)
    HANDLE job = nullptr;
    HANDLE process = nullptr;
    HANDLE input = nullptr;
    HANDLE outputs[2] = {nullptr, nullptr};
#else
    pid_t pid = -1;
    /** @brief A socket, not a pipe: writing to a program that is gone is then an error and not a signal. */
    int input = -1;
    int outputs[2] = {-1, -1};
#endif

    ~State()
    {
        Close(input);
        for (auto& output : outputs) Close(output);
#if defined(_WIN32)
        Close(process);
        Close(job);
#endif
    }
};

#if defined(_WIN32)

ChildProcess::ChildProcess(std::filesystem::path const& program, std::vector<std::string> const& arguments, std::filesystem::path const& folder,
    Streams streams)
    : state_(std::make_unique<State>())
{
    std::filesystem::path const executable = AbsoluteLaunchPath(program);
    std::wstring const workingFolder = AbsoluteLaunchPath(folder).wstring();
    std::wstring command = WideCommandLine(executable, arguments);
    bool const separate = streams == Streams::Separate;

    HANDLE theirInput = nullptr;
    HANDLE theirOutput = nullptr;
    HANDLE theirErrors = nullptr;
    bool ready = OpenPipe(state_->outputs[0], theirOutput, false);
    if (separate)
    {
        ready = ready && OpenPipe(state_->input, theirInput, true) && OpenPipe(state_->outputs[1], theirErrors, false);
    }
    else
    {
        SECURITY_ATTRIBUTES inherited{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
        theirInput = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &inherited, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        ready = ready && theirInput != INVALID_HANDLE_VALUE;
    }
    state_->job = CreateJobObjectW(nullptr, nullptr);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    ready = ready && state_->job && SetInformationJobObject(state_->job, JobObjectExtendedLimitInformation, &limits, sizeof limits);

    // A handle list prevents one concurrent launch from inheriting another launch's pipes.
    std::vector<HANDLE> inherited{theirInput, theirOutput};
    if (separate) inherited.push_back(theirErrors);
    SIZE_T attributeSize = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &attributeSize);
    std::vector<unsigned char> attributeStorage(attributeSize);
    auto* const attributes = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attributeStorage.data());
    bool const initialized = ready && InitializeProcThreadAttributeList(attributes, 1, 0, &attributeSize) != FALSE;
    ready = initialized
        && UpdateProcThreadAttribute(attributes, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherited.data(), inherited.size() * sizeof(HANDLE), nullptr, nullptr);
    PROCESS_INFORMATION information{};
    BOOL created = FALSE;
    if (ready)
    {
        STARTUPINFOEXW startup{};
        startup.StartupInfo.cb = sizeof startup;
        startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
        startup.StartupInfo.hStdInput = theirInput;
        startup.StartupInfo.hStdOutput = theirOutput;
        startup.StartupInfo.hStdError = separate ? theirErrors : theirOutput;
        startup.lpAttributeList = attributes;
        created = CreateProcessW(executable.wstring().c_str(), command.data(), nullptr, nullptr, TRUE,
            CREATE_NO_WINDOW | CREATE_SUSPENDED | EXTENDED_STARTUPINFO_PRESENT, nullptr, workingFolder.empty() ? nullptr : workingFolder.c_str(),
            &startup.StartupInfo, &information);
    }
    DWORD const error = GetLastError();
    if (initialized) DeleteProcThreadAttributeList(attributes);
    Close(theirInput);
    Close(theirOutput);
    Close(theirErrors);
    if (!ready) throw std::runtime_error("cannot prepare the child process job and pipes");
    if (!created) throw std::runtime_error("cannot start " + executable.u8string() + " (Windows error " + std::to_string(error) + ")");
    state_->process = information.hProcess;
    bool const running = AssignProcessToJobObject(state_->job, information.hProcess) && ResumeThread(information.hThread) != DWORD(-1);
    CloseHandle(information.hThread);
    if (!running)
    {
        TerminateProcess(information.hProcess, 1);
        throw std::runtime_error("cannot start the child in its job");
    }
}

ChildProcess::~ChildProcess() { Kill(); }

std::optional<int> ChildProcess::ExitCode()
{
    std::lock_guard<std::mutex> const lock(state_->mutex);
    if (!state_->exitCode && WaitForSingleObject(state_->process, 0) == WAIT_OBJECT_0)
    {
        DWORD code = 0;
        GetExitCodeProcess(state_->process, &code);
        state_->exitCode = static_cast<int>(code);
    }
    return state_->exitCode;
}

void ChildProcess::Kill() noexcept
{
    state_->killed = true;
    TerminateJobObject(state_->job, 1);
}

ChildProcess::Read ChildProcess::ReadSome(Output output, void* bytes, std::size_t size, std::chrono::milliseconds patience) noexcept
{
    HANDLE const pipe = state_->outputs[static_cast<std::size_t>(output)];
    auto const end = std::chrono::steady_clock::now() + patience;
    // Without a limit, reading itself waits: the end of the job closes the other end of the pipe.
    while (patience < Forever)
    {
        DWORD available = 0;
        if (!PeekNamedPipe(pipe, nullptr, 0, nullptr, &available, nullptr)) return {0, true};
        if (available != 0) break;
        if (std::chrono::steady_clock::now() >= end) return {};
        std::this_thread::sleep_for(std::min<std::chrono::milliseconds>(patience, std::chrono::milliseconds(5)));
    }
    DWORD read = 0;
    if (!ReadFile(pipe, bytes, static_cast<DWORD>(std::min<std::size_t>(size, 1U << 20U)), &read, nullptr)) return {0, true};
    return {read, false};
}

bool ChildProcess::Write(void const* bytes, std::size_t size) noexcept
{
    auto const* next = static_cast<char const*>(bytes);
    while (size > 0)
    {
        DWORD written = 0;
        if (state_->killed || !WriteFile(state_->input, next, static_cast<DWORD>(std::min<std::size_t>(size, 1U << 20U)), &written, nullptr)) return false;
        next += written;
        size -= written;
    }
    return true;
}

#else

ChildProcess::ChildProcess(std::filesystem::path const& program, std::vector<std::string> const& arguments, std::filesystem::path const& folder,
    Streams streams)
    : state_(std::make_unique<State>())
{
    // Everything the child needs is prepared before fork: it only calls async-signal-safe functions.
    std::string const executable = AbsoluteLaunchPath(program).string();
    std::string const workingFolder = AbsoluteLaunchPath(folder).string();
    std::vector<std::string> words{executable};
    words.insert(words.end(), arguments.begin(), arguments.end());
    std::vector<char*> argv;
    for (std::string& word : words) argv.push_back(word.data());
    argv.push_back(nullptr);

    bool const separate = streams == Streams::Separate;
    int input[2] = {-1, -1};
    int output[2] = {-1, -1};
    int errors[2] = {-1, -1};
    bool const ready = OpenPair(output, false) && (!separate || (OpenPair(input, true) && OpenPair(errors, false)));
    state_->input = input[0];
    state_->outputs[0] = output[0];
    state_->outputs[1] = errors[0];
#if defined(__linux__)
    pid_t const parent = ::getpid();
#endif
    pid_t const pid = ready ? ::fork() : -1;
    if (pid == 0)
    {
#if defined(__linux__)
        // Cover both sides of the fork/prctl race if the owner crashes.
        if (::prctl(PR_SET_PDEATHSIG, SIGKILL) != 0 || ::getppid() != parent) ::_exit(126);
#endif
        if (::setpgid(0, 0) != 0 || (separate && ::dup2(input[1], STDIN_FILENO) < 0) || ::dup2(output[1], STDOUT_FILENO) < 0
            || ::dup2(separate ? errors[1] : output[1], STDERR_FILENO) < 0)
            ::_exit(126);
        if (!workingFolder.empty() && ::chdir(workingFolder.c_str()) != 0) ::_exit(126);
        ::execv(executable.c_str(), argv.data());
        char const message[] = "cannot run the program\n";
        [[maybe_unused]] auto const told = ::write(STDERR_FILENO, message, sizeof message - 1);
        ::_exit(127);
    }
    Close(input[1]);
    Close(output[1]);
    Close(errors[1]);
    if (!ready) throw std::runtime_error("cannot create the pipes of " + executable);
    if (pid < 0) throw std::runtime_error("cannot start " + executable);
    ::setpgid(pid, pid); // The child also sets its group before exec.
    state_->pid = pid;
}

ChildProcess::~ChildProcess()
{
    Kill();
    if (!ExitCode())
    {
        // An uninterruptible child must not freeze its owner or become a zombie later.
        try
        {
            std::thread([child = state_->pid] {
                while (::waitpid(child, nullptr, 0) < 0 && errno == EINTR) {}
            }).detach();
        }
        catch (std::exception const&) {}
    }
}

std::optional<int> ChildProcess::ExitCode()
{
    std::lock_guard<std::mutex> const lock(state_->mutex);
    if (state_->exitCode) return state_->exitCode;
    int status = 0;
    pid_t result;
    do { result = ::waitpid(state_->pid, &status, WNOHANG); } while (result < 0 && errno == EINTR);
    if (result == 0) return std::nullopt;
    if (result == state_->pid && WIFEXITED(status)) state_->exitCode = WEXITSTATUS(status);
    else if (result == state_->pid && WIFSIGNALED(status)) state_->exitCode = 128 + WTERMSIG(status);
    else state_->exitCode = -1;
    return state_->exitCode;
}

void ChildProcess::Kill() noexcept
{
    std::lock_guard<std::mutex> const lock(state_->mutex);
    // Once it ended and its group was killed, these numbers may belong to others.
    if (state_->killed.exchange(true) && state_->exitCode) return;
    ::kill(-state_->pid, SIGKILL);
    // Its group may not exist yet.
    if (!state_->exitCode) ::kill(state_->pid, SIGKILL);
}

ChildProcess::Read ChildProcess::ReadSome(Output output, void* bytes, std::size_t size, std::chrono::milliseconds patience) noexcept
{
    int const pipe = state_->outputs[static_cast<std::size_t>(output)];
    auto const end = std::chrono::steady_clock::now() + patience;
    for (;;)
    {
        // A program that left the group may still hold the pipe of one that was ended: it is not waited for.
        bool const killed = state_->killed;
        auto const left = std::chrono::ceil<std::chrono::milliseconds>(end - std::chrono::steady_clock::now());
        auto const wait = killed ? std::chrono::milliseconds(0) : std::clamp(left, std::chrono::milliseconds(0), Slice);
        pollfd descriptor{pipe, POLLIN, 0};
        int const ready = ::poll(&descriptor, 1, static_cast<int>(wait.count()));
        if (ready > 0)
        {
            ssize_t const read = ::read(pipe, bytes, size);
            if (read > 0) return {static_cast<std::size_t>(read), false};
            if (read == 0 || errno != EINTR) return {0, true};
        }
        else if (ready < 0 && errno != EINTR) return {0, true};
        if (killed) return {0, true};
        if (std::chrono::steady_clock::now() >= end) return {};
    }
}

bool ChildProcess::Write(void const* bytes, std::size_t size) noexcept
{
#if defined(MSG_NOSIGNAL)
    constexpr int Flags = MSG_NOSIGNAL | MSG_DONTWAIT;
#else
    constexpr int Flags = MSG_DONTWAIT;
#endif
    auto const* next = static_cast<char const*>(bytes);
    while (size > 0)
    {
        if (state_->killed) return false;
        ssize_t const sent = ::send(state_->input, next, size, Flags);
        if (sent > 0)
        {
            next += sent;
            size -= static_cast<std::size_t>(sent);
            continue;
        }
        if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return false;
        pollfd descriptor{state_->input, POLLOUT, 0};
        ::poll(&descriptor, 1, static_cast<int>(Slice.count()));
    }
    return true;
}

#endif

} // namespace ppokit::runtime
