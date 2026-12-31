// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Handlers of the stop signals: a flag on the first signal, the default action after.
 */
#include "stop_request.hpp"

#include <atomic>
#include <cerrno>
#include <csignal>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <iterator>

#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif

namespace ppokit::tools {
namespace {

/** @brief The signals that ask a run to stop. */
constexpr int StopSignalNumbers[] = {
    SIGINT,
    SIGTERM,
#if defined(_WIN32) && defined(SIGBREAK)
    SIGBREAK,
#endif
};

using Handler = void (*)(int);

/** @brief The first signal received, or 0. The threads that wait for another computer read it while the handler writes it. */
std::atomic<int> stopRequested{0};
static_assert(std::atomic<int>::is_always_lock_free, "a signal handler may only write an atomic without a lock");

/** @brief What stopRequested was when the last StopSignals went. */
int lastSignal = 0;

/** @brief The handlers in place before StopSignals, in the order of StopSignalNumbers. */
Handler formerHandlers[std::size(StopSignalNumbers)] = {};

/** @brief Notice of the installed StopSignals and its length; written once, before the handlers. */
char const* stopNotice = nullptr;
std::size_t stopNoticeLength = 0;

/** @brief Standard error's file descriptor. */
constexpr int StandardError = 2;

/** @brief Writes the notice with the one output call a signal handler may make (write). */
void WriteNotice() noexcept
{
    if (stopNotice == nullptr || stopRequested != 0) return;
#if defined(_WIN32)
    (void)_write(StandardError, stopNotice, static_cast<unsigned int>(stopNoticeLength));
#else
    // Nothing can be done in a signal handler when standard error refuses the notice.
    ssize_t const written = write(StandardError, stopNotice, stopNoticeLength);
    static_cast<void>(written);
#endif
}

extern "C" void OnStopSignal(int signal)
{
    // The signal may arrive between a call and the reading of its error.
    int const errorOfTheProgram = errno;
    WriteNotice();
    stopRequested = signal;
    // The next one is not caught: a run that does not reach its boundary can still be ended.
    std::signal(signal, SIG_DFL);
    errno = errorOfTheProgram;
}

} // namespace

StopSignals::StopSignals(char const* notice) noexcept
{
    stopRequested = 0;
    lastSignal = 0;
    stopNotice = notice;
    stopNoticeLength = notice == nullptr ? 0 : std::strlen(notice);
    for (std::size_t index = 0; index < std::size(StopSignalNumbers); ++index)
    {
        formerHandlers[index] = std::signal(StopSignalNumbers[index], OnStopSignal);
        if (formerHandlers[index] == SIG_IGN)
        {
            std::signal(StopSignalNumbers[index], SIG_IGN);
        }
    }
}

StopSignals::~StopSignals()
{
    for (std::size_t index = 0; index < std::size(StopSignalNumbers); ++index)
    {
        if (formerHandlers[index] != SIG_ERR)
        {
            std::signal(StopSignalNumbers[index], formerHandlers[index]);
        }
    }
    lastSignal = stopRequested;
    stopRequested = 0;
    stopNotice = nullptr;
    stopNoticeLength = 0;
}

bool StopSignals::Requested() noexcept
{
    return stopRequested != 0;
}

int StopSignals::Signal() noexcept
{
    return stopRequested;
}

int StopSignals::Last() noexcept
{
    return lastSignal;
}

void EndAsSignal(int signal) noexcept
{
#if defined(_WIN32)
    // The exit code of a program that Ctrl+C ended (STATUS_CONTROL_C_EXIT); raise would give 3, that of a suite that did not pass.
    static_cast<void>(signal);
    std::_Exit(static_cast<int>(0xC000013AU));
#else
    std::signal(signal, SIG_DFL);
    std::raise(signal);
    // Only a process that blocks the signal is still there.
    std::_Exit(128 + signal);
#endif
}

} // namespace ppokit::tools
