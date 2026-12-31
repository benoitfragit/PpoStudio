// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The graceful stop of ppokit-run: the first signal is a request, the second is not
 *        caught any more, and the request merges with the stop of a control channel.
 */
#include "stop_request.hpp"

#include <atomic>
#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <iostream>
#include <string>
#include <thread>

#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace {

using ppokit::tools::StopGate;
using ppokit::tools::StopSignals;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

/** @brief A control channel that counts what the gate asks of it. */
struct FakeControl final
{
    bool stop = false;
    int continued = 0;
    int saving = 0;

    /** @brief What the gate gave to end a pause, as it answered at the last boundary. */
    bool interrupted = false;

    bool Continue(bool (*interruption)() noexcept)
    {
        ++continued;
        interrupted = interruption != nullptr && interruption();
        return !stop;
    }
    bool Stopping() const noexcept { return stop; }
    void Saving() noexcept { ++saving; }
};

/** @brief The handler now in place for a signal (read by installing the default and putting it back). */
bool HasDefaultAction(int signal)
{
    auto const handler = std::signal(signal, SIG_DFL);
    std::signal(signal, handler);
    return handler == SIG_DFL;
}

void WithoutControl()
{
    StopSignals const signals;
    StopGate<FakeControl> gate(nullptr);
    Check(gate.Continue() && !gate.Stopping() && !StopSignals::Requested(), "a run nobody stops continues");
    Check(!HasDefaultAction(SIGINT) && !HasDefaultAction(SIGTERM), "the stop signals are caught during the run");
    std::raise(SIGINT);
    Check(StopSignals::Requested() && gate.Stopping() && !gate.Continue(), "the first Ctrl+C is a request to stop");
    Check(HasDefaultAction(SIGINT), "a second Ctrl+C has its default action: it ends the process");
    Check(!HasDefaultAction(SIGTERM), "the other signal is still caught");
    gate.Saving();
    Check(gate.Stopping(), "saving without a control channel does nothing and keeps the request");
}

void RequestsDoNotOutliveTheirScope()
{
    {
        StopSignals const signals;
        std::raise(SIGTERM);
        Check(StopSignals::Requested(), "SIGTERM is a request to stop too");
    }
    Check(!StopSignals::Requested(), "the request ends with the run");
    Check(HasDefaultAction(SIGINT) && HasDefaultAction(SIGTERM), "the former handlers are back after the run");
    Check(StopSignals::Last() == SIGTERM, "who ends the process after the run knows which signal stopped it");
    StopSignals const again;
    Check(!StopSignals::Requested() && !HasDefaultAction(SIGINT) && StopSignals::Last() == 0, "a new run starts without a request");
}

void IgnoredSignalsStayIgnored()
{
    std::signal(SIGINT, SIG_IGN);
    {
        StopSignals const signals;
        std::raise(SIGINT);
        Check(!StopSignals::Requested(), "a process started to ignore Ctrl+C keeps ignoring it");
    }
    Check(std::signal(SIGINT, SIG_DFL) == SIG_IGN, "and ignores it after the run as before");
}

/** @brief The threads that wait for another computer look for the request while the signal arrives (ThreadSanitizer judges the access). */
void SeenByEveryThread()
{
    StopSignals const signals;
    std::atomic<bool> looking{false};
    int seen = 0;
    std::thread reader(
        [&looking, &seen]
        {
            looking = true;
            while (!StopSignals::Requested()) std::this_thread::yield();
            seen = StopSignals::Signal();
        });
    while (!looking) std::this_thread::yield();
    std::raise(SIGINT);
    reader.join();
    Check(seen == SIGINT, "a thread that waits sees which signal arrived");
}

#if !defined(_WIN32)
/** @brief A signal arrives between a call and the reading of its error. */
void ErrorOfTheProgramIsKept()
{
    // Standard error refuses the notice: it can only be read.
    int const standardError = dup(STDERR_FILENO);
    int const readOnly = open("/dev/null", O_RDONLY);
    dup2(readOnly, STDERR_FILENO);
    int kept = 0;
    {
        StopSignals const signals("Stopping...\n");
        errno = EAGAIN;
        std::raise(SIGINT);
        kept = errno;
    }
    dup2(standardError, STDERR_FILENO);
    close(readOnly);
    close(standardError);
    Check(kept == EAGAIN, "the error the program was about to read is still there after the signal");
}
#endif

void MergedWithControl()
{
    StopSignals const signals;
    FakeControl control;
    StopGate<FakeControl> gate(&control);
    Check(gate.Continue() && control.continued == 1 && !gate.Stopping(), "the gate asks the control channel at a boundary");
    control.stop = true;
    Check(!gate.Continue() && gate.Stopping() && !StopSignals::Requested(), "the stop of the Studio stops the run");
    control.stop = false;
    std::raise(SIGINT);
    Check(!control.interrupted, "without a signal nothing interrupts a pause");
    Check(!gate.Continue() && control.continued == 3, "a signal stops a supervised run, which still serves its pause");
    Check(control.interrupted, "the gate gives the control channel the signal as what ends a pause");
    Check(gate.Stopping(), "either source is enough");
    gate.Saving();
    Check(control.saving == 1, "the Studio is told that the run saves");
}

} // namespace

int main()
{
    WithoutControl();
    RequestsDoNotOutliveTheirScope();
    IgnoredSignalsStayIgnored();
    SeenByEveryThread();
#if !defined(_WIN32)
    ErrorOfTheProgramIsKept();
#endif
    MergedWithControl();
    if (failures != 0)
    {
        std::cerr << failures << " stop request check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "stop request checks passed\n";
    return EXIT_SUCCESS;
}
