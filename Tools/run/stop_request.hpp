// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tools/stop_request.hpp
 * @brief A graceful stop asked from the terminal (Ctrl+C, SIGTERM), merged with the stop of
 *        the Studio control channel into one decision.
 * @details The first signal raises a flag and, at once, prints the notice given to
 * StopSignals (so that a user who pressed Ctrl+C knows it was heard): the training loop reads
 * the flag at its next boundary, finishes the update in progress, saves and exits as it does
 * for a Studio stop. The handler then gives the signal back its default action, so a second
 * signal ends the process at once.
 *
 * @code
 * ppokit::tools::StopSignals const signals(ppokit::tools::TrainingStopNotice); // for the time of the training
 * ppokit::tools::StopGate<ipc::Worker> stop(control);        // control may be null
 * while (training)
 * {
 *     if (!stop.Continue()) { Save(); return 0; }            // waits on a Studio pause, which a signal ends
 *     Collect(); Update();
 *     if (stop.Stopping()) { stop.Saving(); Save(); return 0; }
 * }
 * @endcode
 */
#pragma once

namespace ppokit::tools {

/** @brief What a training prints on standard error when the first stop signal arrives. */
inline constexpr char TrainingStopNotice[] = "Stopping after this update (Ctrl+C again to kill)...\n";

/**
 * @brief Catches the stop signals of the process while it lives: SIGINT and SIGTERM, and
 *        SIGBREAK on Windows (Ctrl+Break).
 * @details One instance at a time. A signal the process was started to ignore (nohup, a
 * background job of a non-interactive shell) stays ignored. The destructor puts the former
 * handlers back and forgets a request.
 *
 * Windows: closing the console window, logging off and shutting down also reach the SIGBREAK
 * handler (the C runtime maps CTRL_CLOSE_EVENT, CTRL_LOGOFF_EVENT and CTRL_SHUTDOWN_EVENT to
 * it), but the system ends the process as soon as the handler returns: no update boundary is
 * reached and nothing is saved then. Only Ctrl+C and Ctrl+Break stop a run gracefully there.
 */
class StopSignals final
{
public:
    /**
     * @brief Installs the handlers and clears any earlier request.
     * @param notice Text written to standard error, from the handler, when the first signal
     *        arrives; null for none. It must live as long as the instance (a literal).
     */
    explicit StopSignals(char const* notice = nullptr) noexcept;
    /** @brief Puts the former handlers back and clears the request. */
    ~StopSignals();
    StopSignals(StopSignals const&) = delete;
    StopSignals& operator=(StopSignals const&) = delete;

    /**
     * @brief Whether a stop signal arrived since the handlers were installed.
     * @return True from the first signal on.
     */
    static bool Requested() noexcept;
    /** @brief The number of that signal, for who ends the process as it would have done; 0 before. */
    static int Signal() noexcept;
    /** @brief The number of the signal that the last instance heard, once it is gone; 0 when it heard none. */
    static int Last() noexcept;
};

/**
 * @brief Ends the process as `signal` ends one that does not catch it, once what it was caught for is done.
 * @details Who started the process sees no difference: neither the exit code of a success, nor a script that goes on after
 * the Ctrl+C that was meant to end it.
 */
[[noreturn]] void EndAsSignal(int signal) noexcept;

/**
 * @brief The stop decision of a run: the Studio's (a control channel) or the terminal's
 *        (StopSignals), whichever comes first.
 * @tparam Control A control channel with `bool Continue(bool (*interrupted)() noexcept)`
 *         (a pause that ends when `interrupted` says so), `bool Stopping() const` and
 *         `void Saving()` (ipc::Worker).
 */
template<typename Control>
class StopGate final
{
public:
    /**
     * @brief Builds the gate of a run.
     * @param control The control channel of the run, or null for a run without one; it must
     *        outlive the gate.
     */
    explicit StopGate(Control* control) noexcept : control_(control) {}

    /**
     * @brief At a boundary of the simulation: waits while the Studio pauses the run. A stop
     *        signal ends that pause: the run stops without waiting to be resumed.
     * @return False once a stop is requested, by the Studio or by a signal.
     */
    bool Continue()
    {
        bool const proceed = control_ == nullptr || control_->Continue(&StopSignals::Requested);
        return proceed && !StopSignals::Requested();
    }

    /**
     * @brief Whether a stop is requested, without waiting.
     * @return True once the Studio or a signal asked for it.
     */
    bool Stopping() const noexcept
    {
        return (control_ != nullptr && control_->Stopping()) || StopSignals::Requested();
    }

    /** @brief Tells the Studio, when there is one, that the run saves before it stops. */
    void Saving() noexcept
    {
        if (control_ != nullptr)
        {
            control_->Saving();
        }
    }

private:
    Control* control_;
};

} // namespace ppokit::tools
