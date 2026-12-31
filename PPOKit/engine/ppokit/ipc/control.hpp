// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/** @file control.hpp
 * @brief Session-scoped UDP control for a supervised process. Only IPv4 loopback peers are accepted.
 */
#pragma once

#include "ppokit/runtime/weight_request.hpp"
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace ppokit::ipc
{

enum class Command : std::uint16_t
{
    Pause = 5,
    Resume,
    Stop,
    SetRewards,
    /** @brief Choose the environment the observers (the viewer) watch during training. */
    Observe
};
enum class State : std::uint8_t
{
    Starting,
    Running,
    Paused,
    Stopping,
    Saving,
    Stopped,
    Error
};

/** @brief Observable lifecycle of one correlated command. */
enum class CommandState : std::uint8_t
{
    Pending,
    Received,
    Applied,
    Rejected,
    Indeterminate
};

struct CommandResult final
{
    Command command = Command::Pause;
    CommandState state = CommandState::Pending;
    std::string message;
};

/** @brief Human-readable last state acknowledged by the worker. */
char const *Name(State state) noexcept;

/** @brief The supervisor socket is bound before launch. Tick has a bounded receive budget. */
class Supervisor final
{
  public:
    Supervisor();
    ~Supervisor();
    Supervisor(Supervisor const &) = delete;
    Supervisor &operator=(Supervisor const &) = delete;

    /** @brief Private CLI endpoint. Keep this session capability out of console and journal output. */
    std::string Endpoint() const;
    void Tick();
    /**
     * @brief Gives the signs of life from a thread, until the supervisor is destroyed.
     * @details For a program with a window: minimised, held by its title bar or behind a file dialog, it
     *          calls no Tick, and a run that hears nothing for three seconds ends its pause by itself.
     */
    void KeepAlive();
    /** @brief Queue a command. Stop supersedes all pending commands and remains latched. */
    bool Request(Command command);
    bool SetRewards(runtime::WeightRequest const &request);
    /**
     * @brief Ask the run to show environment `environment` to its observers from its next step.
     * @return False while another command is pending or the run is stopping.
     */
    bool Observe(std::uint32_t environment);
    std::optional<runtime::WeightAnswer> TakeAnswer();
    /** @brief Latest command outcome, including receipt and indeterminate application. */
    std::optional<CommandResult> LastCommandResult() const;
    State LastState() const noexcept;
    bool Connected() const noexcept;
    /** @brief Last terminal payload from the worker, independent of process exit. */
    std::string const &LastError() const noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/** @brief What the supervisor wants of a run now. */
enum class Directive : std::uint8_t
{
    Run,
    Pause,
    Stop
};

/** @brief Something else than the supervisor that ends a pause: polled, true once it asks the run to go on. */
using PauseInterrupt = bool (*)() noexcept;

/** @brief Worker side. Its communication thread handles retries and heartbeat during optimization or pause. */
class Worker final
{
  public:
    explicit Worker(std::string const &endpoint, bool canSetRewards);
    ~Worker();
    Worker(Worker const &) = delete;
    Worker &operator=(Worker const &) = delete;

    /** @brief At a simulation boundary, wait only on a requested pause. False once Stop is latched. */
    bool Continue();
    /**
     * @brief As Continue(), for a run something else may stop too (a signal of the process):
     *        a pause also ends once `interrupted` returns true.
     * @param interrupted Polled during a pause, about every PauseInterruptPollMilliseconds;
     *        null: only the supervisor ends the pause.
     * @return False once Stop is latched. An interruption alone returns true: the caller,
     *         which knows its reason, acts on it.
     */
    bool Continue(PauseInterrupt interrupted);
    /**
     * @brief As Continue(), for a program whose loop must not wait: says what is asked and
     *        reports it as applied. The caller holds its learning itself while it reads Pause.
     */
    Directive Poll() noexcept;
    /** @brief Time between two polls of a pause's interruption. */
    static constexpr int PauseInterruptPollMilliseconds = 50;
    bool Stopping() const noexcept;
    void Saving() noexcept;
    /**
     * @brief Environments the supervisor may ask to observe, once the training has created them.
     * @details A request for an environment beyond them is refused with its reason. A request
     * that comes before (the run still loads) is kept: the training only watches an environment
     * it has. A run that does not train refuses every request.
     */
    void SetObservableEnvironments(std::uint32_t environments) noexcept;
    /** @brief Environment the supervisor last asked to observe (0 until it asks); read at each step. */
    std::uint32_t ObservedEnvironment() const noexcept;
    /** @brief Only the learner thread takes and applies reward changes at a complete update. */
    std::optional<runtime::WeightRequest> TakeWeights();
    void Answer(runtime::WeightAnswer const &answer);
    /** @brief Signal successful completion after the last write. OS exit is observed separately. */
    void Finish();
    /** @brief Best-effort terminal diagnostic. The OS exit code remains authoritative. */
    void Fail(std::string const &reason);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace ppokit::ipc
