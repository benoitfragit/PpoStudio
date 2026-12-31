// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/** @file session_control_tests.cpp
 * @brief Loopback protocol isolation and retry tests with an independent wire encoder.
 */
#include "ppokit/ipc/control.hpp"
#include "ppokit/live/datagram.hpp"

#include <array>
#include <chrono>
#include <future>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <thread>

#if !defined(_WIN32)
#include <csignal>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace
{
using namespace ppokit;
using namespace std::chrono_literals;
void Check(bool ok, char const *why)
{
    if (!ok)
        throw std::runtime_error(why);
}

/** @brief Poll until the observable protocol event arrives at a bounded deadline. */
template <class Done> void Await(ipc::Supervisor &host, Done done, std::chrono::seconds timeout = 4s)
{
    auto const deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline)
    {
        host.Tick();
        if (done())
            return;
        std::this_thread::sleep_for(2ms);
    }
    throw std::runtime_error("control event deadline");
}

bool CommandIs(ipc::Supervisor const &host, ipc::Command command, ipc::CommandState state)
{
    auto const result = host.LastCommandResult();
    return result && result->command == command && result->state == state;
}

/** @brief Independent HELLO fixture, in network byte order with sequence 1. */
void CheckWire()
{
    ipc::Supervisor host;
    auto const endpoint = host.Endpoint();
    auto const cut = endpoint.find('/');
    auto const port = static_cast<std::uint16_t>(std::stoul(endpoint.substr(0, cut)));
    live::DatagramSender peer("127.0.0.1", port), other("127.0.0.1", port);
    std::array<unsigned char, 45> bytes{'P', 'P', 'K', 'C', 0, 1, 0, 1};
    for (std::size_t i = 0; i < 16; ++i)
        bytes[8 + i] = static_cast<unsigned char>(std::stoul(endpoint.substr(cut + 1 + 2 * i, 2), nullptr, 16));
    bytes[31] = 1;
    bytes[5] = 2;
    peer.Send(bytes.data(), 44); // Unsupported version.
    bytes[5] = 1;
    bytes[43] = 1;
    peer.Send(bytes.data(), 44); // No payload byte.
    bytes[43] = 0;
    bytes[8] ^= 1;
    peer.Send(bytes.data(), 44); // Different session.
    bytes[8] ^= 1;
    peer.Send(bytes.data(), 17); // Truncated header.
    host.Tick();
    Check(!host.Connected(), "malformed HELLO established a session");
    peer.Send(bytes.data(), 44);
    Await(host, [&] { return host.Connected(); });
    bytes[7] = 4;
    bytes[31] = 3;
    bytes[43] = 1;
    bytes[44] = static_cast<unsigned char>(ipc::State::Paused);
    peer.Send(bytes.data(), 45);
    Await(host, [&] { return host.LastState() == ipc::State::Paused; });
    bytes[44] = static_cast<unsigned char>(ipc::State::Running);
    bytes[31] = 2;
    peer.Send(bytes.data(), 45); // Reordered earlier status.
    bytes[31] = 4;
    other.Send(bytes.data(), 45); // Correct capability, different source port.
    host.Tick();
    Check(host.LastState() == ipc::State::Paused, "stale or wrong-peer status was accepted");
}

void CheckRetries()
{
    ipc::Supervisor host, isolated;
    ipc::Worker worker(host.Endpoint(), true);
    ipc::Worker other(isolated.Endpoint(), false);
    Await(host, [&] { return host.Connected(); });
    Await(isolated, [&] { return isolated.Connected(); });
    Check(host.SetRewards({42, {{0, 0.0}, {1, -1.5}}}), "first request was refused");
    std::optional<runtime::WeightRequest> request;
    Await(host,
          [&]
          {
              request = worker.TakeWeights();
              return request.has_value();
          });
    Await(host, [&] { return CommandIs(host, ipc::Command::SetRewards, ipc::CommandState::Received); });
    Check(request->weights.size() == 2 && request->weights[1].second == -1.5, "reward payload changed");
    // Withhold the application ACK for several retry periods, like a long optimizer update.
    auto const delay = std::chrono::steady_clock::now() + 450ms;
    Await(host, [&] { return std::chrono::steady_clock::now() >= delay; });
    Check(!worker.TakeWeights() && !host.TakeAnswer(), "reward request was applied or confirmed twice");
    worker.Answer({request->id, true, "Applied"});
    std::optional<runtime::WeightAnswer> answer;
    Await(host,
          [&]
          {
              answer = host.TakeAnswer();
              return answer.has_value();
          });
    Check(answer->applied && answer->id == 42, "final reward ACK not correlated");
    Check(CommandIs(host, ipc::Command::SetRewards, ipc::CommandState::Applied),
          "application ACK was not distinguished from receipt");
    host.Request(ipc::Command::Stop);
    Await(host, [&] { return worker.Stopping(); });
    Check(!worker.Continue() && other.Continue(), "stop escaped its session");
    Await(host, [&] { return CommandIs(host, ipc::Command::Stop, ipc::CommandState::Applied); });
    Check(!host.Request(ipc::Command::Resume), "resume cleared a latched stop");
    worker.Saving();
    worker.Finish();
}


/**
 * @brief The watched environment: a choice made while the training still loads is kept (its
 *        environments are not counted yet), one beyond them is then refused, and a run that
 *        does not train refuses every choice.
 */
void CheckWatchedEnvironment()
{
    ipc::Supervisor host, player;
    ipc::Worker worker(host.Endpoint(), true);
    ipc::Worker playing(player.Endpoint(), false);
    Await(host, [&] { return host.Connected(); });
    Await(player, [&] { return player.Connected(); });
    Check(host.Observe(5), "first choice was refused");
    Await(host, [&] { return CommandIs(host, ipc::Command::Observe, ipc::CommandState::Applied); });
    Check(worker.ObservedEnvironment() == 5, "a choice made while the run loads was lost");
    worker.SetObservableEnvironments(4);
    Check(host.Observe(7), "second choice was refused");
    Await(host, [&] { return CommandIs(host, ipc::Command::Observe, ipc::CommandState::Rejected); });
    Check(worker.ObservedEnvironment() == 5, "an environment the run does not have was watched");
    Check(host.Observe(2), "third choice was refused");
    Await(host, [&] { return CommandIs(host, ipc::Command::Observe, ipc::CommandState::Applied); });
    Check(worker.ObservedEnvironment() == 2, "an environment the run has was not watched");
    Check(player.Observe(1), "a choice for a run that does not train was not sent");
    Await(player, [&] { return CommandIs(player, ipc::Command::Observe, ipc::CommandState::Rejected); });
    Check(playing.ObservedEnvironment() == 0, "a run that does not train watched a chosen environment");
    worker.Finish();
    playing.Finish();
}

/** @brief A received command has a bounded indeterminate result, then accepts a correlated late answer. */
void CheckIndeterminateAndLateAnswer()
{
    ipc::Supervisor host;
    ipc::Worker worker(host.Endpoint(), true);
    Await(host, [&] { return host.Connected(); });
    Check(host.SetRewards({7, {{0, 2.0}}}), "indeterminate reward request was refused");
    std::optional<runtime::WeightRequest> request;
    Await(host, [&] {
        // TakeWeights consumes the request. The supervisor may see its receipt on a later tick.
        if (!request)
            request = worker.TakeWeights();
        return request.has_value() && CommandIs(host, ipc::Command::SetRewards, ipc::CommandState::Received);
    });
    Await(host, [&] { return CommandIs(host, ipc::Command::SetRewards, ipc::CommandState::Indeterminate); }, 12s);
    auto answer = host.TakeAnswer();
    Check(answer && !answer->applied && answer->id == 7
            && answer->message.find("not confirmed") != std::string::npos,
        "missing application ACK was not exposed as indeterminate");
    worker.Answer({request->id, true, "Applied late"});
    Await(host, [&] { return CommandIs(host, ipc::Command::SetRewards, ipc::CommandState::Applied); });
    worker.Finish();
}

/** @brief Pause and Saving survive supervisor silence and reconnect without remaining stuck. */
void CheckReconnectDuringStates()
{
    ipc::Supervisor host;
    ipc::Worker worker(host.Endpoint(), false);
    Await(host, [&] { return host.Connected(); });
    Check(host.Request(ipc::Command::Pause), "pause request was refused");
    Await(host, [&] { return CommandIs(host, ipc::Command::Pause, ipc::CommandState::Received); });
    auto continuation = std::async(std::launch::async, [&] { return worker.Continue(); });
    Await(host, [&] { return host.LastState() == ipc::State::Paused
                            && CommandIs(host, ipc::Command::Pause, ipc::CommandState::Applied); });
    // Without supervisor heartbeats, the worker must release Pause autonomously.
    std::this_thread::sleep_for(3200ms);
    Check(continuation.wait_for(1s) == std::future_status::ready && continuation.get(),
        "lost supervisor left the worker paused indefinitely");
    Await(host, [&] { return host.Connected() && host.LastState() == ipc::State::Running; });
    worker.Saving();
    Await(host, [&] { return host.LastState() == ipc::State::Saving; });
    std::this_thread::sleep_for(3200ms);
    Await(host, [&] { return host.Connected() && host.LastState() == ipc::State::Saving; });
    worker.Finish();
}

/** @brief A supervisor that nobody ticks (its window is blocked) keeps a run paused; once it is gone, the run goes on. */
void CheckPauseWithoutTicks()
{
    auto host = std::make_unique<ipc::Supervisor>();
    host->KeepAlive();
    ipc::Worker worker(host->Endpoint(), false);
    std::future<bool> continuation;
    // Destroyed before the future, which waits for the run: a check that fails must not wait for ever.
    struct Release
    {
        std::unique_ptr<ipc::Supervisor> &host;
        ~Release() { host.reset(); }
    } const release{host};
    Await(*host, [&] { return host->Connected(); });
    Check(host->Request(ipc::Command::Pause), "pause request was refused");
    Await(*host, [&] { return CommandIs(*host, ipc::Command::Pause, ipc::CommandState::Received); });
    continuation = std::async(std::launch::async, [&] { return worker.Continue(); });
    Await(*host, [&] { return CommandIs(*host, ipc::Command::Pause, ipc::CommandState::Applied); });
    Check(continuation.wait_for(5s) == std::future_status::timeout, "a paused run went on while its supervisor lived");
    Await(*host, [&] { return host->Connected() && host->LastState() == ipc::State::Paused; });
    host.reset();
    Check(continuation.wait_for(5s) == std::future_status::ready && continuation.get(),
        "a destroyed supervisor left the run paused");
    worker.Finish();
}

#if !defined(_WIN32)
/**
 * @brief A computer that sleeps stops the supervisor and the run together: the pause still holds when they wake up.
 * @details A process that holds both is stopped for longer than the silence that ends a pause.
 */
void CheckPauseAcrossSleep()
{
    pid_t const asleep = fork();
    if (asleep == 0)
    {
        try
        {
            ipc::Supervisor host;
            ipc::Worker worker(host.Endpoint(), false);
            Await(host, [&] { return host.Connected(); });
            host.Request(ipc::Command::Pause);
            Await(host, [&] { return CommandIs(host, ipc::Command::Pause, ipc::CommandState::Received); });
            auto continuation = std::async(std::launch::async, [&] { return worker.Continue(); });
            Await(host, [&] { return CommandIs(host, ipc::Command::Pause, ipc::CommandState::Applied); });
            std::raise(SIGSTOP);
            // The run wakes up a little before its supervisor.
            std::this_thread::sleep_for(200ms);
            auto const awake = std::chrono::steady_clock::now() + 1s;
            Await(host, [&] { return std::chrono::steady_clock::now() >= awake; });
            _exit(continuation.wait_for(0s) == std::future_status::timeout ? 0 : 1);
        }
        catch (std::exception const &)
        {
            _exit(2);
        }
    }
    int status = 0;
    Check(asleep > 0 && waitpid(asleep, &status, WUNTRACED) == asleep && WIFSTOPPED(status), "cannot stop the process");
    std::this_thread::sleep_for(4s);
    kill(asleep, SIGCONT);
    Check(waitpid(asleep, &status, 0) == asleep && WIFEXITED(status) && WEXITSTATUS(status) == 0,
        "a paused run went on after a sleep of the computer");
}
#endif

void CheckTerminalError()
{
    ipc::Supervisor supervisor;
    {
        ipc::Worker worker(supervisor.Endpoint(), false);
        Await(supervisor, [&] { return supervisor.Connected(); });
        worker.Fail("invalid configuration");
    }
    Await(supervisor, [&] { return supervisor.LastError() == "invalid configuration"; });
}
} // namespace

int main()
{
    try
    {
        CheckWire();
        CheckRetries();
        CheckIndeterminateAndLateAnswer();
        CheckWatchedEnvironment();
        CheckReconnectDuringStates();
        CheckPauseWithoutTicks();
#if !defined(_WIN32)
        CheckPauseAcrossSleep();
#endif
        CheckTerminalError();
    }
    catch (std::exception const &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
