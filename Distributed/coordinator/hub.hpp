// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Where the workers find a main program: it hears their announcements, offers a port, and greets those that call.
 */
#pragma once

#include "transport/channel.hpp"
#include "transport/failures.hpp"
#include "transport/network.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace ppokit::distributed::coordinator {

/** @brief The functions are called from the threads of the hub. */
struct HubSettings final
{
    protocol::Identity main{};
    /** @brief The code of a worker that calls; nothing for one that is not known. */
    transport::CodeFor codeFor;
    /** @brief Whether to offer a port to a worker that announces itself. */
    std::function<bool(protocol::Announcement const&)> offers;
    /** @brief Whether to keep the connection of a worker that proved its code: it may have called by itself, by address. */
    std::function<bool(protocol::Announcement const&)> takes;
    transport::NetworkSettings network;
    transport::ChannelSettings channel;
};

class Hub final
{
public:
    using Clock = std::chrono::steady_clock;
    /** @brief A worker announces itself each second: one that was not heard for so long is gone. */
    static constexpr std::chrono::seconds Fresh{5};
    /** @brief Connections that have not proved who they are, at the same time. */
    static constexpr std::size_t MaximumPending = 16;
    /** @brief Of these, from one address: who takes its time does not keep the others out. */
    static constexpr std::size_t MaximumPendingFromOne = 4;
    /** @brief Workers remembered: names cost nothing to someone who invents them. */
    static constexpr std::size_t MaximumSeen = 64;

    /** @throws std::runtime_error when the four ports are taken, or a thread cannot start. */
    explicit Hub(HubSettings settings);
    ~Hub();
    Hub(Hub const&) = delete;
    Hub& operator=(Hub const&) = delete;

    std::uint16_t Port() const noexcept { return port_; }

    /** @brief What a worker says of itself. Not proved: good for the screen, not for a decision that matters. */
    struct Seen final
    {
        protocol::Announcement self;
        std::uint32_t address = 0;
        Clock::time_point last;
        /** @brief Why its last connection failed; empty after one that did not. */
        std::string problem;
    };
    /** @brief Those heard lately. */
    std::vector<Seen> Workers() const;

    /** @brief A worker that proved that it has its code. */
    struct Arrival final
    {
        std::unique_ptr<transport::Channel> channel;
        protocol::Announcement self;
        std::uint32_t address = 0;
    };
    std::optional<Arrival> Next(std::chrono::milliseconds patience);

private:
    void Hear();
    void HearOne();
    void Accept();
    void AcceptOne();
    /** @brief Someone who calls, until it proved who it is. */
    struct Greeting final
    {
        std::uint32_t address = 0;
        /** @brief Nothing once the connection is over, or given away with its channel: Stop must not close that one. */
        std::weak_ptr<transport::ByteStream> stream;
        /** @brief Its thread takes the mutex no more, and may be joined. */
        bool finished = false;
        /** @brief Of the accepting thread, then of Stop. */
        std::thread thread;
    };
    void Greet(Greeting& greeting, std::unique_ptr<transport::ByteStream> stream);
    /** @brief Forgets the greetings that are finished. */
    void Reclaim();
    void Remember(protocol::Announcement const& self, std::uint32_t address);
    void Stop() noexcept;

    HubSettings settings_;
    protocol::Tag program_{};
    std::uint16_t port_ = 0;
    std::unique_ptr<transport::DatagramSocket> datagrams_;
    std::unique_ptr<transport::StreamListener> listener_;
    transport::Failures failures_;

    mutable std::mutex mutex_;
    std::condition_variable changed_;
    std::map<protocol::Identity, Seen> seen_;
    std::deque<Arrival> arrivals_;
    /** @brief The greetings going on, and those just finished: a list, since each thread keeps the place of its own. */
    std::list<Greeting> greetings_;
    std::atomic<bool> stopping_{false};
    std::vector<std::thread> threads_;
};

} // namespace ppokit::distributed::coordinator
