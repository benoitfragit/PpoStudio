// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/worker/service.hpp
 * @brief A worker at work: it announces itself, connects to the main programs that want it, and serves them.
 */
#pragma once

#include "transport/failures.hpp"
#include "transport/network.hpp"
#include "worker/session.hpp"

#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace ppokit::distributed::worker {

/** @brief Everything a window or a terminal shows. */
struct ServiceState final
{
    std::string name;
    /** @brief As it is shown; a secret. */
    std::string code;
    Desk::Status desk;
    /** @brief The names of the main computers that are connected, each one once. */
    std::vector<std::string> mains;
    /** @brief The address given by the user; empty for none. */
    std::string address;
    /** @brief Why nothing works with this address, or with the network. */
    std::string problem;
};

class Service final
{
public:
    /** @brief Main programs connected at the same time: at work, or to see. */
    static constexpr std::size_t MaximumConnections = 8;
    /** @brief Calls between two announcements, those that ended at once included: an offer costs nothing to who sends it. */
    static constexpr std::size_t MaximumCalls = 32;

    struct Settings final
    {
        std::filesystem::path program;
        transport::NetworkSettings network;
        transport::ChannelSettings channel;
        StoreLimits store;
        /** @brief Between two announcements, and between two calls to an address. */
        std::chrono::milliseconds announce{1000};
    };

    /** @param notebook Outlives the service, as `desk` does. @throws std::runtime_error when there is no network at all. */
    Service(Notebook& notebook, Desk& desk, Settings settings);
    /** @brief Ends the connections and the programs. */
    ~Service();
    Service(Service const&) = delete;
    Service& operator=(Service const&) = delete;

    ServiceState Now() const;
    /** @brief Draws another code; every main computer is disconnected and forgotten. */
    void NewCode();
    /** @brief Calls the main programs at `address` too, for a network where announcements do not pass; empty: no more. @throws std::invalid_argument */
    void ConnectTo(std::string const& address);

private:
    struct Connection final
    {
        transport::Endpoint to;
        /** @brief Of the offer; zeros for one called by address. */
        protocol::Tag program{};
        bool byAddress = false;
        std::string main;
        std::shared_ptr<transport::Channel> channel;
        bool over = false;
        std::thread thread;
    };

    void Announce();
    void Hear(std::chrono::milliseconds patience);
    void Call(transport::Endpoint const& to, protocol::Tag const& program, bool byAddress);
    void Talk(Connection& connection);
    void Sweep();
    protocol::Announcement Self() const;

    Notebook& notebook_;
    Desk& desk_;
    Settings settings_;
    ProjectStore store_;
    Workshop workshop_;
    transport::DatagramSocket socket_;
    transport::Failures failures_;
    /** @brief The last two announcements: an offer may cross the next one. */
    protocol::Tag tag_{};
    protocol::Tag formerTag_{};

    mutable std::mutex mutex_;
    std::list<Connection> connections_;
    std::optional<std::uint32_t> address_;
    std::string problem_;
    bool stopping_ = false;
    std::thread thread_;
};

} // namespace ppokit::distributed::worker
