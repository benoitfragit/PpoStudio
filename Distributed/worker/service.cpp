// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/worker/service.cpp
 * @brief One thread announces and hears; each connection has its own.
 */
#include "worker/service.hpp"

#include "host/this_computer.hpp"

#include <algorithm>

namespace ppokit::distributed::worker {

using namespace std::chrono_literals;

Service::Service(Notebook& notebook, Desk& desk, Settings settings)
    : notebook_(notebook), desk_(desk), settings_(std::move(settings)), store_(notebook.Folder() / "projects", settings_.store),
      workshop_{notebook_, desk_, store_, settings_.program}, socket_(0, settings_.network.loopback)
{
    thread_ = std::thread([this] {
        auto next = std::chrono::steady_clock::now();
        for (;;)
        {
            {
                std::lock_guard<std::mutex> const lock(mutex_);
                if (stopping_) return;
            }
            try
            {
                if (std::chrono::steady_clock::now() >= next)
                {
                    // From now: a computer that slept does not announce itself for the time it slept.
                    next = std::chrono::steady_clock::now() + settings_.announce;
                    Sweep();
                    Announce();
                }
                Hear(50ms);
            }
            catch (std::exception const&)
            {
                // No memory or no socket left: it may be better the next time.
                std::this_thread::sleep_for(50ms);
            }
        }
    });
}

Service::~Service()
{
    {
        std::lock_guard<std::mutex> const lock(mutex_);
        stopping_ = true;
    }
    thread_.join();
    for (Connection& connection : connections_)
    {
        std::shared_ptr<transport::Channel> channel;
        {
            std::lock_guard<std::mutex> const lock(mutex_);
            channel = connection.channel;
        }
        if (channel) channel->Close("ppokit-worker was closed");
        connection.thread.join();
    }
}

protocol::Announcement Service::Self() const
{
    protocol::Announcement self;
    self.worker = notebook_.Id();
    self.codeSerial = notebook_.CodeSerial();
    self.busy = desk_.Now().busy;
    self.threads = static_cast<std::uint16_t>(workshop_.Threads());
    self.name = notebook_.Name();
    self.variant = host::Variant();
    self.version = host::Version();
    return self;
}

void Service::Announce()
{
    formerTag_ = tag_;
    tag_ = protection::SodiumProtection().Random<8>();
    protocol::Announcement self = Self();
    self.tag = tag_;
    Bytes const datagram = protocol::Encode(self);
    // The networks are asked again each time: a cable or a Wi-Fi comes and goes. This computer is one of them, for a main
    // program that runs beside.
    std::vector<std::uint32_t> places{0x7F000001U};
    if (!settings_.network.loopback)
        for (transport::LocalNetwork const& network : transport::LocalNetworks()) places.push_back(network.broadcast);
    std::optional<std::uint32_t> address;
    {
        std::lock_guard<std::mutex> const lock(mutex_);
        address = address_;
    }
    for (std::uint16_t offset = 0; offset < transport::Ports; ++offset)
    {
        std::uint16_t const port = static_cast<std::uint16_t>(settings_.network.firstPort + offset);
        for (std::uint32_t const place : places) socket_.Send(datagram, {place, port});
        if (address) Call({*address, port}, {}, true);
    }
}

void Service::Hear(std::chrono::milliseconds patience)
{
    auto const received = socket_.Receive(patience);
    if (!received) return;
    auto const offer = protocol::DecodeOffer(received->datagram.data(), received->datagram.size());
    // Only who heard one of the last announcements can repeat its tag.
    if (!offer || offer->protocol != protocol::ProtocolVersion || (offer->tag != tag_ && offer->tag != formerTag_)) return;
    // Anyone on the network heard it: the worker is sent nowhere but to a main program.
    if (offer->port < settings_.network.firstPort || offer->port >= settings_.network.firstPort + transport::Ports) return;
    Call({received->from.address, offer->port}, offer->program, false);
}

void Service::Call(transport::Endpoint const& to, protocol::Tag const& program, bool byAddress)
{
    if (!failures_.Allows(to.address)) return;
    std::lock_guard<std::mutex> const lock(mutex_);
    std::size_t open = 0;
    for (Connection const& connection : connections_)
    {
        if (connection.over) continue;
        ++open;
        bool const same = (connection.to.address == to.address && connection.to.port == to.port) || (!byAddress && connection.program == program);
        if (same) return;
    }
    if (open >= MaximumConnections || connections_.size() >= MaximumCalls) return;
    Connection& connection = connections_.emplace_back();
    connection.to = to;
    connection.program = program;
    connection.byAddress = byAddress;
    try
    {
        connection.thread = std::thread([this, &connection] { Talk(connection); });
    }
    catch (std::system_error const&)
    {
        connections_.pop_back();
    }
}

void Service::Talk(Connection& connection)
{
    std::optional<std::string> problem;
    try
    {
        auto stream = transport::Connect(connection.to, 2s);
        protocol::Announcement const self = Self();
        auto reached = transport::Call(std::move(stream), {self, notebook_.Code()}, protection::SodiumProtection(), settings_.channel);
        failures_.Succeeded(connection.to.address);
        std::shared_ptr<transport::Channel> const channel = std::move(reached.channel);
        bool stopped = false;
        {
            std::lock_guard<std::mutex> const lock(mutex_);
            connection.channel = channel;
            // A code drawn during the handshake ends this connection too.
            stopped = stopping_ || notebook_.CodeSerial() != self.codeSerial;
        }
        if (!stopped)
            Serve(*channel, reached.peer, workshop_, [&](std::string const& main) {
                std::lock_guard<std::mutex> const lock(mutex_);
                connection.main = main;
                if (connection.byAddress) problem_.clear();
            });
    }
    catch (transport::HandshakeFailed const& failure)
    {
        // A main computer that does not know this one yet does no wrong: it is called until its user types the code.
        if (failure.farewell != protocol::Farewell::NotPaired) failures_.Failed(connection.to.address);
        problem = transport::AddressText(connection.to.address) + ": " + failure.what();
    }
    catch (std::exception const&)
    {
        // Nobody listens there: the usual case of the ports where no main program is.
    }
    // Declared before the lock: a channel takes a moment to end, which the window does not wait for.
    std::shared_ptr<transport::Channel> ended;
    std::lock_guard<std::mutex> const lock(mutex_);
    if (problem && address_) problem_ = *problem;
    ended.swap(connection.channel);
    connection.main.clear();
    connection.over = true;
}

void Service::Sweep()
{
    std::list<Connection> over;
    {
        std::lock_guard<std::mutex> const lock(mutex_);
        for (auto entry = connections_.begin(); entry != connections_.end();)
        {
            auto const next = std::next(entry);
            if (entry->over) over.splice(over.end(), connections_, entry);
            entry = next;
        }
    }
    for (Connection& connection : over) connection.thread.join();
}

ServiceState Service::Now() const
{
    ServiceState state;
    state.name = notebook_.Name();
    state.code = notebook_.Code().Shown();
    state.desk = desk_.Now();
    std::lock_guard<std::mutex> const lock(mutex_);
    for (Connection const& connection : connections_)
        if (!connection.main.empty() && std::find(state.mains.begin(), state.mains.end(), connection.main) == state.mains.end()) state.mains.push_back(connection.main);
    std::sort(state.mains.begin(), state.mains.end());
    if (address_) state.address = transport::AddressText(*address_);
    state.problem = problem_;
    return state;
}

void Service::NewCode()
{
    notebook_.NewCode();
    std::vector<std::shared_ptr<transport::Channel>> channels;
    {
        std::lock_guard<std::mutex> const lock(mutex_);
        for (Connection const& connection : connections_)
            if (connection.channel) channels.push_back(connection.channel);
    }
    for (auto const& channel : channels) channel->Close("another code was drawn");
}

void Service::ConnectTo(std::string const& address)
{
    std::optional<std::uint32_t> parsed;
    if (address.find_first_not_of(" \t") != std::string::npos)
    {
        parsed = transport::ParseAddress(address);
        if (!parsed) throw std::invalid_argument("'" + address + "' is not an address: it looks like 192.168.1.20");
    }
    std::lock_guard<std::mutex> const lock(mutex_);
    address_ = parsed;
    problem_.clear();
}

} // namespace ppokit::distributed::worker
