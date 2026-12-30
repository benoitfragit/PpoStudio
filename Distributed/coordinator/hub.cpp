// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/coordinator/hub.cpp
 * @brief Hearing, offering and greeting.
 */
#include "coordinator/hub.hpp"

#include <algorithm>
#include <stdexcept>

namespace ppokit::distributed::coordinator {

using namespace std::chrono_literals;

Hub::Hub(HubSettings settings) : settings_(std::move(settings)), program_(protection::SodiumProtection().Random<8>())
{
    std::string problem;
    for (std::uint16_t offset = 0; offset < transport::Ports && !listener_; ++offset)
    {
        port_ = static_cast<std::uint16_t>(settings_.network.firstPort + offset);
        try
        {
            datagrams_ = std::make_unique<transport::DatagramSocket>(port_, settings_.network.loopback);
            listener_ = std::make_unique<transport::StreamListener>(port_, settings_.network.loopback);
        }
        catch (std::runtime_error const& error)
        {
            problem = error.what();
        }
    }
    if (!listener_)
        throw std::runtime_error("the other computers cannot be reached: four programs already work with them here, or another one uses the ports "
            + std::to_string(settings_.network.firstPort) + " to " + std::to_string(port_) + " (" + problem + ")");
    try
    {
        threads_.emplace_back([this] { Hear(); });
        threads_.emplace_back([this] { Accept(); });
    }
    catch (...)
    {
        Stop();
        throw;
    }
}

Hub::~Hub() { Stop(); }

void Hub::Stop() noexcept
{
    stopping_ = true;
    for (std::thread& thread : threads_) thread.join();
    threads_.clear();
    // The greetings end by themselves, in time: they use this object.
    std::unique_lock<std::mutex> lock(mutex_);
    changed_.wait(lock, [this] { return pending_.empty(); });
}

void Hub::Hear()
{
    while (!stopping_)
    {
        try
        {
            HearOne();
        }
        catch (std::exception const&)
        {
            // No memory left: this one is lost, as any may be.
            std::this_thread::sleep_for(10ms);
        }
    }
}

void Hub::HearOne()
{
    auto const received = datagrams_->Receive(100ms);
    if (!received) return;
    auto const self = protocol::DecodeAnnouncement(received->datagram.data(), received->datagram.size());
    if (!self) return;
    Remember(*self, received->from.address);
    if (self->protocol != protocol::ProtocolVersion || !settings_.offers(*self) || !failures_.Allows(received->from.address)) return;
    protocol::Offer offer;
    offer.tag = self->tag;
    offer.main = settings_.main;
    offer.program = program_;
    offer.port = port_;
    datagrams_->Send(protocol::Encode(offer), received->from);
}

void Hub::Accept()
{
    while (!stopping_)
    {
        try
        {
            AcceptOne();
        }
        catch (std::exception const&)
        {
            std::this_thread::sleep_for(10ms);
        }
    }
}

void Hub::AcceptOne()
{
    auto accepted = listener_->Accept(100ms);
    // An address that fails again and again is not even answered.
    if (!accepted || !failures_.Allows(accepted->from.address)) return;
    std::uint32_t const address = accepted->from.address;
    {
        std::lock_guard<std::mutex> const lock(mutex_);
        if (pending_.size() >= MaximumPending || pending_.count(address) >= MaximumPendingFromOne) return;
        pending_.insert(address);
    }
    try
    {
        std::thread([this, stream = std::move(accepted->stream), address]() mutable { Greet(std::move(stream), address); }).detach();
    }
    catch (std::exception const&)
    {
        std::lock_guard<std::mutex> const lock(mutex_);
        pending_.erase(pending_.find(address));
    }
}

void Hub::Greet(std::unique_ptr<transport::ByteStream> stream, std::uint32_t address)
{
    std::optional<protocol::Identity> worker;
    bool known = false;
    std::string problem;
    std::optional<Arrival> arrival;
    try
    {
        auto reached = transport::Answer(
            std::move(stream), settings_.main,
            [&](protocol::Announcement const& self) {
                auto code = settings_.codeFor(self);
                known = code.has_value();
                return code;
            },
            [&](protocol::Announcement const& self) {
                worker = self.worker;
                Remember(self, address);
            },
            protection::SodiumProtection(), settings_.channel);
        failures_.Succeeded(address);
        if (settings_.takes(reached.peer)) arrival = Arrival{std::move(reached.channel), std::move(reached.peer), address};
    }
    catch (transport::HandshakeFailed const& failure)
    {
        problem = failure.what();
        // A computer that was not added yet, or that has another version, tries again and does no wrong.
        if (known || !worker) failures_.Failed(address);
    }
    catch (std::exception const& failure)
    {
        problem = failure.what();
    }
    // Last: once nothing is pending, this object may go away.
    std::lock_guard<std::mutex> const lock(mutex_);
    if (worker)
    {
        auto const found = seen_.find(*worker);
        if (found != seen_.end()) found->second.problem = problem;
    }
    if (arrival) arrivals_.push_back(std::move(*arrival));
    pending_.erase(pending_.find(address));
    changed_.notify_all();
}

void Hub::Remember(protocol::Announcement const& self, std::uint32_t address)
{
    std::lock_guard<std::mutex> const lock(mutex_);
    auto const now = Clock::now();
    if (seen_.size() >= MaximumSeen && seen_.count(self.worker) == 0)
    {
        auto const oldest = std::min_element(seen_.begin(), seen_.end(), [](auto const& a, auto const& b) { return a.second.last < b.second.last; });
        if (now - oldest->second.last < Fresh) return;
        seen_.erase(oldest);
    }
    Seen& entry = seen_[self.worker];
    entry.self = self;
    entry.address = address;
    entry.last = now;
}

std::vector<Hub::Seen> Hub::Workers() const
{
    std::lock_guard<std::mutex> const lock(mutex_);
    std::vector<Seen> workers;
    auto const now = Clock::now();
    for (auto const& [id, entry] : seen_)
        if (now - entry.last < Fresh) workers.push_back(entry);
    return workers;
}

std::optional<Hub::Arrival> Hub::Next(std::chrono::milliseconds patience)
{
    std::unique_lock<std::mutex> lock(mutex_);
    changed_.wait_for(lock, patience, [this] { return !arrivals_.empty(); });
    if (arrivals_.empty()) return std::nullopt;
    Arrival arrival = std::move(arrivals_.front());
    arrivals_.pop_front();
    return arrival;
}

} // namespace ppokit::distributed::coordinator
