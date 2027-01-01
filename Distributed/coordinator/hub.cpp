// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Hearing, offering and greeting.
 */
#include "coordinator/hub.hpp"

#include <algorithm>
#include <iterator>
#include <stdexcept>
#include <utility>

namespace ppokit::distributed::coordinator {

using namespace std::chrono_literals;

namespace {

/** @brief The stream of a greeting, and then of its channel: its only owner, that lets the hub close it meanwhile. */
class GreetedStream final : public transport::ByteStream
{
public:
    explicit GreetedStream(std::shared_ptr<transport::ByteStream> stream) noexcept : stream_(std::move(stream)) {}
    std::size_t Read(std::uint8_t* bytes, std::size_t size, std::chrono::milliseconds patience) override { return stream_->Read(bytes, size, patience); }
    void Write(std::uint8_t const* bytes, std::size_t size, std::chrono::milliseconds patience) override { stream_->Write(bytes, size, patience); }
    void Close() noexcept override { stream_->Close(); }

private:
    std::shared_ptr<transport::ByteStream> stream_;
};

} // namespace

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
    // Nobody is accepted any more: the list does not change. All are closed before one is waited for.
    {
        std::lock_guard<std::mutex> const lock(mutex_);
        for (Greeting const& greeting : greetings_)
            if (auto const stream = greeting.stream.lock()) stream->Close();
    }
    for (Greeting& greeting : greetings_) greeting.thread.join();
    greetings_.clear();
}

void Hub::Reclaim()
{
    std::list<Greeting> finished;
    {
        std::lock_guard<std::mutex> const lock(mutex_);
        for (auto greeting = greetings_.begin(); greeting != greetings_.end();)
        {
            auto const next = std::next(greeting);
            if (greeting->finished) finished.splice(finished.end(), greetings_, greeting);
            greeting = next;
        }
    }
    for (Greeting& greeting : finished) greeting.thread.join();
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
    Reclaim();
    auto accepted = listener_->Accept(100ms);
    // An address that fails again and again is not even answered.
    if (!accepted || !failures_.Allows(accepted->from.address)) return;
    std::uint32_t const address = accepted->from.address;
    std::shared_ptr<transport::ByteStream> shared = std::move(accepted->stream);
    Greeting* greeting = nullptr;
    {
        std::lock_guard<std::mutex> const lock(mutex_);
        auto const pending = std::count_if(greetings_.begin(), greetings_.end(), [](Greeting const& other) { return !other.finished; });
        auto const fromOne = std::count_if(greetings_.begin(), greetings_.end(),
            [address](Greeting const& other) { return !other.finished && other.address == address; });
        if (static_cast<std::size_t>(pending) >= MaximumPending || static_cast<std::size_t>(fromOne) >= MaximumPendingFromOne) return;
        greeting = &greetings_.emplace_back();
        greeting->address = address;
        greeting->stream = shared;
    }
    try
    {
        greeting->thread = std::thread([this, greeting, stream = std::make_unique<GreetedStream>(std::move(shared))]() mutable {
            Greet(*greeting, std::move(stream));
        });
    }
    catch (std::exception const&)
    {
        std::lock_guard<std::mutex> const lock(mutex_);
        greetings_.pop_back();
    }
}

void Hub::Greet(Greeting& greeting, std::unique_ptr<transport::ByteStream> stream)
{
    std::uint32_t const address = greeting.address;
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
    std::lock_guard<std::mutex> const lock(mutex_);
    if (worker)
    {
        auto const found = seen_.find(*worker);
        if (found != seen_.end()) found->second.problem = problem;
    }
    if (arrival) arrivals_.push_back(std::move(*arrival));
    greeting.stream.reset();
    greeting.finished = true;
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
