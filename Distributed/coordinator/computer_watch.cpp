// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/coordinator/computer_watch.cpp
 * @brief Seeing, adding and measuring the other computers.
 */
#include "ppokit/distributed/computer_watch.hpp"

#include "coordinator/assessment.hpp"
#include "coordinator/meeting.hpp"
#include "coordinator/remote_computer.hpp"

#include <algorithm>
#include <map>
#include <mutex>
#include <set>
#include <tuple>

namespace ppokit::distributed {
namespace {

using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
using coordinator::Hub;

std::chrono::milliseconds Until(Clock::time_point end) { return std::max(std::chrono::ceil<std::chrono::milliseconds>(end - Clock::now()), 0ms); }

std::string Addresses()
{
    std::string text;
    for (transport::LocalNetwork const& network : transport::LocalNetworks()) text += (text.empty() ? "" : " or ") + transport::AddressText(network.address);
    return text.empty() ? "that this computer has once it is on a network" : text;
}

/** @brief Sends echoes and waits for each answer. @return The time they took. */
Clock::duration Echo(transport::Channel& channel, std::size_t size, std::size_t answer, int count)
{
    protocol::Echo echo;
    echo.answer = static_cast<std::uint32_t>(answer);
    echo.size = size;
    Bytes const message = protocol::Encode(echo);
    auto const start = Clock::now();
    try
    {
        for (int sent = 0; sent < count; ++sent) channel.Send(message);
        auto const end = start + coordinator::AnswerPatience;
        for (int answered = 0; answered < count;)
        {
            auto const received = channel.Receive(Until(end));
            if (!received) throw ComputerLost("it takes too long to answer");
            if (protocol::KindOf(*received) == protocol::MessageKind::Status) continue;
            if (protocol::DecodeEcho(*received).size != answer) throw ComputerLost("it answers something else");
            ++answered;
        }
    }
    catch (transport::ChannelClosed const& closed)
    {
        throw ComputerLost(closed.what());
    }
    catch (protocol::MalformedMessage const& error)
    {
        throw ComputerLost(error.what());
    }
    return Clock::now() - start;
}

double Seconds(Clock::duration duration) { return std::max(std::chrono::duration<double>(duration).count(), 1e-9); }

} // namespace

bool WatchedComputer::operator==(WatchedComputer const& other) const
{
    auto const all = [](WatchedComputer const& one) {
        return std::tie(one.id, one.name, one.state, one.advice, one.added, one.enabled, one.threads, one.offeredThreads, one.address, one.variant, one.version);
    };
    return all(*this) == all(other);
}

struct ComputerWatch::State final
{
    struct Visited final
    {
        std::unique_ptr<transport::Channel> channel;
        /** @brief Kept up to date by the Status it sends. */
        protocol::Announcement self;
        std::uint32_t address = 0;
        /** @brief The code it was reached with: with another one, it is met again. */
        std::uint32_t codeSerial = 0;
    };

    PairedComputers paired;
    std::map<std::string, Visited> visited;
    std::mutex mutex;
    /** @brief The identities in `visited`, for the threads of the hub. */
    std::set<std::string> held;
    /** @brief Last: its threads use what is above. */
    std::unique_ptr<Hub> hub;

    void Open()
    {
        if (hub) return;
        hub = std::make_unique<Hub>(coordinator::MeetPaired(paired, [this](PairedComputer const& computer, protocol::Announcement const& self) {
            auto const state = coordinator::Assess(&computer, &self).state;
            if (state != ComputerState::Ready && state != ComputerState::Busy) return false;
            std::lock_guard<std::mutex> const lock(mutex);
            return held.count(computer.id) == 0;
        }));
    }

    void Take(Hub::Arrival arrival)
    {
        auto const computer = coordinator::FindWorker(paired.List(), arrival.self.worker);
        if (!computer || visited.count(computer->id) != 0) return;
        try
        {
            auto const answer = coordinator::Introduce(arrival, protocol::Purpose::Visit, computer->ticket);
            auto const* const welcome = std::get_if<protocol::Welcome>(&answer);
            if (welcome == nullptr) return;
            coordinator::KeepTicket(paired, *computer, *welcome);
            Visited visit;
            visit.self = arrival.self;
            visit.self.name = welcome->self.name;
            visit.self.variant = welcome->self.variant;
            visit.self.version = welcome->self.version;
            visit.self.codeSerial = welcome->codeSerial;
            visit.self.threads = static_cast<std::uint16_t>(std::min<std::size_t>(welcome->self.threads, 65535));
            visit.address = arrival.address;
            visit.codeSerial = computer->codeSerial;
            visit.channel = std::move(arrival.channel);
            visited[computer->id] = std::move(visit);
            std::lock_guard<std::mutex> const lock(mutex);
            held.insert(computer->id);
        }
        catch (ComputerLost const&) {}
    }

    /** @brief Reads what the visited computers say, and forgets those that left or that the user changed. */
    void Refresh(std::vector<PairedComputer> const& computers)
    {
        for (auto entry = visited.begin(); entry != visited.end();)
        {
            Visited& visit = entry->second;
            auto const computer = coordinator::FindWorker(computers, visit.self.worker);
            bool kept = computer && computer->codeSerial == visit.codeSerial;
            try
            {
                while (auto const message = visit.channel->Receive(0ms))
                {
                    protocol::Status const status = protocol::DecodeStatus(*message);
                    visit.self.busy = status.busy;
                    visit.self.threads = status.threads;
                }
            }
            catch (std::exception const&)
            {
                kept = false;
            }
            if (!kept)
            {
                std::lock_guard<std::mutex> const lock(mutex);
                held.erase(entry->first);
            }
            entry = kept ? std::next(entry) : visited.erase(entry);
        }
    }

    static WatchedComputer Describe(PairedComputer const* paired, protocol::Announcement const* self, std::uint32_t address)
    {
        WatchedComputer computer;
        auto assessment = coordinator::Assess(paired, self);
        computer.state = assessment.state;
        computer.advice = std::move(assessment.advice);
        if (paired != nullptr)
        {
            computer.id = paired->id;
            computer.name = paired->name;
            computer.added = true;
            computer.enabled = paired->enabled;
            computer.threads = paired->threads;
        }
        if (self != nullptr)
        {
            if (paired == nullptr)
            {
                computer.id = protocol::Hex(self->worker);
                computer.name = protocol::Shown(self->name);
            }
            computer.offeredThreads = self->threads;
            computer.address = transport::AddressText(address);
            computer.variant = protocol::Shown(self->variant);
            computer.version = protocol::Shown(self->version);
        }
        return computer;
    }

    ComputersSeen Now()
    {
        ComputersSeen seen;
        std::vector<PairedComputer> const computers = paired.List();
        Refresh(computers);
        std::vector<Hub::Seen> heard = hub->Workers();
        std::sort(heard.begin(), heard.end(), [](auto const& a, auto const& b) { return std::tie(a.self.name, a.self.worker) < std::tie(b.self.name, b.self.worker); });
        for (PairedComputer const& computer : computers)
        {
            auto const visit = visited.find(computer.id);
            auto const said = std::find_if(heard.begin(), heard.end(), [&](Hub::Seen const& entry) { return protocol::Hex(entry.self.worker) == computer.id; });
            // What a connected computer says is proved: it goes before the announcements.
            if (visit != visited.end()) seen.computers.push_back(Describe(&computer, &visit->second.self, visit->second.address));
            else if (said != heard.end()) seen.computers.push_back(Describe(&computer, &said->self, said->address));
            else seen.computers.push_back(Describe(&computer, nullptr, 0));
        }
        for (Hub::Seen const& entry : heard)
            if (!coordinator::FindWorker(computers, entry.self.worker)) seen.computers.push_back(Describe(nullptr, &entry.self, entry.address));
        return seen;
    }
};

ComputerWatch::ComputerWatch(PairedComputers paired) : state_(std::make_unique<State>()) { state_->paired = std::move(paired); }

ComputerWatch::~ComputerWatch() = default;

ComputersSeen ComputerWatch::Look(std::chrono::milliseconds patience)
{
    ComputersSeen seen;
    auto const end = Clock::now() + patience;
    try
    {
        state_->Open();
        do
        {
            if (auto arrival = state_->hub->Next(Until(end))) state_->Take(std::move(*arrival));
        } while (Until(end) > 0ms);
        seen = state_->Now();
    }
    catch (std::exception const& error)
    {
        seen.problem = error.what();
        std::this_thread::sleep_until(end);
    }
    for (transport::LocalNetwork const& network : transport::LocalNetworks()) seen.addresses.push_back(transport::AddressText(network.address));
    return seen;
}

PairedComputer AddComputer(PairedComputers& paired, std::string const& typed, std::string const& name, std::chrono::milliseconds patience,
    ProgressListener const& listener)
{
    protection::PairingCode const code = protection::PairingCode::Parse(typed);
    std::mutex mutex;
    // Each computer is tried once: one that has another code would count more as an attack.
    std::set<protocol::Identity> tried;
    coordinator::HubSettings settings;
    settings.main = coordinator::ParseIdentity(paired.Self());
    settings.network = transport::NetworkFromEnvironment();
    settings.codeFor = [&](protocol::Announcement const& self) -> std::optional<protection::PairingCode> {
        std::lock_guard<std::mutex> const lock(mutex);
        tried.insert(self.worker);
        return code;
    };
    settings.offers = [&](protocol::Announcement const& self) {
        std::lock_guard<std::mutex> const lock(mutex);
        return tried.count(self.worker) == 0;
    };
    settings.takes = [](protocol::Announcement const&) { return true; };
    Hub hub(std::move(settings));
    auto const end = Clock::now() + patience;
    while (Until(end) > 0ms && !listener.Stopping())
    {
        auto arrival = hub.Next(std::min(Until(end), 100ms));
        if (!arrival) continue;
        // The ticket it knows already keeps what its user allowed.
        auto const before = coordinator::FindWorker(paired.List(), arrival->self.worker);
        auto const answer = coordinator::Introduce(*arrival, protocol::Purpose::Visit, before ? before->ticket : std::string());
        if (auto const* const refusal = std::get_if<protocol::Refusal>(&answer)) throw std::runtime_error(refusal->text);
        protocol::Welcome const& welcome = std::get<protocol::Welcome>(answer);
        PairedComputer computer = before.value_or(PairedComputer());
        computer.id = welcome.self.id;
        computer.code = code.Text();
        computer.codeSerial = welcome.codeSerial;
        computer.ticket = protocol::Hex(welcome.ticket);
        if (!name.empty() || !before) computer.name = protocol::Shown(name.empty() ? welcome.self.name : name);
        return paired.Put(std::move(computer));
    }
    if (listener.Stopping()) throw std::runtime_error("stopped on request");
    std::string names;
    for (Hub::Seen const& seen : hub.Workers()) names += (names.empty() ? "" : ", ") + protocol::Shown(seen.self.name);
    if (!names.empty()) throw std::runtime_error("none of the computers seen (" + names + ") has this code: check it on the computer to add");
    throw std::runtime_error("no computer announces itself. Start ppokit-worker on the computer to add, on the same network; if it runs, type there, under "
        "'Connect by address', the address " + Addresses());
}

ComputerMeasure MeasureComputer(PairedComputers& paired, std::string const& name, std::chrono::milliseconds patience, ProgressListener const& listener)
{
    PairedComputer const computer = paired.Find(name);
    Hub hub(coordinator::MeetPaired(paired, [&](PairedComputer const& candidate, protocol::Announcement const& self) {
        return candidate.id == computer.id && candidate.codeSerial == self.codeSerial;
    }));
    auto const end = Clock::now() + patience;
    while (Until(end) > 0ms && !listener.Stopping())
    {
        auto arrival = hub.Next(std::min(Until(end), 100ms));
        if (!arrival) continue;
        auto const answer = coordinator::Introduce(*arrival, protocol::Purpose::Visit, computer.ticket);
        if (auto const* const refusal = std::get_if<protocol::Refusal>(&answer)) throw std::runtime_error(computer.name + ": " + refusal->text);
        coordinator::KeepTicket(paired, computer, std::get<protocol::Welcome>(answer));
        transport::Channel& channel = *arrival->channel;
        channel.AllowMessages(protocol::MaximumEcho + 64);

        ComputerMeasure measure;
        measure.name = computer.name;
        std::vector<Clock::duration> trips(21);
        for (Clock::duration& trip : trips) trip = Echo(channel, 0, 0, 1);
        std::sort(trips.begin(), trips.end());
        measure.latency = std::chrono::duration_cast<std::chrono::microseconds>(trips[trips.size() / 2]);
        // One mebibyte first, to know how many make about a second.
        auto const rate = [&](std::size_t sent, std::size_t received) {
            double const one = Seconds(Echo(channel, sent, received, 1));
            int const count = static_cast<int>(std::clamp(1.0 / one, 1.0, 64.0));
            return count / Seconds(Echo(channel, sent, received, count));
        };
        measure.sendMebibytesPerSecond = rate(protocol::MaximumEcho, 0);
        measure.receiveMebibytesPerSecond = rate(0, protocol::MaximumEcho);
        return measure;
    }
    if (listener.Stopping()) throw std::runtime_error("stopped on request");
    auto const seen = hub.Workers();
    auto const self = std::find_if(seen.begin(), seen.end(), [&](Hub::Seen const& entry) { return protocol::Hex(entry.self.worker) == computer.id; });
    auto const found = coordinator::Assess(&computer, self == seen.end() ? nullptr : &self->self);
    throw std::runtime_error(computer.name + " cannot be measured. " + (found.advice.empty() ? "It does not connect: look at its firewall." : found.advice));
}

} // namespace ppokit::distributed
