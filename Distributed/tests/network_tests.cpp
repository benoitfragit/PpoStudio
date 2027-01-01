// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Two ppokit-worker and a main program on this computer, over TCP: paired, busy, killed, frozen, back again.
 */
#include "check.hpp"

#include "coordinator/hub.hpp"
#include "host/this_computer.hpp"
#include "ppokit/distributed/computer_watch.hpp"
#include "ppokit/distributed/network_computers.hpp"
#include "ppokit/runtime/child_process.hpp"
#include "protocol/wire.hpp"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <future>
#include <iterator>
#include <memory>

#if !defined(_WIN32)
#include <cerrno>
#include <csignal>
#include <sys/wait.h>
#include <unistd.h>
#endif

using namespace ppokit::distributed;
using namespace ppokit::distributed::test;
using namespace std::chrono_literals;
using ppokit::runtime::ChildProcess;
namespace fs = std::filesystem;

namespace {

void Set(char const* name, std::string const& value)
{
#if defined(_WIN32)
    _putenv_s(name, value.c_str());
#else
    ::setenv(name, value.c_str(), 1);
#endif
}

void Write(fs::path const& file, std::string const& text)
{
    fs::create_directories(file.parent_path());
    std::ofstream(file, std::ios::binary) << text;
}

std::string Read(fs::path const& file)
{
    std::ifstream stream(file, std::ios::binary);
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

/** @brief A ppokit-worker without a screen. */
class Worker final
{
public:
    Worker(fs::path program, fs::path folder, std::string name) : program_(std::move(program)), folder_(std::move(folder)), name_(std::move(name)) { Start(); }

    void Start(std::vector<std::string> const& more = {})
    {
        std::vector<std::string> arguments{"--no-window", "--allow-project", "always", "--name", name_, "--threads", "1", "--config", folder_.u8string()};
        arguments.insert(arguments.end(), more.begin(), more.end());
        process_ = std::make_unique<ChildProcess>(program_, arguments, fs::path(), ChildProcess::Streams::Console);
        Check(Await([&] { return !Code().empty(); }), "the worker draws a code");
    }
    /** @brief It has ended once this returns: the next one refuses to start while its folder is taken. */
    void Kill()
    {
        process_->Kill();
        Check(Await([&] { return ExitCode().has_value(); }), "a worker that is killed ends");
        process_.reset();
    }
    std::optional<int> ExitCode() { return process_->ExitCode(); }

    std::string Code() const
    {
        std::string const text = Read(folder_ / "worker.json");
        std::string const key = "\"code\": \"";
        std::size_t const at = text.find(key);
        return at == std::string::npos ? std::string() : text.substr(at + key.size(), 16);
    }

private:
    fs::path program_;
    fs::path folder_;
    std::string name_;
    std::unique_ptr<ChildProcess> process_;
};

std::string Ask(RemoteProgram& program, std::string const& text)
{
    program.Send({text.begin(), text.end()});
    auto const answer = program.Receive(20s);
    return answer ? std::string(answer->begin(), answer->end()) : "(nothing)";
}

ComputerState StateOf(ComputersSeen const& seen, std::string const& name)
{
    auto const found = std::find_if(seen.computers.begin(), seen.computers.end(), [&](WatchedComputer const& computer) { return computer.name == name; });
    return found == seen.computers.end() ? ComputerState::Offline : found->state;
}

bool Dead(int process)
{
#if defined(_WIN32)
    static_cast<void>(process);
    return true;
#else
    return ::kill(process, 0) != 0 && errno == ESRCH;
#endif
}

bool Has(std::vector<std::string> const& notes, std::string const& words)
{
    return std::any_of(notes.begin(), notes.end(), [&](std::string const& note) { return note.find(words) != std::string::npos; });
}

/**
 * @brief A main program of its own: it starts a program on each computer and says which, then says the first computer it
 * loses, in `report` with ".lost" behind.
 */
int PlayMain(fs::path const& project, fs::path const& report)
{
    NetworkComputers computers;
    std::vector<std::string> notes;
    std::vector<std::unique_ptr<RemoteProgram>> programs;
    std::string processes;
    for (auto const& computer : computers.Gather(20s, notes))
    {
        programs.push_back(computer->Start(computer->Offer(project, "game", "Game"), "serve-episodes", {}));
        processes += Ask(*programs.back(), "process") + "\n";
    }
    Write(report.u8string() + ".new", processes);
    fs::rename(report.u8string() + ".new", report);
    auto const end = std::chrono::steady_clock::now() + 60s;
    while (std::chrono::steady_clock::now() < end)
        for (auto const& program : programs)
        {
            try
            {
                program->Receive(100ms);
            }
            catch (ComputerLost const& lost)
            {
                Write(report.u8string() + ".lost", lost.what());
                return EXIT_SUCCESS;
            }
        }
    return EXIT_FAILURE;
}

/** @brief How long `action` takes. */
template<typename Action>
std::chrono::steady_clock::duration Timed(Action&& action)
{
    auto const begun = std::chrono::steady_clock::now();
    action();
    return std::chrono::steady_clock::now() - begun;
}

/** @brief A computer that announces itself and does nothing else. */
void OtherPrograms(std::uint16_t port)
{
    PairedComputers paired;
    transport::DatagramSocket socket(0, true);
    protocol::Announcement self;
    self.version = "0.1.0";
    self.variant = host::Variant();
    self.name = "PC-Ancien";
    self.worker[0] = 1;
    protocol::Announcement other = self;
    other.version = host::Version();
    other.variant = "windows-x86";
    other.name = "PC-Windows";
    other.worker[0] = 2;
    protocol::Announcement stranger = other;
    stranger.variant = host::Variant();
    stranger.name = "PC-Voisin";
    stranger.worker[0] = 3;
    PairedComputer known;
    known.code = "K7QM4TXB9RWD2HPC";
    known.ticket = std::string(64, '0');
    known.id = protocol::Hex(self.worker);
    known.name = self.name;
    paired.Put(known);
    known.id = protocol::Hex(other.worker);
    known.name = other.name;
    paired.Put(known);

    std::atomic<bool> stop{false};
    std::thread announcer([&] {
        while (!stop)
        {
            for (auto const& one : {self, other, stranger})
                for (std::uint16_t offset = 0; offset < transport::Ports; ++offset) socket.Send(protocol::Encode(one), {0x7F000001U, static_cast<std::uint16_t>(port + offset)});
            std::this_thread::sleep_for(100ms);
        }
    });
    {
        ComputerWatch watch;
        ComputersSeen seen;
        Await([&] {
            seen = watch.Look(100ms);
            return StateOf(seen, "PC-Ancien") != ComputerState::Offline && StateOf(seen, "PC-Windows") != ComputerState::Offline
                && StateOf(seen, "PC-Voisin") != ComputerState::Offline;
        });
        Check(StateOf(seen, "PC-Ancien") == ComputerState::OtherVersion, "another version is told");
        Check(StateOf(seen, "PC-Windows") == ComputerState::OtherVariant, "another system is told");
        Check(StateOf(seen, "PC-Voisin") == ComputerState::NotAdded, "a computer that was not added is shown");
        Check(std::all_of(seen.computers.begin(), seen.computers.end(), [](WatchedComputer const& computer) { return !computer.advice.empty(); }), "with what to do");
        NetworkComputers computers;
        bool helped = false;
        Check(Await([&] {
            std::vector<std::string> notes;
            helped = helped || !computers.Gather(100ms, notes).empty();
            return Has(notes, "PC-Ancien does not help. It has PPOStudio 0.1.0") && Has(notes, "PC-Windows does not help. It runs windows-x86");
        }), "the job says why");
        Check(!helped, "none of them helps");
        std::vector<std::string> notes;
        Check(Timed([&] { computers.Gather(20s, notes); }) < 10s, "a computer that says it cannot help is not waited for");
    }
    stop = true;
    announcer.join();
    {
        std::vector<std::string> notes;
        auto const waited = Timed([&] { NetworkComputers().Gather(10s, notes); });
        Check(Has(notes, "PC-Ancien does not help. Start ppokit-worker there"), "a computer that is switched off is told");
        Check(waited > 2s && waited < 10s, "after the time of two announcements at least, and not of the whole patience");
    }
    paired.Remove("pc-ancien");
    paired.Remove("PC-Windows");
}

/** @brief A computer whose first word is that it still helps the command that just ended: its next one counts. */
void FormerCommand(std::uint16_t port)
{
    PairedComputers paired;
    transport::DatagramSocket socket(0, true);
    protocol::Announcement self;
    self.version = host::Version();
    self.variant = host::Variant();
    self.name = "PC-Libre";
    self.worker[0] = 4;
    self.busy = true;
    PairedComputer known;
    known.code = "K7QM4TXB9RWD2HPC";
    known.ticket = std::string(64, '0');
    known.id = protocol::Hex(self.worker);
    known.name = self.name;
    paired.Put(known);

    NetworkComputers computers;
    std::atomic<bool> offered{false};
    std::thread announcer([&] {
        for (int second = 0; second < 3; ++second)
        {
            for (std::uint16_t offset = 0; offset < transport::Ports; ++offset) socket.Send(protocol::Encode(self), {0x7F000001U, static_cast<std::uint16_t>(port + offset)});
            self.busy = false;
            auto const heard = socket.Receive(1s);
            if (heard && protocol::DecodeOffer(heard->datagram.data(), heard->datagram.size())) offered = true;
        }
    });
    std::vector<std::string> notes;
    computers.Gather(3s, notes);
    announcer.join();
    Check(offered, "a computer that is free a second later is asked to help");
    paired.Remove("PC-Libre");
}

/** @brief Someone who tries codes on a main program, as fast as it can. */
void CodesTriedInALoop(std::uint16_t port)
{
    std::atomic<int> heard{0};
    coordinator::HubSettings settings;
    settings.network = {port, true};
    settings.codeFor = [&](protocol::Announcement const&) {
        ++heard;
        return protection::PairingCode::Parse("K7QM4TXB9RWD2HPC");
    };
    settings.offers = settings.takes = [](protocol::Announcement const&) { return true; };
    coordinator::Hub hub(std::move(settings));
    for (int attempt = 0; attempt < 40; ++attempt)
    {
        try
        {
            transport::Call(transport::Connect({0x7F000001U, hub.Port()}, 2s), {{}, protection::SodiumProtection().NewCode()}, protection::SodiumProtection(), {});
            Check(false, "a wrong code opens nothing");
        }
        catch (std::exception const&) {}
    }
    Check(heard <= 8, "after a few wrong codes, an address is no longer heard (" + std::to_string(heard) + ")");
    Check(!hub.Next(0ms), "nobody came in");
}

/** @brief Whether the other end still holds `stream`, which has nothing to read. */
bool IsOpen(std::unique_ptr<transport::ByteStream> const& stream)
{
    std::uint8_t byte = 0;
    try
    {
        stream->Read(&byte, 1, 0ms);
        return true;
    }
    catch (transport::StreamClosed const&)
    {
        return false;
    }
}

/** @brief Someone who connects many times and says nothing: the places are left for the others. */
void SilentConnections(std::uint16_t port)
{
    coordinator::HubSettings settings;
    settings.network = {port, true};
    settings.codeFor = [](protocol::Announcement const&) { return std::nullopt; };
    settings.offers = settings.takes = [](protocol::Announcement const&) { return true; };
    settings.channel.handshake = 3s;
    coordinator::Hub hub(std::move(settings));
    std::vector<std::unique_ptr<transport::ByteStream>> silent;
    for (std::size_t count = 0; count < coordinator::Hub::MaximumPending; ++count) silent.push_back(transport::Connect({0x7F000001U, hub.Port()}, 2s));
    // They are taken in order: once the last one is closed, the fate of each is known.
    Await([&] { return !IsOpen(silent.back()); });
    auto const open = static_cast<std::size_t>(std::count_if(silent.begin(), silent.end(), IsOpen));
    Check(open == coordinator::Hub::MaximumPendingFromOne, "an address does not take every place (" + std::to_string(open) + ")");
}

/** @brief What a hub that is going away must not wait for. */
constexpr std::chrono::seconds LongHandshake{30};
/** @brief Far above what a loaded computer needs to end a few threads, far below LongHandshake. */
constexpr std::chrono::seconds ShortStop{3};

coordinator::HubSettings PatientHub(std::uint16_t port)
{
    coordinator::HubSettings settings;
    settings.network = {port, true};
    settings.codeFor = [](protocol::Announcement const&) { return protection::PairingCode::Parse("K7QM4TXB9RWD2HPC"); };
    settings.offers = settings.takes = [](protocol::Announcement const&) { return true; };
    settings.channel.handshake = LongHandshake;
    return settings;
}

/** @brief The hub goes away at once, whoever is being greeted and however far the greeting went. */
void HubStopsDuringGreetings(std::uint16_t port)
{
    Bytes const greeting = protocol::Encode(protocol::WorkerGreeting{});
    Bytes framed = protocol::WireWriter().Number(static_cast<std::uint32_t>(greeting.size())).Take();
    framed.insert(framed.end(), greeting.begin(), greeting.end());
    struct Peer final
    {
        char const* name;
        /** @brief The bytes it says before it stops. */
        std::size_t said;
    };
    for (Peer const& peer : {Peer{"says nothing", 0}, Peer{"stops in the middle of a word", framed.size() / 2}, Peer{"stops halfway", framed.size()}})
    {
        auto hub = std::make_unique<coordinator::Hub>(PatientHub(port));
        std::vector<std::unique_ptr<transport::ByteStream>> streams;
        for (std::size_t count = 0; count < coordinator::Hub::MaximumPendingFromOne; ++count)
        {
            streams.push_back(transport::Connect({0x7F000001U, hub->Port()}, 2s));
            if (peer.said > 0) streams.back()->Write(framed.data(), peer.said, 2s);
        }
        // They are taken in order: once one too many is closed, those before it are being greeted.
        auto const last = transport::Connect({0x7F000001U, hub->Port()}, 2s);
        Check(Await([&] { return !IsOpen(last); }), "one connection too many is closed");
        if (peer.said == framed.size())
            for (auto const& stream : streams)
            {
                std::uint8_t byte = 0;
                Check(stream->Read(&byte, 1, 20s) == 1, "the hub answers, and waits for a proof");
            }
        auto const waited = Timed([&] { hub.reset(); });
        Check(waited < ShortStop, std::string("a computer that ") + peer.name + " does not hold the hub ("
            + std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(waited).count()) + " ms)");
    }
}

/** @brief The hub goes away at any moment of its greetings; a channel it gave before stays open. */
void HubStopsAtAnyMoment(std::uint16_t port)
{
    transport::Caller const caller{{}, protection::PairingCode::Parse("K7QM4TXB9RWD2HPC")};
    for (int turn = 0; turn < 8; ++turn)
    {
        auto hub = std::make_unique<coordinator::Hub>(PatientHub(port));
        std::uint16_t const offered = hub->Port();
        auto const call = [&] { return transport::Call(transport::Connect({0x7F000001U, offered}, 2s), caller, protection::SodiumProtection(), {}).channel; };
        auto const mine = call();
        auto arrival = hub->Next(20s);
        Check(arrival.has_value(), "a worker comes in");
        if (!arrival) return;
        std::atomic<bool> stop{false};
        std::vector<std::thread> callers;
        for (int count = 0; count < 3; ++count)
            callers.emplace_back([&] {
                while (!stop)
                {
                    try
                    {
                        call();
                    }
                    catch (std::exception const&) {}
                }
            });
        std::this_thread::sleep_for(std::chrono::milliseconds(2 * turn));
        auto const waited = Timed([&] { hub.reset(); });
        stop = true;
        for (std::thread& thread : callers) thread.join();
        Check(waited < ShortStop, "the hub goes away at once");
        mine->Send({1, 2, 3});
        auto const received = arrival->channel->Receive(20s);
        Check(received && *received == Bytes({1, 2, 3}), "the channel it gave stays open");
    }
}

/**
 * @brief Someone without the code who answers the announcements of a worker, to make it call where it is told and to take
 * its time: it hears the tag, as everybody does.
 */
void OffersOfAStranger(std::uint16_t port, fs::path const& worker, fs::path const& folder)
{
    transport::DatagramSocket ear(port, true);
    std::uint16_t const other = static_cast<std::uint16_t>(port - 10000);
    transport::StreamListener elsewhere(other, true);
    transport::StreamListener among(static_cast<std::uint16_t>(port + 1), true);
    Worker called(worker, folder / "called", "PC-Appele");
    int outside = 0;
    int inside = 0;
    auto const end = std::chrono::steady_clock::now() + 3s;
    std::optional<transport::DatagramSocket::Received> heard;
    std::uint8_t program = 0;
    while (std::chrono::steady_clock::now() < end)
    {
        if (auto next = ear.Receive(0ms)) heard = std::move(next);
        if (!heard) continue;
        protocol::Offer offer;
        offer.tag = protocol::DecodeAnnouncement(heard->datagram.data(), heard->datagram.size())->tag;
        offer.program[0] = ++program;
        for (std::uint16_t const to : {other, static_cast<std::uint16_t>(port + 1)})
        {
            offer.port = to;
            ear.Send(protocol::Encode(offer), heard->from);
        }
        // Closed at once: the worker is free to call again.
        while (elsewhere.Accept(0ms)) ++outside;
        while (among.Accept(0ms)) ++inside;
    }
    Check(outside == 0, "a worker calls no other port than those of PPOStudio (" + std::to_string(outside) + " times)");
    Check(inside > 0 && inside < 150, "and only so often in a second (" + std::to_string(inside) + " times in 3 s)");
}

void ComputersOfANetwork(fs::path const& self, fs::path const& worker, fs::path const& folder)
{
    fs::path const project = folder / "packed";
    Write(project / "game/project.json", "{}");
    Worker first(worker, folder / "salon", "PC-Salon");
    Worker second(worker, folder / "bureau", "PC-Bureau");
    PairedComputers paired;

    ChildProcess twin(worker, {"--no-window", "--config", (folder / "salon").u8string()}, fs::path(), ChildProcess::Streams::Console);
    Check(Await([&] { return twin.ExitCode().has_value(); }) && twin.ExitCode() == 1, "a worker runs once");

    CheckRefused([&] { AddComputer(paired, "K7QM-4TXB-9RWD-2HPC", "", 4s); }, "has this code", "a wrong code");
    CheckRefused<std::invalid_argument>([&] { AddComputer(paired, "K7QM", "", 4s); }, "", "half a code");
    std::string const typed = first.Code();
    PairedComputer const salon = AddComputer(paired, typed.substr(0, 4) + " " + typed.substr(4, 6) + "-" + typed.substr(10), "", 20s);
    Check(salon.name == "PC-Salon", "the code finds its computer");
    AddComputer(paired, second.Code(), "Le bureau", 20s);
    {
        ComputerWatch watch;
        Check(Await([&] {
            auto const seen = watch.Look(200ms);
            return StateOf(seen, "PC-Salon") == ComputerState::Ready && StateOf(seen, "Le bureau") == ComputerState::Ready;
        }), "both are there");
        ComputerMeasure const measure = MeasureComputer(paired, "pc-salon", 20s);
        Check(measure.latency > 0us && measure.sendMebibytesPerSecond > 1.0 && measure.receiveMebibytesPerSecond > 1.0, "a connection is measured");

        NetworkComputers computers;
        std::vector<std::string> notes;
        auto gathered = computers.Gather(20s, notes);
        Check(gathered.size() == 2 && notes.empty(), "two computers help");
        if (gathered.size() != 2) return;
        auto const programs = [&] {
            std::vector<std::unique_ptr<RemoteProgram>> started;
            for (auto const& computer : gathered) started.push_back(computer->Start(computer->Offer(project, "game", "Game"), "serve-episodes", {}));
            return started;
        }();
        for (int turn = 0; turn < 50; ++turn)
            for (auto const& program : programs) program->Send(Bytes(1000, static_cast<std::uint8_t>(turn)));
        bool right = true;
        for (int turn = 0; turn < 50; ++turn)
            for (auto const& program : programs)
            {
                auto const answer = program->Receive(20s);
                right = right && answer && *answer == Bytes(1000, static_cast<std::uint8_t>(turn));
            }
        Check(right, "both work at the same time");
        Check(gathered[0]->Traffic().sentBytes > 50000 && gathered[0]->Traffic().receivedBytes > 50000, "the traffic is counted");
        Check(Await([&] { return StateOf(watch.Look(200ms), "PC-Salon") == ComputerState::Busy; }), "Studio sees that it works");
        {
            NetworkComputers others;
            bool helped = false;
            Check(Await([&] {
                notes.clear();
                helped = helped || !others.Gather(1500ms, notes).empty();
                return Has(notes, "already helps");
            }) && !helped, "another main program is told that it is busy");
            Check(Timed([&] { others.Gather(20s, notes); }) < 10s, "and does not wait for the end of the other work");
            notes.clear();
        }

        int const orphan = std::stoi(Ask(*programs[0], "process"));
        first.Kill();
        CheckRefused<ComputerLost>([&] { programs[0]->Receive(20s); }, "PC-Salon", "a worker that is killed is lost at once");
        Check(Await([&] { return Dead(orphan); }, 5s), "its program dies with it");
        Check(Ask(*programs[1], "hello") == "hello", "the other one goes on");
        auto const kept = gathered[1];
        first.Start();
        gathered = computers.Gather(20s, notes);
        Check(gathered.size() == 2 && notes.empty() && gathered[1] == kept, "it comes back, and the other one did not move");
        Check(!gathered.empty() && Ask(*gathered[0]->Start(gathered[0]->Offer(project, "game", "Game"), "serve-trial", {}), "again") == "again", "it works again");
        paired.Change("PC-Salon", [](PairedComputer& computer) { computer.enabled = false; });
        Check(computers.Gather(1s, notes).size() == 1 && notes.empty(), "a disabled computer is left alone");
        paired.Change("PC-Salon", [](PairedComputer& computer) { computer.enabled = true; });
    }

    fs::path const report = folder / "processes";
    auto main = std::make_unique<ChildProcess>(self, std::vector<std::string>{"main", project.u8string(), report.u8string()}, fs::path(), ChildProcess::Streams::Console);
    Check(Await([&] { return fs::exists(report); }, 30s), "a main program works");
    std::ifstream lines(report);
    std::vector<int> const processes{std::istream_iterator<int>(lines), std::istream_iterator<int>()};
    Check(processes.size() == 2, "with both computers");
    main.reset();
    Check(Await([&] { return std::all_of(processes.begin(), processes.end(), Dead); }, 5s), "it is killed: no program is left on the others");
    std::vector<std::string> notes;
    Check(NetworkComputers().Gather(20s, notes).size() == 2, "they are free for the next one");
    {
        NetworkComputers one;
        NetworkComputers other;
        std::vector<std::string> said;
        std::size_t shared = 0;
        auto const waited = Timed([&] {
            auto elsewhere = std::async(std::launch::async, [&] { return other.Gather(20s, said).size(); });
            shared = one.Gather(20s, notes).size();
            shared += elsewhere.get();
        });
        Check(shared == 2 && waited < 10s, "two commands at once share them, and none waits for the other");
        said.insert(said.end(), notes.begin(), notes.end());
        Check(said.size() == 2 && Has({said[0]}, " does not help. It already helps another main program.") && Has({said[1]}, " does not help. It already helps another main program."),
            "each says why it has one only");
    }

    std::string const former = second.Code();
    second.Kill();
    second.Start({"--new-code"});
    Check(Await([&] { return second.Code() != former; }), "another code is drawn");
    Check(Await([&] { return StateOf(ComputerWatch().Look(1500ms), "Le bureau") == ComputerState::CodeChanged; }), "Studio sees that the code changed");
    Check(AddComputer(paired, second.Code(), "", 20s).name == "Le bureau" && paired.List().size() == 2, "it is added again, not twice");
}

#if !defined(_WIN32)
/** @brief A worker that is frozen, as one asleep or unplugged: nothing closes the connection. */
void FrozenWorker(fs::path const& worker, fs::path const& folder)
{
    fs::path const project = folder / "packed";
    Write(project / "game/project.json", "{}");
    // Started by hand: its process is to be known.
    std::string const home = (folder / "gele").u8string();
    pid_t const process = ::fork();
    if (process == 0)
    {
        ::execl(worker.c_str(), worker.c_str(), "--no-window", "--allow-project", "always", "--config", home.c_str(), "--name", "PC-Gele", static_cast<char*>(nullptr));
        ::_exit(127);
    }
    struct Killed final
    {
        pid_t process;
        bool left = false;
        ~Killed()
        {
            if (!left) ::kill(process, SIGKILL);
        }
    } killed{process};
    std::string code;
    Await([&] {
        std::string const text = Read(fs::path(home) / "worker.json");
        std::size_t const at = text.find("\"code\": \"");
        if (at != std::string::npos) code = text.substr(at + 9, 16);
        return !code.empty();
    });
    PairedComputers paired;
    AddComputer(paired, code, "", 20s);
    NetworkComputers computers;
    std::vector<std::string> notes;
    auto const gathered = computers.Gather(20s, notes);
    Check(gathered.size() == 1, "a computer helps");
    if (gathered.size() == 1)
    {
        auto const program = gathered[0]->Start(gathered[0]->Offer(project, "game", "Game"), "serve-episodes", {});
        Check(Ask(*program, "hello") == "hello", "it works");
        ::kill(process, SIGSTOP);
        auto const frozen = std::chrono::steady_clock::now();
        CheckRefused<ComputerLost>([&] { program->Receive(60s); }, "", "a frozen computer is lost");
        auto const waited = std::chrono::steady_clock::now() - frozen;
        Check(waited > 10s && waited < 20s, "after about 15 seconds");
        ::kill(process, SIGCONT);
        notes.clear();
        Check(computers.Gather(20s, notes).size() == 1, "once awake, it helps again");
    }
    ::kill(process, SIGTERM);
    int status = 0;
    killed.left = ::waitpid(process, &status, 0) == process;
    Check(WIFEXITED(status) && WEXITSTATUS(status) == 0, "a worker that is asked to stop stops");
}
#endif

} // namespace

int main(int argc, char** argv)
{
    std::string const mode = argc > 1 ? argv[1] : "";
    if (mode == "main" && argc == 4) return PlayMain(fs::u8path(argv[2]), fs::u8path(argv[3]));
    if (argc != 3) return EXIT_FAILURE;
    fs::path const worker = fs::absolute(fs::u8path(argv[2]));
    // CTest runs several tests at the same time: each draws among ports of its own (the others: tests/loopback_computers.py).
    std::uint32_t const first = mode == "frozen" ? 22000 : 20000;
    std::uint16_t const port = static_cast<std::uint16_t>(first + 4 * (std::random_device{}() % 500));
    Set("PPOKIT_COMPUTERS_LOOPBACK", std::to_string(port));
    TemporaryFolder folder;
    Set("PPOKIT_COMPUTERS_DIR", (folder.Path() / "computers").u8string());
    try
    {
        if (mode == "network")
        {
            OtherPrograms(port);
            FormerCommand(port);
            CodesTriedInALoop(port);
            SilentConnections(port);
            HubStopsDuringGreetings(port);
            HubStopsAtAnyMoment(port);
            OffersOfAStranger(port, worker, folder.Path());
            ComputersOfANetwork(fs::absolute(fs::u8path(argv[0])), worker, folder.Path());
        }
#if !defined(_WIN32)
        else if (mode == "frozen") FrozenWorker(worker, folder.Path());
#endif
        else return EXIT_FAILURE;
    }
    catch (std::exception const& error)
    {
        Check(false, std::string("the test goes to its end: ") + error.what());
    }
    return Report(mode.c_str());
}
