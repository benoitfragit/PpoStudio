// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/local/local_computers.cpp
 * @brief Both ends in this program: a thread for each worker, bytes in memory between them.
 */
#include "ppokit/distributed/local_computers.hpp"

#include "coordinator/meeting.hpp"
#include "coordinator/remote_computer.hpp"
#include "host/this_computer.hpp"
#include "ppokit/schema/program_folder.hpp"
#include "worker/session.hpp"

#include <thread>

namespace ppokit::distributed {
namespace {

/** @brief One worker, and its end of the connection. */
struct Played final
{
    worker::Notebook notebook;
    worker::Desk desk{worker::Permission::Always};
    worker::ProjectStore store;
    worker::Workshop workshop;
    std::shared_ptr<coordinator::ConnectedComputer> computer;
    std::thread thread;

    Played(std::filesystem::path const& folder, std::filesystem::path const& program)
        : notebook(folder), store(folder / "projects"), workshop{notebook, desk, store, program} {}
    ~Played() { Leave(); }
    Played(Played const&) = delete;
    Played& operator=(Played const&) = delete;

    /** @brief The computer may still be held by who asked for it: its connection ends all the same. */
    void Leave()
    {
        if (computer) computer->Disconnect("this computer was unplugged");
        computer.reset();
        if (thread.joinable()) thread.join();
    }

    void Join(protocol::Identity const& main, ProgressListener const& listener)
    {
        Leave();
        auto [here, there] = transport::MemoryStreams();
        protocol::Announcement self;
        self.worker = notebook.Id();
        self.name = notebook.Name();
        thread = std::thread([this, self, stream = std::move(there)]() mutable {
            try
            {
                auto const reached = transport::Call(std::move(stream), {self, notebook.Code()}, protection::SodiumProtection(), {});
                worker::Serve(*reached.channel, reached.peer, workshop);
            }
            catch (std::exception const&)
            {
                // The other end says why.
            }
        });
        coordinator::Hub::Arrival arrival;
        auto reached = transport::Answer(std::move(here), main, [this](protocol::Announcement const&) { return notebook.Code(); }, {}, protection::SodiumProtection(), {});
        arrival.channel = std::move(reached.channel);
        arrival.self = std::move(reached.peer);
        auto const answer = coordinator::Introduce(arrival, protocol::Purpose::Work, {});
        if (auto const* const refusal = std::get_if<protocol::Refusal>(&answer)) throw ComputerRefused(refusal->text);
        protocol::Welcome const& welcome = std::get<protocol::Welcome>(answer);
        computer = coordinator::MakeRemoteComputer(std::move(arrival.channel), welcome.self, welcome.self.name, welcome.self.threads, listener);
    }
};

} // namespace

struct LocalComputers::State final
{
    Settings settings;
    protocol::Identity main = protection::SodiumProtection().Random<16>();
    std::vector<std::unique_ptr<Played>> played;
};

LocalComputers::LocalComputers(Settings settings) : state_(std::make_unique<State>())
{
    if (settings.program.empty()) settings.program = schema::ProgramFolder() / std::filesystem::u8path(host::ProgramFile("ppokit-run"));
    for (std::size_t index = 0; index < settings.count; ++index)
    {
        std::string const name = "Computer " + std::to_string(index + 1);
        auto played = std::make_unique<Played>(settings.folder / std::filesystem::u8path(name), settings.program);
        played->notebook.SetName(name);
        played->notebook.SetThreads(settings.threads);
        state_->played.push_back(std::move(played));
    }
    state_->settings = std::move(settings);
}

LocalComputers::~LocalComputers() = default;

std::vector<std::shared_ptr<Computer>> LocalComputers::Gather(std::chrono::milliseconds, std::vector<std::string>& notes)
{
    std::vector<std::shared_ptr<Computer>> computers;
    for (std::unique_ptr<Played> const& played : state_->played)
    {
        try
        {
            if (!played->computer || !played->computer->Connected()) played->Join(state_->main, state_->settings.listener);
            computers.push_back(played->computer);
        }
        catch (std::exception const& error)
        {
            notes.push_back(played->notebook.Name() + " does not help. " + error.what());
        }
    }
    return computers;
}

void LocalComputers::Lose(std::size_t index) { state_->played.at(index)->Leave(); }

} // namespace ppokit::distributed
