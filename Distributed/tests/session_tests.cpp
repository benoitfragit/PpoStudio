// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/tests/session_tests.cpp
 * @brief A main program and the workers, with real programs, and no network: LocalComputers, then a conversation by hand.
 */
#include "check.hpp"

#include "coordinator/remote_computer.hpp"
#include "host/this_computer.hpp"
#include "ppokit/distributed/local_computers.hpp"
#include "worker/session.hpp"

#include <chrono>
#include <fstream>
#include <iterator>
#include <thread>

#if !defined(_WIN32)
#include <cerrno>
#include <csignal>
#endif

using namespace ppokit::distributed;
using namespace ppokit::distributed::test;
using namespace std::chrono_literals;
namespace fs = std::filesystem;

namespace {

fs::path program;

void Write(fs::path const& file, std::string const& text)
{
    fs::create_directories(file.parent_path());
    std::ofstream(file, std::ios::binary) << text;
}

Bytes Said(std::string const& text) { return {text.begin(), text.end()}; }

std::string Ask(RemoteProgram& started, std::string const& text)
{
    started.Send(Said(text));
    auto const answer = started.Receive(20s);
    return answer ? std::string(answer->begin(), answer->end()) : "(nothing)";
}

void ProgramsOfAComputer()
{
    TemporaryFolder folder;
    fs::path const project = folder.Path() / "packed";
    Write(project / "game/project.json", "{\"a\": 1}");
    LocalComputers::Settings settings;
    settings.folder = folder.Path() / "computers";
    settings.program = program;
    LocalComputers computers(settings);
    std::vector<std::string> notes;
    auto const gathered = computers.Gather(0ms, notes);
    Check(gathered.size() == 2 && notes.empty() && gathered[0]->Description().id != gathered[1]->Description().id, "two computers help");
    if (gathered.size() != 2) return;
    Check(gathered[0]->Description().variant == host::Variant() && gathered[0]->Threads() == 1, "a computer says what it is");

    std::string const key = gathered[0]->Offer(project, "game", "Game");
    Check(gathered[0]->Offer(project, "game", "Game") == key, "offering it again changes nothing");
    auto started = gathered[0]->Start(key, "serve-episodes", {"--suite", "a b\"c"});
    std::string const arguments = Ask(*started, "arguments");
    Check(arguments.find("serve-episodes|--project|") == 0 && arguments.find("|--threads|1|--suite|a b\"c") != std::string::npos, "the worker writes the project and the threads: " + arguments);
    Check(Ask(*started, "read project.json") == "{\"a\": 1}", "the program reads the project");
    Check(Ask(*started, "folder").find("Computer 1") != std::string::npos, "it works in the folder of the worker");
    Check(Ask(*started, "print") == "printed", "what it prints is not a message");
    started->Send({});
    auto const empty = started->Receive(20s);
    Check(empty && empty->empty(), "a message may be empty");
    Bytes big(70U << 20U);
    for (std::size_t index = 0; index < big.size(); index += 4096) big[index] = static_cast<std::uint8_t>(index >> 12U);
    started->Send(big);
    auto const back = started->Receive(60s);
    Check(back && *back == big, "a long message goes and comes back");
    started->Send(Said("many 1000"));
    bool ordered = true;
    for (int number = 0; number < 1000 && ordered; ++number)
    {
        auto const next = started->Receive(20s);
        ordered = next && std::string(next->begin(), next->end()) == std::to_string(number);
    }
    Check(ordered, "messages come in order");
    Check(!started->Receive(50ms), "nothing comes when nothing is said");

    auto const other = gathered[0]->Start(key, "serve-trial", {});
    CheckRefused<ComputerLost>([&] { started->Send(Said("x")); }, "stopped", "starting a program ends the former one");
    Check(Ask(*other, "arguments").find("serve-trial") == 0, "the next one works");
    other->Send(Said("exit 3"));
    CheckRefused<ComputerLost>([&] { other->Receive(20s); }, "a last word before 3", "a program that fails leaves its last lines");
    auto const third = gathered[0]->Start(key, "serve-trial", {});
    third->Send(Said("size 5"));
    third->Send(Said("exit 0"));
    auto const before = third->Receive(20s);
    Check(before && before->size() == 5, "what a program said before its end arrives");
    CheckRefused<ComputerLost>([&] { third->Receive(20s); }, "its program ended", "then its end");

    CheckRefused<ComputerRefused>([&] { gathered[0]->Start(key, "train", {}); }, "does not start 'train'", "another command");
    CheckRefused<ComputerRefused>([&] { gathered[0]->Start("0", "serve-trial", {}); }, "does not hold", "a project that is not there");
    CheckRefused<ComputerRefused>([&] { gathered[0]->Start(key, "serve-trial", {"--project=/"}); }, "chooses the project", "another project in the arguments");
    CheckRefused<ComputerRefused>([&] { gathered[1]->Start(key, "serve-trial", {}); }, "does not hold", "a project that only the other one holds");
#if !defined(_WIN32)
    // Windows does not even make this file.
    Write(project / "game/aux.json", "");
    CheckRefused<protocol::ManifestRefused>([&] { gathered[1]->Offer(project, "game", "Game"); }, "aux", "a project that Windows cannot hold is not sent");
    fs::remove(project / "game/aux.json");
#endif

    std::string const second = gathered[1]->Offer(project, "game", "Game");
    auto const lost = gathered[1]->Start(second, "serve-collection", {});
    int const process = std::stoi(Ask(*lost, "process"));
    computers.Lose(1);
    CheckRefused<ComputerLost>([&] { lost->Receive(20s); }, "unplugged", "a computer that is lost");
#if !defined(_WIN32)
    // Killed at once, it is reaped a moment later (ChildProcess): under ThreadSanitizer, not always before this line.
    Check(Await([&] { return ::kill(process, 0) != 0 && errno == ESRCH; }), "its program is dead");
#else
    static_cast<void>(process);
#endif
    auto const again = computers.Gather(0ms, notes);
    Check(again.size() == 2 && again[0] == gathered[0] && again[1] != gathered[1], "it comes back, and the other one did not move");
    Check(Ask(*again[1]->Start(again[1]->Offer(project, "game", "Game"), "serve-trial", {}), "hello") == "hello", "it works again");
}

/** @brief A worker on a thread, whose user is asked, and the bare channel of its main program. */
class Conversation final
{
public:
    Conversation(fs::path const& folder, worker::Permission permission) : notebook(folder), desk(permission), store(folder / "projects"), workshop{notebook, desk, store, program} {}
    ~Conversation() { Leave(); }

    transport::Channel& Meet(protocol::Purpose purpose, std::string const& name = "PC-Bureau")
    {
        Leave();
        auto [here, there] = transport::MemoryStreams();
        protocol::Announcement self;
        self.worker = notebook.Id();
        thread = std::thread([this, self, stream = std::move(there)]() mutable {
            auto const reached = transport::Call(std::move(stream), {self, notebook.Code()}, protection::SodiumProtection(), {});
            worker::Serve(*reached.channel, reached.peer, workshop);
        });
        channel = transport::Answer(std::move(here), {}, [this](protocol::Announcement const&) { return notebook.Code(); }, {}, protection::SodiumProtection(), {}).channel;
        protocol::Introduction introduction;
        introduction.purpose = purpose;
        introduction.ticket = ticket;
        introduction.name = name;
        channel->Send(protocol::Encode(introduction));
        auto const answer = channel->Receive(20s);
        if (answer && protocol::KindOf(*answer) == protocol::MessageKind::Welcome) ticket = protocol::DecodeWelcome(*answer).ticket;
        else refusal = answer ? protocol::DecodeRefusal(*answer).text : "nothing";
        return *channel;
    }
    void Leave()
    {
        channel.reset();
        if (thread.joinable()) thread.join();
    }

    worker::Notebook notebook;
    worker::Desk desk;
    worker::ProjectStore store;
    worker::Workshop workshop;
    std::unique_ptr<transport::Channel> channel;
    protocol::Ticket ticket{};
    std::string refusal;
    std::thread thread;
};

/** @brief Offers a project of one file; the user, asked, does `decision`. @return Ready, or the refusal; how many questions. */
std::pair<std::string, int> Offer(Conversation& worker, std::string const& name, std::string const& code, std::optional<worker::Decision> decision)
{
    protocol::Project project;
    project.name = name;
    protocol::ManifestFile file;
    file.path = "game.py";
    file.size = code.size();
    protocol::FromHex(ppokit::artifacts::Sha256Hex(code), file.digest);
    project.manifest.files = {file};
    worker.channel->Send(protocol::Encode(project));
    int questions = 0;
    // The question comes after the message that announces it, or never: a refusal that is remembered comes instead.
    std::optional<worker::Decision> unsaid;
    auto const end = std::chrono::steady_clock::now() + 20s;
    for (;;)
    {
        auto const question = worker.desk.Now().question;
        if (unsaid && question)
        {
            worker.desk.Answer(question->number, *unsaid);
            unsaid.reset();
        }
        auto const message = worker.channel->Receive(unsaid ? 2ms : 20s);
        if (!message && unsaid && std::chrono::steady_clock::now() < end) continue;
        if (!message) return {"nothing", questions};
        switch (protocol::KindOf(*message))
        {
        case protocol::MessageKind::Asking:
            ++questions;
            unsaid = decision;
            break;
        case protocol::MessageKind::Missing:
            worker.channel->Send(protocol::Encode(protocol::FilePart{0, 0, reinterpret_cast<std::uint8_t const*>(code.data()), code.size()}));
            break;
        case protocol::MessageKind::Ready: return {"ready", questions};
        default: return {protocol::DecodeRefusal(*message).text, questions};
        }
    }
}

/** @brief Whether a file somewhere in `folder` holds exactly `text`. */
bool Holds(fs::path const& folder, std::string const& text)
{
    for (fs::directory_entry const& entry : fs::recursive_directory_iterator(folder))
    {
        if (!entry.is_regular_file()) continue;
        std::ifstream stream(entry.path(), std::ios::binary);
        if (std::string{std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()} == text) return true;
    }
    return false;
}

void PermissionsOfTheUser()
{
    using worker::Decision;
    TemporaryFolder folder;
    Conversation asked(folder.Path() / "asked", worker::Permission::Ask);
    asked.Meet(protocol::Purpose::Work);
    using Outcome = std::pair<std::string, int>;
    Check(Offer(asked, "Game", "print(1)", Decision::Allow) == Outcome("ready", 1), "the user is asked before a project runs");
    Check(Offer(asked, "Game", "print(1)", Decision::Refuse) == Outcome("ready", 0), "and not again");
    asked.Meet(protocol::Purpose::Work);
    Check(Offer(asked, "Game", "print(1)", Decision::Refuse) == Outcome("ready", 0), "nor at the next connection");
    Check(Offer(asked, "Game", "print(2)", Decision::Allow) == Outcome("ready", 1), "other programs are another question");
    Check(Offer(asked, "Game", "print(3)", Decision::AllowAlways) == Outcome("ready", 1), "each time");
    Check(Offer(asked, "Game", "print(4)", Decision::Refuse) == Outcome("ready", 0), "until the user says always");
    auto const refused = Offer(asked, "Other", "print(1)", Decision::Refuse);
    Check(refused.first.find("did not allow 'Other'") != std::string::npos && refused.second == 1, "always is for one project");
    Check(Offer(asked, "Other", "print(1)", Decision::Allow).first.find("did not allow") != std::string::npos, "no is remembered for a while");
    Check(Offer(asked, "Changing", "print(5)", Decision::Allow) == Outcome("ready", 1), "a project is allowed");
    Check(Offer(asked, "Changing", "print(6)", Decision::Refuse).first.find("did not allow") != std::string::npos, "its next programs are not");
    Check(!Holds(folder.Path() / "asked/projects", "print(6)") && Holds(folder.Path() / "asked/projects", "print(5)"),
        "what the user refused does not stay, where another version could name it");
    fs::path const kept = folder.Path() / "other/projects";
    Conversation other(folder.Path() / "other", worker::Permission::Ask);
    other.Meet(protocol::Purpose::Work);
    Check(Offer(other, "Game", "print(5)", Decision::Allow) == Outcome("ready", 1), "a project is allowed");
    std::thread user([&] {
        Check(Await([&] { return other.desk.Now().question.has_value(); }), "the user is asked about the next programs");
        auto const waiting = std::any_of(fs::directory_iterator(kept), fs::directory_iterator(), [](fs::directory_entry const& entry) {
            return entry.path().extension() != ".new" && Holds(entry.path(), "print(6)");
        });
        Check(!waiting, "until the answer, they have no place in the store: this worker may be killed here");
        other.desk.Answer(other.desk.Now().question->number, Decision::Refuse);
    });
    Offer(other, "Game", "print(6)", {});
    user.join();
    protocol::Ticket const own = asked.ticket;
    asked.ticket = {};
    asked.Meet(protocol::Purpose::Work, "Someone else");
    Check(asked.ticket != own && Offer(asked, "Game", "print(4)", Decision::Allow).second == 1, "a computer that takes the identity of another is asked about");

    Conversation nobody(folder.Path() / "nobody", worker::Permission::Nobody);
    nobody.Meet(protocol::Purpose::Work);
    Check(Offer(nobody, "Game", "print(1)", {}).first.find("nobody can be asked") == 0, "without a user, nothing is allowed");
    Conversation always(folder.Path() / "always", worker::Permission::Always);
    always.Meet(protocol::Purpose::Work);
    Check(Offer(always, "Game", "print(1)", {}) == Outcome("ready", 0), "--allow-project always asks nothing");

    Conversation leaving(folder.Path() / "leaving", worker::Permission::Ask);
    leaving.Meet(protocol::Purpose::Work);
    protocol::Project project;
    project.name = "Game";
    project.manifest.files.resize(1);
    project.manifest.files[0].path = "a.py";
    leaving.channel->Send(protocol::Encode(project));
    Check(Await([&] { return leaving.desk.Now().question.has_value(); }), "a question waits");
    leaving.Leave();
    Check(!leaving.desk.Now().question && !leaving.desk.Now().busy, "it goes with the main computer");
}

void WhatIsRefused()
{
    TemporaryFolder folder;
    Conversation worker(folder.Path() / "worker", worker::Permission::Always);

    worker.Meet(protocol::Purpose::Visit).Send(protocol::Encode(protocol::Start{1, "0", "serve-trial", {}, 1}));
    CheckRefused<transport::ChannelClosed>([&] { while (worker.channel->Receive(20s)) {} }, "", "a visitor does not work");

    auto job = worker.desk.Take("Another");
    worker.Meet(protocol::Purpose::Work);
    Check(worker.refusal.find("already helps") != std::string::npos, "one job at a time");
    transport::Channel& visitor = worker.Meet(protocol::Purpose::Visit);
    auto status = visitor.Receive(20s);
    Check(status && protocol::DecodeStatus(*status).busy, "a visitor sees that it is busy");
    job.reset();
    status = visitor.Receive(20s);
    Check(status && !protocol::DecodeStatus(*status).busy, "then that it is free");

    for (char const* const path : {"../../evil", "/tmp/evil", "C:/evil", "a\\..\\evil", "nul"})
    {
        worker.Meet(protocol::Purpose::Work);
        protocol::Project project;
        project.name = "Game";
        project.manifest.files.resize(1);
        project.manifest.files[0].path = path;
        worker.channel->Send(protocol::Encode(project));
        auto const answer = worker.channel->Receive(20s);
        Check(answer && protocol::KindOf(*answer) == protocol::MessageKind::Refusal, std::string("the path is refused: ") + path);
        project.manifest.files.clear();
        project.folder = path;
        worker.channel->Send(protocol::Encode(project));
        auto const second = worker.channel->Receive(20s);
        Check(second && protocol::KindOf(*second) == protocol::MessageKind::Refusal, std::string("the folder is refused: ") + path);
    }

    worker.Meet(protocol::Purpose::Work);
    protocol::Project project;
    project.name = "Game";
    project.manifest.files.resize(1);
    project.manifest.files[0].path = "a.py";
    project.manifest.files[0].size = 4;
    worker.channel->Send(protocol::Encode(project));
    auto const missing = worker.channel->Receive(20s);
    Check(missing && protocol::KindOf(*missing) == protocol::MessageKind::Missing, "a file is asked");
    Bytes const wrong = Said("evil");
    worker.channel->Send(protocol::Encode(protocol::FilePart{0, 0, wrong.data(), wrong.size()}));
    auto const damaged = worker.channel->Receive(20s);
    Check(damaged && protocol::DecodeRefusal(*damaged).reason == protocol::RefusalReason::Damaged, "a wrong digest is refused");
    CheckRefused<transport::ChannelClosed>([&] { while (worker.channel->Receive(20s)) {} }, "", "and ends the connection");

    for (Bytes const& wrongMessage : {Bytes(9U << 20U, 1), Said("\x7fnonsense")})
    {
        worker.Meet(protocol::Purpose::Work);
        auto const talk = [&] {
            worker.channel->Send(wrongMessage);
            while (worker.channel->Receive(20s)) {}
        };
        CheckRefused<transport::ChannelClosed>(talk, "", "a message too long before a project, or nonsense, ends the connection");
    }

    worker.workshop.program = folder.Path() / "ppokit-run";
    worker.Meet(protocol::Purpose::Work);
    Check(Offer(worker, "Game", "print(1)", {}).first == "ready", "a project is ready");
    Check(!fs::exists(folder.Path() / "evil") && !fs::exists("/tmp/evil"), "nothing was written elsewhere");
}

} // namespace

int main(int argc, char** argv)
{
    if (argc != 2) return EXIT_FAILURE;
    program = fs::absolute(argv[1]);
    ProgramsOfAComputer();
    PermissionsOfTheUser();
    WhatIsRefused();
    return Report("session");
}
