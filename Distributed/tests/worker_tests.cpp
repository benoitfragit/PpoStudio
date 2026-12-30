// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/tests/worker_tests.cpp
 * @brief What a worker remembers, asks, keeps and shows, without a network nor a program.
 */
#include "check.hpp"

#include "coordinator/project_files.hpp"
#include "worker/code_digest.hpp"
#include "worker/options.hpp"
#include "worker/project_store.hpp"
#include "worker/session.hpp"
#include "worker/view.hpp"

#include <fstream>
#include <iterator>
#include <map>

using namespace ppokit::distributed;
using namespace ppokit::distributed::test;
using namespace std::chrono_literals;
namespace fs = std::filesystem;

namespace {

protocol::Identity Main(std::uint8_t number)
{
    protocol::Identity id{};
    id[0] = number;
    return id;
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

void NotebookKeepsWhoItIs()
{
    TemporaryFolder folder;
    fs::path const home = folder.Path() / "worker";
    protocol::Identity id;
    std::string code;
    protocol::Ticket ticket;
    {
        worker::Notebook notebook(home);
        id = notebook.Id();
        code = notebook.Code().Text();
        notebook.SetName("PC-Salon");
        notebook.SetThreads(6);
        ticket = notebook.Meet(Main(1), {});
        notebook.Allow(Main(1), {"Cloudbreak", "abc", false});
        CheckRefused<std::invalid_argument>([&] { notebook.SetName("two\nlines"); }, "not a name", "a name on two lines");
    }
    worker::Notebook notebook(home);
    Check(notebook.Id() == id && notebook.Code().Text() == code && notebook.Name() == "PC-Salon" && notebook.Threads() == 6, "a worker is the same once started again");
    Check(notebook.Meet(Main(1), ticket) == ticket, "a main computer that shows its ticket is recognised");
    Check(notebook.Find(Main(1), "Cloudbreak").has_value() && !notebook.Find(Main(1), "Pong") && !notebook.Find(Main(2), "Cloudbreak"), "a permission is for one project of one computer");
#if !defined(_WIN32)
    auto const others = fs::perms::group_all | fs::perms::others_all;
    Check((fs::status(home / "worker.json").permissions() & others) == fs::perms::none, "the code is readable by its user alone");
    Check((fs::status(home).permissions() & others) == fs::perms::none, "the folder is closed to the others");
#endif

    protocol::Ticket const other = notebook.Meet(Main(1), {});
    Check(other != ticket && !notebook.Find(Main(1), "Cloudbreak"), "who takes the identity of another computer finds nothing allowed");

    std::uint32_t const serial = notebook.CodeSerial();
    notebook.Allow(Main(1), {"Cloudbreak", "abc", true});
    notebook.NewCode();
    Check(notebook.Code().Text() != code && notebook.CodeSerial() != serial && !notebook.Find(Main(1), "Cloudbreak"), "a new code forgets everything");
    notebook.Allow(Main(1), {"Cloudbreak", "abc", true});
    Check(!notebook.Find(Main(1), "Cloudbreak"), "nothing is allowed to a computer that was forgotten");

    for (std::uint8_t number = 0; number < 100; ++number) notebook.Meet(Main(number), {});
    notebook.Allow(Main(99), {"first", "", false});
    for (int number = 0; number < 200; ++number) notebook.Allow(Main(99), {"project " + std::to_string(number), "", false});
    Check(!notebook.Find(Main(99), "first") && notebook.Find(Main(99), "project 199"), "what is remembered is bounded");

    Write(home / "worker.json", "{\"schema\": \"ppokit.worker/1\", \"id\": \"zz\"}");
    CheckRefused([&] { worker::Notebook damaged(home); }, "id", "a damaged file is named, not replaced");
}

void DeskAsksOnce()
{
    worker::Desk desk(worker::Permission::Ask);
    auto job = desk.Take("PC-Bureau");
    Check(job != nullptr && desk.Take("PC-Salon") == nullptr, "one main program at a time");
    job->Show("Cloudbreak");
    Check(desk.Now().busy && desk.Now().project == "Cloudbreak", "the desk says what it does");
    job.reset();
    Check(!desk.Now().busy && desk.Take("PC-Salon") != nullptr, "the place is free again");

    worker::Question question;
    question.main = "PC-Bureau";
    question.project = "Cloudbreak";
    auto const ask = [&](worker::Decision decision) {
        std::thread user([&] {
            Check(Await([&] { return desk.Now().question.has_value(); }), "the question is shown");
            desk.Answer(desk.Now().question->number + 1, worker::Decision::AllowAlways);
            desk.Answer(desk.Now().question->number, decision);
        });
        auto const answer = desk.Ask(Main(1), question, [] { return false; });
        user.join();
        return answer;
    };
    Check(ask(worker::Decision::Allow) == worker::Decision::Allow, "an answer to another question is ignored");
    Check(ask(worker::Decision::Refuse) == worker::Decision::Refuse, "no is no");
    Check(desk.Ask(Main(1), question, [] { return false; }) == worker::Decision::Refuse, "a refusal lasts: nobody is asked again at once");
    Check(!desk.Ask(Main(2), question, [] { return true; }), "a question whose computer left goes away");
    Check(!desk.Now().question, "nothing is asked any more");
}

void DigestFollowsTheCode()
{
    TemporaryFolder folder;
    fs::path const files = folder.Path();
    auto const digest = [&] { return worker::CodeDigest(coordinator::ListFiles(files), files); };
    Write(files / "project/project.json", "{}");
    Write(files / "project/training.json", "{\"rate\": 1}");
    Write(files / "project/game.py", "print(1)");
    std::string const first = digest();
    Write(files / "project/training.json", "{\"rate\": 2}");
    Write(files / "project/notes.md", "hello");
    Check(digest() == first, "data does not ask the question again");
    Write(files / "project/game.py", "print(2)");
    std::string const second = digest();
    Check(second != first, "a Python file does");
    Write(files / "project/environment.dll", "MZ...");
    std::string const third = digest();
    Check(third != second, "a new library does");
    Write(files / "project/table.json", "\x7f" "ELF...");
    std::string const fourth = digest();
    Check(fourth != third, "a library that calls itself data does");
    Write(files / "project/weights", "0123");
    Check(digest() != fourth, "a file of an unknown kind does");
#if !defined(_WIN32)
    std::string const fifth = digest();
    fs::permissions(files / "project/notes.md", fs::perms::owner_exec, fs::perm_options::add);
    Check(digest() != fifth, "data that may be started does");
#endif
}

/** @brief Sends what is missing, as a main computer does. */
std::string Store(worker::ProjectStore& store, protocol::Identity const& main, std::string const& name, fs::path const& folder, std::size_t* sent = nullptr)
{
    protocol::Manifest const manifest = coordinator::ListFiles(folder);
    auto arrival = store.Begin(main, name, manifest);
    std::vector<std::uint32_t> const missing = arrival->Missing();
    if (sent != nullptr) *sent = missing.size();
    for (std::uint32_t const index : missing)
    {
        std::string const contents = Read(folder / fs::u8path(manifest.files[index].path));
        std::uint64_t offset = 0;
        do
        {
            std::size_t const size = std::min<std::size_t>(3, contents.size() - offset);
            arrival->Take({index, offset, reinterpret_cast<std::uint8_t const*>(contents.data()) + offset, size});
            offset += size;
        } while (offset < contents.size());
    }
    return store.Finish(std::move(arrival));
}

void StoreKeepsWhatIsRight()
{
    TemporaryFolder folder;
    fs::path const source = folder.Path() / "source";
    fs::path const kept = folder.Path() / "store";
    Write(source / "game/project.json", "{\"a\": 1}");
    Write(source / "game/empty.txt", "");
    Write(source / "game/copy/environment.so", "a library");
    Write(source / "game/environment.so", "a library");
    Write(source / fs::u8path(u8"game/été.txt"), "accents");
#if !defined(_WIN32)
    fs::permissions(source / "game/environment.so", fs::perms::owner_exec, fs::perm_options::add);
#endif
    worker::ProjectStore store(kept);
    std::size_t sent = 0;
    std::string const key = Store(store, Main(1), "Game", source, &sent);
    Check(sent == 4, "the same contents under two names come once");
    Check(Read(store.Files(key) / "game/environment.so") == "a library" && Read(store.Files(key) / "game/copy/environment.so") == "a library"
            && Read(store.Files(key) / fs::u8path(u8"game/été.txt")) == "accents" && fs::exists(store.Files(key) / "game/empty.txt"),
        "the project arrives whole");
#if !defined(_WIN32)
    Check((fs::status(store.Files(key) / "game/environment.so").permissions() & fs::perms::owner_exec) != fs::perms::none, "a program can be started");
    Check((fs::status(store.Files(key) / "game/project.json").permissions() & fs::perms::owner_exec) == fs::perms::none, "data cannot");
#endif
    Check(Store(store, Main(1), "Game", source, &sent) == key && sent == 0, "nothing is sent twice");

    Write(store.Files(key) / "game/project.json", "{\"a\": 2}");
    Check(Store(store, Main(1), "Game", source, &sent) == key && sent == 1 && Read(store.Files(key) / "game/project.json") == "{\"a\": 1}", "a file changed here is sent again");
    Write(store.Files(key) / "game/planted.py", "evil");
    Check(Store(store, Main(1), "Game", source, &sent) == key && sent == 0 && !fs::exists(store.Files(key) / "game/planted.py"), "a file planted here is removed");
#if !defined(_WIN32)
    fs::remove(store.Files(key) / "game/project.json");
    Write(folder.Path() / "secret", "{\"a\": 1}");
    fs::create_symlink(folder.Path() / "secret", store.Files(key) / "game/project.json");
    Store(store, Main(1), "Game", source, &sent);
    Check(sent == 1 && !fs::is_symlink(store.Files(key) / "game/project.json"), "a link planted here is not followed");
#endif

    Write(source / "game/project.json", "{\"a\": 3}");
    std::this_thread::sleep_for(20ms);
    std::string const next = Store(store, Main(1), "Game", source, &sent);
    Check(next != key && sent == 1, "only what changed is sent");
    Store(store, Main(2), "Game", source, &sent);
    Check(sent == 4, "another main computer does not learn what is here");

    Write(source / "game/project.json", "{\"a\": 4}");
    std::this_thread::sleep_for(20ms);
    Store(store, Main(1), "Game", source);
    Check(!fs::exists(kept / key) && fs::exists(kept / next), "the oldest version goes");

    worker::StoreLimits limits;
    limits.totalBytes = 20;
    worker::ProjectStore small(folder.Path() / "small", limits);
    std::string const first = Store(small, Main(1), "One", source);
    std::this_thread::sleep_for(20ms);
    std::string const second = Store(small, Main(1), "Two", source);
    Check(!fs::exists(folder.Path() / "small" / first) && fs::exists(folder.Path() / "small" / second), "the store has a size, and keeps the project in use");
}

void StoreRefusesWhatIsWrong()
{
    TemporaryFolder folder;
    worker::ProjectStore store(folder.Path() / "store");
    protocol::Manifest manifest;
    protocol::ManifestFile file;
    file.path = "a.txt";
    file.size = 4;
    protocol::FromHex(ppokit::artifacts::Sha256Hex("good"), file.digest);
    manifest.files = {file};
    auto const bytes = [](char const* text) { return reinterpret_cast<std::uint8_t const*>(text); };
    using worker::DamagedProject;
    CheckRefused<DamagedProject>([&] { store.Begin(Main(1), "P", manifest)->Take({0, 0, bytes("evil"), 4}); }, "did not arrive as announced", "a wrong digest");
    CheckRefused<DamagedProject>([&] { store.Begin(Main(1), "P", manifest)->Take({0, 0, bytes("good!"), 5}); }, "longer", "more than announced");
    CheckRefused<DamagedProject>([&] { store.Begin(Main(1), "P", manifest)->Take({0, 1, bytes("ood"), 3}); }, "order", "a hole");
    CheckRefused<DamagedProject>([&] { store.Begin(Main(1), "P", manifest)->Take({7, 0, bytes("good"), 4}); }, "order", "a file that was not asked");
    CheckRefused<DamagedProject>([&] { store.Begin(Main(1), "P", manifest)->Take({0, 0, bytes(""), 0}); }, "empty", "parts without an end");
    CheckRefused<DamagedProject>(
        [&] {
            auto arrival = store.Begin(Main(1), "P", manifest);
            for (fs::directory_entry const& entry : fs::directory_iterator(folder.Path() / "store")) Write(entry.path() / "files/a.txt", "here before");
            arrival->Take({0, 0, bytes("good"), 4});
        },
        "same name", "a file that is another one for this disk, or that was put there meanwhile");
    CheckRefused<DamagedProject>([&] { store.Finish(store.Begin(Main(1), "P", manifest)); }, "missing", "a project that is not whole");
    Check(fs::is_empty(folder.Path() / "store"), "nothing is left of a project that failed");
    for (char const* const path : {"../a.txt", "/etc/passwd", "C:\\a", "\\\\server\\a", "a/../../b", "NUL", "com1.txt", "a./b", "", "a//b", "C:a"})
    {
        protocol::Manifest escaping = manifest;
        escaping.files[0].path = path;
        CheckRefused<protocol::ManifestRefused>([&] { store.Begin(Main(1), "P", escaping); }, "", std::string("the path ") + path);
    }
    protocol::Manifest twice = manifest;
    twice.files.push_back(file);
    twice.files[0].path = "A.txt";
    CheckRefused<protocol::ManifestRefused>([&] { store.Begin(Main(1), "P", twice); }, "", "two names that are one on Windows");
    protocol::Manifest huge = manifest;
    huge.files[0].size = ~std::uint64_t{0};
    CheckRefused<protocol::ManifestRefused>([&] { store.Begin(Main(1), "P", huge); }, "", "a size announced huge");
    worker::StoreLimits limits;
    limits.freeBytes = ~std::uint64_t{0} >> 1U;
    worker::ProjectStore full(folder.Path() / "full", limits);
    CheckRefused<worker::StoreFull>([&] { full.Begin(Main(1), "P", manifest); }, "no room", "a full disk");
}

void OptionsAndTexts()
{
    worker::Options const options = worker::ParseOptions({"--no-window", "--threads", "3", "--name", "PC", "--connect", "10.0.0.1", "--allow-project", "always", "--new-code"});
    Check(!options.window && options.threads == 3 && options.name == "PC" && options.address == "10.0.0.1" && options.allowAll && options.newCode, "the options are read");
    Check(!worker::ParseOptions({}).allowAll, "a worker asks by default");
    CheckRefused<std::invalid_argument>([] { worker::ParseOptions({"--threads", "-1"}); }, "expects a number", "a negative number of threads");
    CheckRefused<std::invalid_argument>([] { worker::ParseOptions({"--name"}); }, "needs a value", "an option without its value");
    CheckRefused<std::invalid_argument>([] { worker::ParseOptions({"--allow-project", "yes"}); }, "ask or always", "another permission");
    CheckRefused<std::invalid_argument>([] { worker::ParseOptions({"--run", "sh"}); }, "unknown option", "another option");

    worker::ServiceState state;
    state.name = "PC-Salon";
    Check(worker::MakeView(state).state.find("Waiting for your main computer.\nTo add this one: in Studio") == 0, "a worker that waits says what to do");
    state.mains = {"PC-Bureau"};
    Check(worker::MakeView(state).state == "Waiting, connected to PC-Bureau", "a worker that is seen");
    state.desk.busy = true;
    state.desk.main = "PC-Bureau";
    state.desk.project = "Cloudbreak";
    worker::View const helping = worker::MakeView(state);
    Check(helping.state == "Helping PC-Bureau: Cloudbreak" && helping.helping, "a worker that helps");
    worker::Question question;
    question.number = 4;
    question.main = "PC-Bureau";
    question.project = "Cloudbreak";
    state.desk.question = question;
    worker::View const asking = worker::MakeView(state);
    Check(asking.questionNumber == 4 && asking.question.find("PC-Bureau wants to run 'Cloudbreak'") == 0 && asking != helping, "the question names the project and the computer");
    Check(asking.state == "Waiting for your answer", "it does not say that it helps before it may");
    state.desk.question->main = "PC " + std::string(97, 'x');
    state.desk.question->project = std::string(100, 'y');
    std::string const crowded = worker::MakeView(state).question;
    Check(crowded.size() < 260 && crowded.find("only if you know this project") != std::string::npos && crowded.find("...") != std::string::npos,
        "long names, which another computer chooses, do not push the warning out of the window");
    state.desk.question->changed = true;
    Check(worker::MakeView(state).question.find("are not those you allowed") != std::string::npos, "the question says that the programs changed");
    Check(worker::Decide(false, true) == worker::Decision::Refuse && worker::Decide(true, true) == worker::Decision::AllowAlways
            && worker::Decide(true, false) == worker::Decision::Allow, "the box alone allows nothing");
    Check(worker::ParseDecision(" Y\n") == worker::Decision::Allow && worker::ParseDecision("always") == worker::Decision::AllowAlways
            && worker::ParseDecision("n\r\n") == worker::Decision::Refuse && !worker::ParseDecision("\n") && !worker::ParseDecision("maybe"), "the answers typed");
    Check(worker::IsServedCommand("serve-trial") && !worker::IsServedCommand("train") && !worker::IsServedCommand("serve-") && !worker::IsServedCommand(""), "three commands are served");
}

} // namespace

int main()
{
    NotebookKeepsWhoItIs();
    DeskAsksOnce();
    DigestFollowsTheCode();
    StoreKeepsWhatIsRight();
    StoreRefusesWhatIsWrong();
    OptionsAndTexts();
    return Report("worker");
}
