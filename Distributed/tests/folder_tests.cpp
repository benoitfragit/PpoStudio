// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/tests/folder_tests.cpp
 * @brief A folder in messages: whole or not there, without what the other one has, and never outside its place.
 */
#include "check.hpp"

#include "coordinator/project_files.hpp"
#include "ppokit/distributed/folder_transfer.hpp"
#include "protocol/messages.hpp"

#include <fstream>
#include <iterator>

using namespace ppokit::distributed;
using namespace ppokit::distributed::test;
namespace fs = std::filesystem;

namespace {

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

std::vector<Bytes> Messages(fs::path const& folder, KnownFiles const& known)
{
    std::vector<Bytes> messages;
    FolderSender sender(folder, known);
    while (auto message = sender.Next()) messages.push_back(std::move(*message));
    return messages;
}

struct Folders final
{
    TemporaryFolder root;
    fs::path base = root.Path() / "base";
    fs::path trial = root.Path() / "trial";
    fs::path arrived = root.Path() / "arrived";
    std::string large = std::string((std::size_t{5} << 19U), 'x') + "end";

    Folders()
    {
        Write(base / "environment.so", "the library");
        Write(base / "training.json", "{}");
        Write(base / "project.json", "{\"name\": \"Game\"}");
        Write(trial / "project/environment.so", "the library");
        Write(trial / "project/training.json", "{\"seed\": 2}");
        Write(trial / "project/project.json", "{\"name\": \"Game\"}");
        Write(trial / "project/checkpoints/latest.ppokit", large);
        Write(trial / "run.log", "");
        Write(trial / fs::u8path(u8"été.txt"), "accents");
#if !defined(_WIN32)
        fs::permissions(trial / "project/environment.so", fs::perms::owner_exec, fs::perm_options::add);
#endif
    }
};

void AFolderArrivesWhole()
{
    Folders folders;
    KnownFiles const known(folders.base);
    std::vector<Bytes> const messages = Messages(folders.trial, known);
    std::size_t bytes = 0;
    for (Bytes const& message : messages) bytes += message.size();
    Check(messages.size() == 7 && bytes < folders.large.size() + 2000, "a large file is cut, and what the other has is not sent");
    Write(folders.arrived / "former.txt", "former");
    FolderReceiver receiver(folders.arrived, known);
    for (std::size_t index = 0; index < messages.size(); ++index)
    {
        Check(fs::exists(folders.arrived / "former.txt"), "the former folder stays until the last message");
        Check(receiver.Take(messages[index]) == (index + 1 == messages.size()), "the last message is recognised");
    }
    auto const sent = coordinator::ListFiles(folders.trial);
    auto const there = coordinator::ListFiles(folders.arrived);
    Check(sent.files.size() == there.files.size() && std::equal(sent.files.begin(), sent.files.end(), there.files.begin(),
              [](auto const& a, auto const& b) { return a.path == b.path && a.digest == b.digest && a.executable == b.executable; }), "the same files, and nothing of the former folder");
    CheckRefused([&] { receiver.Take(messages.back()); }, "order", "a message after the last one");
}

void AFolderThatIsWrongLeavesNothing()
{
    Folders folders;
    KnownFiles const known(folders.base);
    std::vector<Bytes> const messages = Messages(folders.trial, known);
    Write(folders.arrived / "former.txt", "former");
    auto const nothing = [&] { return Read(folders.arrived / "former.txt") == "former" && std::distance(fs::directory_iterator(folders.root.Path()), fs::directory_iterator()) == 3; };
    {
        FolderReceiver receiver(folders.arrived, known);
        for (std::size_t index = 0; index + 1 < messages.size(); ++index) receiver.Take(messages[index]);
    }
    Check(nothing(), "a folder cut short goes away");
    {
        FolderReceiver receiver(folders.arrived, known);
        receiver.Take(messages[0]);
        Bytes changed = messages[1];
        changed.back() ^= 1U;
        CheckRefused([&] {
            receiver.Take(changed);
            for (std::size_t index = 2; index < messages.size(); ++index) receiver.Take(messages[index]);
        }, "did not arrive as announced", "a changed byte");
    }
    Check(nothing(), "a damaged folder goes away");
    {
        FolderReceiver receiver(folders.arrived, known);
        receiver.Take(messages[0]);
        CheckRefused([&] { receiver.Take(messages[2]); }, "order", "a part that is missing");
    }
    for (char const* const path : {"../stolen.txt", "/etc/passwd", "a/../../b", "C:\\a", "NUL"})
    {
        protocol::Manifest manifest;
        protocol::ManifestFile file;
        file.path = path;
        manifest.files.push_back(file);
        protocol::WireWriter writer;
        protocol::Write(writer, manifest);
        FolderReceiver receiver(folders.arrived, known);
        Bytes const list = writer.Take();
        CheckRefused<protocol::ManifestRefused>([&] { receiver.Take(list); }, "", std::string("the path ") + path);
    }
    Check(nothing(), "nothing is written for a path that leaves the folder");
}

/** @brief What the sender keeps for itself is not even named to the other computer. */
void AFileMayBeLeftOut()
{
    Folders folders;
    KnownFiles const known(folders.base);
    Write(folders.trial / "project/.env", "password");
    FolderSender sender(folders.trial, known, [](fs::path const& path) { return path.filename() == ".env"; });
    FolderReceiver receiver(folders.arrived, known);
    while (auto const message = sender.Next())
    {
        Check(std::string(message->begin(), message->end()).find(".env") == std::string::npos, "a file left out is not named");
        receiver.Take(*message);
    }
    Check(fs::exists(folders.arrived / "project/training.json") && !fs::exists(folders.arrived / "project/.env"), "the others arrive");
}

/** @brief The user allowed the programs of the project: a folder of results brings no other, under any name, and does not move them. */
void AFolderBringsNoProgram()
{
    Folders folders;
    KnownFiles const known(folders.base);
    auto const refused = [&](char const* path, std::string const& text, bool executable = false) {
        fs::path const file = folders.trial / path;
        Write(file, text);
        if (executable) fs::permissions(file, fs::perms::owner_exec, fs::perm_options::add);
        std::vector<Bytes> const messages = Messages(folders.trial, known);
        {
            FolderReceiver receiver(folders.arrived, known);
            CheckRefused([&] { for (Bytes const& message : messages) receiver.Take(message); }, "may be a program or name one", std::string("the program ") + path);
        }
        Check(!fs::exists(folders.arrived), "nothing is left of a folder with a program");
        fs::remove(file);
    };
    refused("project/environment.so.1", "another library");
    refused("project/game.py", "print()");
    refused("project/task.json", "\x7f" "ELF");
    refused("project/other.so", "the library");
    refused("project/myenvironment.so", "the library");
#if !defined(_WIN32)
    refused("project/notes.txt", "text", true);
#endif
    // These name the libraries that are loaded, and project.json where the files of a run are written.
    refused("project/network.json", "{\"components\": [\"/elsewhere/evil.so\"]}");
    refused("other/Project.json", "{\"libraries\": {\"environment\": \"//evil/share/game.dll\"}}");
    std::vector<Bytes> const messages = Messages(folders.trial, known);
    FolderReceiver receiver(folders.arrived, known);
    for (Bytes const& message : messages) receiver.Take(message);
    Check(fs::exists(folders.arrived / "project/environment.so"), "the library of the project stays allowed");
}

} // namespace

int main()
{
    AFolderArrivesWhole();
    AFolderThatIsWrongLeavesNothing();
    AFolderBringsNoProgram();
    AFileMayBeLeftOut();
    return Report("folder");
}
