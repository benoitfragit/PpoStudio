// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/fuzz/distributed_targets.cpp
 * @brief What another computer sends, true or not, and what is kept about the others.
 */
#include "fuzz_target.hpp"

#include "ppokit/distributed/paired_computers.hpp"
#include "protocol/messages.hpp"
#include "protocol/wire.hpp"
#include "transport/channel.hpp"
#include "worker/notebook.hpp"

#include <algorithm>

namespace ppokit::fuzz {
namespace {

namespace protocol = distributed::protocol;
using distributed::Bytes;

Bytes BytesOf(std::string const& content) { return {content.begin(), content.end()}; }
std::string TextOf(Bytes const& bytes) { return {bytes.begin(), bytes.end()}; }

void CheckPaths(protocol::Manifest const& manifest)
{
    protocol::CheckManifest(manifest, {});
    std::filesystem::path const base = "/store/files";
    for (protocol::ManifestFile const& file : manifest.files)
    {
        std::filesystem::path const inside = (base / std::filesystem::u8path(file.path)).lexically_normal().lexically_relative(base);
        if (inside.empty() || *inside.begin() == ".." || inside == "." || file.path.find('\\') != std::string::npos) Broken("an accepted path stays in its folder");
    }
}

/** @brief `message` as this program would write it. */
Bytes Rewritten(Bytes const& message)
{
    using protocol::MessageKind;
    switch (protocol::KindOf(message))
    {
    case MessageKind::Introduction: return protocol::Encode(protocol::DecodeIntroduction(message));
    case MessageKind::Welcome: return protocol::Encode(protocol::DecodeWelcome(message));
    case MessageKind::Status: return protocol::Encode(protocol::DecodeStatus(message));
    case MessageKind::Refusal: return protocol::Encode(protocol::DecodeRefusal(message));
    case MessageKind::Project:
    {
        protocol::Project const project = protocol::DecodeProject(message);
        CheckPaths(project.manifest);
        return protocol::Encode(project);
    }
    case MessageKind::Asking: return protocol::EncodeAsking();
    case MessageKind::Missing: return protocol::Encode(protocol::DecodeMissing(message));
    case MessageKind::FilePart: return protocol::Encode(protocol::DecodeFilePart(message));
    case MessageKind::Ready: return protocol::Encode(protocol::DecodeReady(message));
    case MessageKind::Start: return protocol::Encode(protocol::DecodeStart(message));
    case MessageKind::Started: return protocol::EncodeStarted(protocol::DecodeProgram(message));
    case MessageKind::Stop: return protocol::EncodeStop(protocol::DecodeProgram(message));
    case MessageKind::Program: return protocol::EncodeProgram(protocol::DecodeProgram(message));
    case MessageKind::Ended: return protocol::Encode(protocol::DecodeEnded(message));
    case MessageKind::Echo: return protocol::Encode(protocol::DecodeEcho(message));
    }
    Broken("every kind is read");
}

/** @brief The texts to be shown are made fit for it: what was read once is written, and read, as it is. */
void ReadMessage(std::string const& content)
{
    Bytes const written = Rewritten(BytesOf(content));
    if (Rewritten(written) != written) Broken("a message is written as it was read");
}

protocol::Project SomeProject()
{
    protocol::Project project;
    project.name = "Cloudbreak";
    project.folder = "cloudbreak";
    for (char const* const path : {"cloudbreak/environment.so", "cloudbreak/project.json", "shared/map.bin"})
    {
        protocol::ManifestFile file;
        file.path = path;
        file.size = 1000;
        file.executable = project.manifest.files.empty();
        project.manifest.files.push_back(file);
    }
    return project;
}

std::vector<std::string> Messages()
{
    Bytes const part(20, 7);
    distributed::ComputerDescription self;
    self.id = std::string(32, 'a');
    self.name = "PC-Salon";
    self.variant = "linux-x64";
    self.version = "1.2.3";
    std::vector<std::string> messages;
    for (Bytes const& message : {
             protocol::Encode(protocol::Introduction{protocol::Purpose::Work, {}, "PC-Bureau", "linux-x64", "1.2.3"}),
             protocol::Encode(protocol::Welcome{{}, 7, self}),
             protocol::Encode(protocol::Status{true, 8}),
             protocol::Encode(protocol::Refusal{protocol::RefusalReason::Busy, "busy"}),
             protocol::Encode(SomeProject()),
             protocol::EncodeAsking(),
             protocol::Encode(protocol::Missing{{0, 2}}),
             protocol::Encode(protocol::FilePart{1, 0, part.data(), part.size()}),
             protocol::Encode(protocol::Ready{"0123"}),
             protocol::Encode(protocol::Start{3, "0123", "serve-trial", {"--seed", "4"}, 8}),
             protocol::EncodeStarted(3),
             protocol::EncodeProgram(3),
             protocol::EncodeStop(3),
             protocol::Encode(protocol::Ended{3, 1, "error"}),
             protocol::Encode(protocol::Echo{100, 10}),
         })
        messages.push_back(TextOf(message));
    return messages;
}

void ReadManifestBytes(std::string const& content)
{
    Bytes const bytes = BytesOf(content);
    protocol::WireReader reader(bytes);
    protocol::Manifest const manifest = protocol::ReadManifest(reader);
    reader.End();
    protocol::WireWriter writer;
    protocol::Write(writer, manifest);
    if (writer.Take() != bytes) Broken("a manifest is written as it was read");
    CheckPaths(manifest);
}

std::vector<std::string> Manifests()
{
    protocol::WireWriter writer;
    protocol::Write(writer, SomeProject().manifest);
    return {TextOf(writer.Take())};
}

void ReadGreeting(std::string const& content)
{
    Bytes const bytes = BytesOf(content);
    bool read = protocol::DecodeAnnouncement(bytes.data(), bytes.size()).has_value();
    read = protocol::DecodeOffer(bytes.data(), bytes.size()).has_value() || read;
    read = protocol::DecodeFarewell(bytes).has_value() || read;
    if (read) return;
    try
    {
        protocol::DecodeMainGreeting(bytes);
    }
    catch (protocol::MalformedMessage const&)
    {
        protocol::DecodeWorkerGreeting(bytes);
    }
}

protocol::Announcement SomeWorker()
{
    protocol::Announcement self;
    self.name = "PC-Salon";
    self.variant = "linux-x64";
    self.version = "1.2.3";
    return self;
}

std::vector<std::string> Greetings()
{
    protocol::Offer offer;
    offer.port = 47810;
    return {TextOf(protocol::Encode(SomeWorker())), TextOf(protocol::Encode(offer)), TextOf(protocol::Encode(protocol::WorkerGreeting{{}, SomeWorker()})),
        TextOf(protocol::Encode(protocol::MainGreeting{})), TextOf(protocol::Encode(protocol::Farewell::WrongCode))};
}

/** @brief The bytes of someone who does not have the code, from the first one: never a channel. */
void MeetStranger(std::string const& content)
{
    auto [here, there] = distributed::transport::MemoryStreams();
    there->Write(reinterpret_cast<std::uint8_t const*>(content.data()), content.size(), std::chrono::seconds(1));
    there->Close();
    try
    {
        distributed::transport::Answer(std::move(here), {}, [](protocol::Announcement const&) { return distributed::protection::PairingCode::Parse("K7QM4TXB9RWD2HPC"); }, {},
            distributed::protection::SodiumProtection(), {});
    }
    catch (distributed::transport::HandshakeFailed const&)
    {
        return;
    }
    catch (distributed::transport::StreamClosed const&)
    {
        return;
    }
    Broken("nobody comes in without the code");
}

std::vector<std::string> Strangers()
{
    std::string conversation;
    for (Bytes const& frame : {protocol::Encode(protocol::WorkerGreeting{{}, SomeWorker()}), Bytes(60, 1)})
    {
        protocol::WireWriter size;
        conversation += TextOf(size.Number(static_cast<std::uint32_t>(frame.size())).Take()) + TextOf(frame);
    }
    return {conversation};
}

void ReadPairedComputers(std::string const& content)
{
    std::filesystem::path const folder = Scratch() / "computers";
    std::filesystem::create_directories(folder);
    WriteFile(folder / "computers.json", content);
    distributed::PairedComputers(folder).List();
}

std::vector<std::string> PairedFiles()
{
    std::filesystem::path const folder = Scratch() / "paired-seed";
    distributed::PairedComputers paired(folder);
    distributed::PairedComputer computer;
    computer.id = std::string(32, 'a');
    computer.name = "PC-Salon";
    computer.code = "K7QM4TXB9RWD2HPC";
    computer.ticket = std::string(64, 'b');
    paired.Put(computer);
    return {ReadFile(folder / "computers.json")};
}

void ReadNotebook(std::string const& content)
{
    std::filesystem::path const folder = Scratch() / "worker";
    std::filesystem::create_directories(folder);
    WriteFile(folder / "worker.json", content);
    distributed::worker::Notebook const notebook(folder);
}

std::vector<std::string> Notebooks()
{
    std::filesystem::path const folder = Scratch() / "worker-seed";
    distributed::worker::Notebook notebook(folder);
    notebook.Meet({}, {});
    notebook.Allow({}, {"Cloudbreak", std::string(64, 'c'), true});
    return {ReadFile(folder / "worker.json")};
}

} // namespace

std::vector<Target> DistributedTargets()
{
    return {
        {"computer_message", ReadMessage, Messages, 20000},
        {"computer_manifest", ReadManifestBytes, Manifests, 20000},
        {"computer_greeting", ReadGreeting, Greetings, 20000},
        // Accepted here means turned away: nothing else may happen.
        {"computer_stranger", MeetStranger, Strangers, 5000},
        {"paired_computers", ReadPairedComputers, PairedFiles, 1500},
        {"worker_notebook", ReadNotebook, Notebooks, 1500},
    };
}

} // namespace ppokit::fuzz
