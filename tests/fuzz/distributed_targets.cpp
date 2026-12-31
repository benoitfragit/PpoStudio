// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/fuzz/distributed_targets.cpp
 * @brief What another computer sends, true or not, and what is kept about the others.
 */
#include "fuzz_target.hpp"

#include "collection_messages.hpp"
#include "ppokit/artifacts/sha256.hpp"
#include "campaign_messages.hpp"
#include "ppokit/distributed/folder_transfer.hpp"
#include "ppokit/distributed/paired_computers.hpp"
#include "protocol/messages.hpp"
#include "protocol/wire.hpp"
#include "transport/channel.hpp"
#include "trial_messages.hpp"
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

constexpr std::size_t SharedEnvironments = 8;
constexpr tools::EnvironmentSpan PlayedSpan{2, 2};
constexpr tools::LogShape PlayedShape{3, 2, 2, 1};

/** @brief `message` of a shared training, as this program would write it. */
Bytes RewrittenCollection(Bytes const& message)
{
    using tools::CollectionMessageKind;
    auto const [kind, number] = tools::HeadOf(message);
    switch (kind)
    {
    case CollectionMessageKind::Prepare: return tools::Encode(number, tools::ReadStart(message, SharedEnvironments));
    case CollectionMessageKind::Stage: return tools::Encode(number, tools::ReadStage(message));
    case CollectionMessageKind::Weights: return tools::EncodeWeights(number, tools::ReadWeights(message));
    case CollectionMessageKind::Policy: return tools::Encode(number, tools::ReadPolicy(message));
    case CollectionMessageKind::Collect: return tools::Encode(number, tools::ReadOrder(message));
    case CollectionMessageKind::Measure: return tools::Encode(number, tools::ReadMeasure(message));
    case CollectionMessageKind::State: return tools::Encode(number, tools::ReadState(message));
    case CollectionMessageKind::Rollout: return tools::Encode(number, tools::ReadRollout(message, PlayedSpan, PlayedShape));
    case CollectionMessageKind::Speed: return tools::Encode(number, tools::ReadSpeed(message), 0);
    case CollectionMessageKind::Working: return tools::EncodeWorking(number);
    case CollectionMessageKind::Failed: return tools::EncodeFailed(number, tools::ReadFailed(message));
    }
    Broken("every kind is read");
}

void ReadCollectionMessage(std::string const& content)
{
    Bytes const written = RewrittenCollection(BytesOf(content));
    if (RewrittenCollection(written) != written) Broken("a message is written as it was read");
}

std::vector<std::string> CollectionMessages()
{
    std::string const policy = "policy";
    std::string const digest = artifacts::Sha256Hex(policy);
    tools::CollectionStart start;
    start.span = PlayedSpan;
    start.seed = 7;
    start.states = {std::string("state"), std::nullopt};
    start.stage = tools::StageToPlay{"first", "{}"};
    start.weights = {1.0, 0.5};
    start.matches.emplace();
    start.matchDraws = {4, 5};
    tools::CollectionOrder const order{{"snapshot"}, {digest}};
    tools::CollectedSpan played{"segment", tools::CollectionLog(PlayedSpan, PlayedShape)};
    played.log.ends[1] = runtime::StepEnd::Terminated;
    played.log.acted.assign(played.log.acted.size(), 1);
    played.log.episodes = {{{0.5}, tools::EndedMatch{1, digest}}};
    played.log.states = {"a", "b"};
    played.log.matchDraws = {4, 6};
    std::vector<std::string> messages;
    for (Bytes const& message : {
             tools::Encode(1, start),
             tools::Encode(2, *start.stage),
             tools::EncodeWeights(3, start.weights),
             tools::Encode(4, tools::PolicyMessage{digest, policy}),
             tools::Encode(5, order),
             tools::Encode(6, tools::MeasureMessage{order, 400, 1000}),
             tools::Encode(7, tools::CollectionState{start.weights, {"a", "b"}}),
             tools::Encode(8, played),
             tools::Encode(9, tools::PlayingSpeed{12, 0.5}, 0),
             tools::EncodeWorking(10),
             tools::EncodeFailed(11, "why"),
         })
        messages.push_back(TextOf(message));
    return messages;
}

/** @brief What the programs of two computers say of an evaluation. */
void ReadCampaignMessage(std::string const& content)
{
    Bytes const message = BytesOf(content);
    Bytes written;
    switch (tools::KindOfCampaignMessage(message))
    {
    case tools::CampaignMessageKind::Campaign: written = tools::Encode(tools::ReadCampaignOrder(message)); break;
    case tools::CampaignMessageKind::Packet: written = tools::Encode(tools::ReadCampaignPacket(message)); break;
    case tools::CampaignMessageKind::Played: written = tools::Encode(tools::ReadPlayedPacket(message)); break;
    case tools::CampaignMessageKind::Failed: written = tools::Encode(tools::ReadFailedPacket(message)); break;
    case tools::CampaignMessageKind::Over: written = tools::Encode(tools::ReadCampaignOver(message)); break;
    }
    if (written != message) Broken("a message of an evaluation is written as it was read");
}

std::vector<std::string> CampaignMessages()
{
    tools::CampaignOrder order;
    order.suite = "{}";
    order.policy = "policy";
    order.trainingState = "state";
    order.weights = {1.0, 0.5};
    order.curriculum = tools::CurriculumEvaluationContext{"far", "{}", 1};
    tools::SeedGroupResult group;
    group.episodes.push_back({7, 1.5, 20, true, {0.5, 1.0}});
    group.matches = {1};
    group.context = tools::CampaignContext{"state", {1.0}};
    return {TextOf(tools::Encode(order)), TextOf(tools::Encode(tools::CampaignPacket{1, 2, {3, 5}})), TextOf(tools::Encode(tools::PlayedPacket{1, 2, {group}})),
        TextOf(tools::Encode(tools::FailedPacket{1, 2, "why"})), TextOf(tools::Encode(tools::CampaignOver{1}))};
}

/** @brief What they say of a trial: the message, then what it holds. */
void ReadTrial(std::string const& content)
{
    Bytes const bytes = BytesOf(content);
    tools::TrialMessage const message = tools::ReadTrialMessage(bytes);
    if (tools::Encode(message) != bytes) Broken("a message of a trial is written as it was read");
    if (message.kind == tools::TrialMessageKind::Order)
    {
        Bytes const written = tools::OrderContents(tools::ReadTrialOrder(message.contents));
        if (tools::OrderContents(tools::ReadTrialOrder(written)) != written) Broken("an order is written as it was read");
    }
    if (message.kind == tools::TrialMessageKind::Done) tools::ReadTrialScore(message.contents);
}

std::vector<std::string> Trials()
{
    tools::TrialOrder order;
    order.name = "slow__base__seed1";
    order.settings = {"slow", {{"actor_learning_rate", 0.001}}};
    order.weights = {"base", tools::Json::object()};
    editor::TuneSeedScore score;
    score.score = 0.5;
    score.stoppedAt = 3;
    return {TextOf(tools::Encode({tools::TrialMessageKind::Order, 1, tools::OrderContents(order)})),
        TextOf(tools::Encode({tools::TrialMessageKind::Done, 1, tools::ScoreContents(score)})),
        TextOf(tools::Encode({tools::TrialMessageKind::Working, 0, {}}))};
}

/** @brief Nothing but the two folders is in `root`: no file that arrives leaves its own, and none is left half written. */
void CheckOnly(std::filesystem::path const& root)
{
    for (std::filesystem::directory_entry const& entry : std::filesystem::directory_iterator(root))
        if (entry.path().filename() != "known" && entry.path().filename() != "arrived") Broken("a folder that arrives stays in its place");
}

/** @brief A folder that arrives: its messages, each behind its size on four bytes. Whatever they hold, nothing is written elsewhere. */
void ReceiveFolder(std::string const& content)
{
    std::filesystem::path const root = Scratch() / "folder";
    std::filesystem::create_directories(root / "known");
    WriteFile(root / "known/environment.so", "library");
    distributed::KnownFiles const known(root / "known");
    Bytes const bytes = BytesOf(content);
    protocol::WireReader reader(bytes);
    try
    {
        distributed::FolderReceiver receiver(root / "arrived", known);
        while (reader.Left() != 0)
        {
            std::size_t const size = reader.Number<std::uint32_t>();
            std::uint8_t const* const message = reader.Raw(size);
            receiver.Take(Bytes(message, message + size));
        }
    }
    catch (...)
    {
        CheckOnly(root);
        throw;
    }
    CheckOnly(root);
}

std::vector<std::string> SentFolders()
{
    std::filesystem::path const root = Scratch() / "folder-seed";
    std::filesystem::create_directories(root / "known");
    std::filesystem::create_directories(root / "trial/checkpoints");
    WriteFile(root / "known/environment.so", "library");
    WriteFile(root / "trial/environment.so", "library");
    WriteFile(root / "trial/checkpoints/latest.ppokit", "weights");
    WriteFile(root / "trial/run.log", "");
    distributed::KnownFiles const known(root / "known");
    distributed::FolderSender sender(root / "trial", known);
    std::string conversation;
    while (auto const message = sender.Next())
    {
        protocol::WireWriter size;
        conversation += TextOf(size.Number(static_cast<std::uint32_t>(message->size())).Take()) + TextOf(*message);
    }
    return {conversation};
}

} // namespace

std::vector<Target> DistributedTargets()
{
    return {
        {"computer_message", ReadMessage, Messages, 20000},
        {"computer_manifest", ReadManifestBytes, Manifests, 20000},
        {"campaign_message", ReadCampaignMessage, CampaignMessages, 20000},
        {"collection_message", ReadCollectionMessage, CollectionMessages, 20000},
        {"trial_message", ReadTrial, Trials, 20000},
        {"trial_folder", ReceiveFolder, SentFolders, 1500},
        {"computer_greeting", ReadGreeting, Greetings, 20000},
        // Accepted here means turned away: nothing else may happen.
        {"computer_stranger", MeetStranger, Strangers, 5000},
        {"paired_computers", ReadPairedComputers, PairedFiles, 1500},
        {"worker_notebook", ReadNotebook, Notebooks, 1500},
    };
}

} // namespace ppokit::fuzz
