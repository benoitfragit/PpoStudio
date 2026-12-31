// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/coordinator/remote_computer.cpp
 * @brief Sending a project and running programs on a worker.
 */
#include "coordinator/remote_computer.hpp"

#include "coordinator/project_files.hpp"

#include <algorithm>
#include <fstream>
#include <string_view>

namespace ppokit::distributed::coordinator {
namespace {

namespace fs = std::filesystem;
using namespace std::chrono_literals;
using protocol::MessageKind;
using Clock = std::chrono::steady_clock;

/** @brief What a computer and its program share: the channel lives as long as one of them. */
struct Link final
{
    std::unique_ptr<transport::Channel> channel;
    std::string name;
    ProgressListener listener;
    /** @brief The program that runs there; 0 for none. */
    std::uint32_t program = 0;
    std::uint32_t started = 0;

    [[noreturn]] void Lost(std::string const& reason) const { throw ComputerLost(name + ": " + reason); }

    void Send(Bytes const& head, Bytes const& body = {})
    {
        try
        {
            channel->Send(head, body);
        }
        catch (transport::ChannelClosed const& closed)
        {
            Lost(closed.what());
        }
    }

    std::optional<Bytes> Receive(std::chrono::milliseconds patience)
    {
        try
        {
            return channel->Receive(patience);
        }
        catch (transport::ChannelClosed const& closed)
        {
            Lost(closed.what());
        }
    }

    /** @brief The next message that is not left from a former program. `patience` 0: without an end. */
    Bytes Answer(std::chrono::milliseconds patience)
    {
        auto const end = Clock::now() + patience;
        while (patience == 0ms || Clock::now() < end)
        {
            if (listener.Stopping()) Lost("stopped on request");
            auto message = Receive(100ms);
            if (!message) continue;
            MessageKind const kind = protocol::KindOf(*message);
            if (kind != MessageKind::Program && kind != MessageKind::Ended && kind != MessageKind::Status) return std::move(*message);
        }
        channel->Close("the other computer does not do what it was asked");
        Lost("it does not do what it was asked");
    }

    /** @brief What the other computer says must make sense: the channel ends otherwise. */
    template<typename Read>
    auto Understand(Read&& read)
    {
        try
        {
            return read();
        }
        catch (protocol::MalformedMessage const& error)
        {
            channel->Close(error.what());
            Lost(error.what());
        }
    }

    [[noreturn]] void Refused(Bytes const& message)
    {
        throw ComputerRefused(name + ": " + Understand([&] { return protocol::DecodeRefusal(message); }).text);
    }
};

class Program final : public RemoteProgram
{
public:
    Program(std::shared_ptr<Link> link, std::uint32_t number) noexcept : link_(std::move(link)), number_(number) {}
    ~Program() override
    {
        if (link_->program != number_) return;
        link_->program = 0;
        try
        {
            link_->Send(protocol::EncodeStop(number_));
        }
        catch (std::exception const&) {}
    }

    void Send(Bytes const& message) override
    {
        if (message.size() > MaximumProgramMessage) throw std::length_error("a message for " + link_->name + " is longer than 256 MiB");
        RequireRunning();
        link_->Send(protocol::EncodeProgram(number_), message);
    }

    std::optional<Bytes> Receive(std::chrono::milliseconds patience) override
    {
        RequireRunning();
        auto const end = Clock::now() + patience;
        for (;;)
        {
            auto const left = std::chrono::ceil<std::chrono::milliseconds>(end - Clock::now());
            auto message = link_->Receive(std::max(left, 0ms));
            if (!message) return std::nullopt;
            bool const mine = link_->Understand([&] { return Take(*message); });
            if (mine) return message;
        }
    }

    std::uint64_t ArrivedBytes() const noexcept override { return link_->channel->MessageBytes(); }

private:
    void RequireRunning() const
    {
        if (link_->program != number_) link_->Lost(ended_.empty() ? "its program was stopped" : ended_);
    }

    /** @return Whether `message`, now without its header, is one of this program. */
    bool Take(Bytes& message)
    {
        MessageKind const kind = protocol::KindOf(message);
        if (kind == MessageKind::Program)
        {
            if (protocol::DecodeProgram(message) != number_) return false;
            message.erase(message.begin(), message.begin() + static_cast<std::ptrdiff_t>(protocol::ProgramHeader));
            return true;
        }
        if (kind == MessageKind::Ended)
        {
            protocol::Ended const ended = protocol::DecodeEnded(message);
            if (ended.program != number_) return false;
            link_->program = 0;
            ended_ = ended.code == 0 ? "its program ended" : "its program stopped with the code " + std::to_string(ended.code);
            if (!ended.log.empty()) ended_ += ". Its last lines:\n" + ended.log;
            link_->Lost(ended_);
        }
        if (kind != MessageKind::Status) throw protocol::MalformedMessage("the other computer says something unexpected");
        return false;
    }

    std::shared_ptr<Link> link_;
    std::uint32_t number_;
    std::string ended_;
};

class RemoteComputer final : public ConnectedComputer
{
public:
    RemoteComputer(std::unique_ptr<transport::Channel> channel, ComputerDescription description, std::string name, std::size_t threads, ProgressListener listener)
        : link_(std::make_shared<Link>()), description_(std::move(description)), threads_(std::max<std::size_t>(threads, 1))
    {
        channel->AllowMessages(MaximumProgramMessage + protocol::ProgramHeader);
        link_->channel = std::move(channel);
        link_->name = name;
        link_->listener = std::move(listener);
        description_.name = std::move(name);
    }

    ComputerDescription const& Description() const noexcept override { return description_; }
    bool Connected() const noexcept override { return !link_->channel->Closed(); }
    void Disconnect(std::string const& reason) noexcept override { link_->channel->Close(reason); }
    std::size_t Threads() const noexcept override { return threads_; }
    TrafficReport Traffic() const override { return link_->channel->Traffic(); }

    std::string Offer(fs::path const& folder, fs::path const& project, std::string const& name) override
    {
        protocol::Project offered;
        offered.name = name;
        offered.folder = project.lexically_normal() == "." ? std::string() : project.lexically_normal().generic_u8string();
        offered.manifest = ListFiles(folder);
        link_->Send(protocol::Encode(offered));
        for (;;)
        {
            // Its user may take a while to answer; the worker itself does not wait for ever.
            Bytes const message = link_->Answer(0ms);
            switch (link_->Understand([&] { return protocol::KindOf(message); }))
            {
            case MessageKind::Asking:
                link_->listener.Say("Waiting on " + link_->name + ": its user must allow '" + name + "' there.");
                break;
            case MessageKind::Missing:
                SendFiles(folder, offered.manifest, link_->Understand([&] { return protocol::DecodeMissing(message); }));
                break;
            case MessageKind::Ready: return link_->Understand([&] { return protocol::DecodeReady(message); }).key;
            case MessageKind::Refusal: link_->Refused(message);
            default: link_->channel->Close("it says something unexpected"); link_->Lost("it says something unexpected");
            }
        }
    }

    std::unique_ptr<RemoteProgram> Start(std::string const& project, std::string const& command, std::vector<std::string> const& arguments) override
    {
        if (arguments.size() > protocol::MaximumArguments
            || std::any_of(arguments.begin(), arguments.end(), [](std::string const& argument) { return argument.size() > protocol::MaximumArgument; }))
            throw std::length_error("a command for " + link_->name + " is too long");
        if (link_->program != 0) link_->Send(protocol::EncodeStop(link_->program));
        link_->program = 0;
        std::uint32_t const number = ++link_->started;
        link_->Send(protocol::Encode(protocol::Start{number, project, command, arguments, static_cast<std::uint16_t>(std::min<std::size_t>(threads_, 65535))}));
        Bytes const answer = link_->Answer(AnswerPatience);
        MessageKind const kind = link_->Understand([&] { return protocol::KindOf(answer); });
        if (kind == MessageKind::Refusal) link_->Refused(answer);
        link_->Understand([&] {
            if (kind != MessageKind::Started || protocol::DecodeProgram(answer) != number) throw protocol::MalformedMessage("it says something unexpected");
            return true;
        });
        link_->program = number;
        return std::make_unique<Program>(link_, number);
    }

private:
    void SendFiles(fs::path const& folder, protocol::Manifest const& manifest, protocol::Missing const& missing)
    {
        std::uint64_t bytes = 0;
        for (std::uint32_t const index : missing.files)
        {
            if (index >= manifest.files.size()) link_->Lost("it asks for a file that is not in the project");
            bytes += manifest.files[index].size;
        }
        if (!missing.files.empty())
            link_->listener.Say("Sending " + std::to_string(missing.files.size()) + (missing.files.size() == 1 ? " file" : " files") + " ("
                + std::to_string((bytes + 1048575) >> 20U) + " MiB) to " + link_->name + ".");
        Bytes part(protocol::MaximumFilePart);
        for (std::uint32_t const index : missing.files)
        {
            protocol::ManifestFile const& file = manifest.files[index];
            std::ifstream stream(folder / fs::u8path(file.path), std::ios::binary);
            std::uint64_t offset = 0;
            do
            {
                if (link_->listener.Stopping()) link_->Lost("stopped on request");
                std::size_t const size = static_cast<std::size_t>(std::min<std::uint64_t>(part.size(), file.size - offset));
                stream.read(reinterpret_cast<char*>(part.data()), static_cast<std::streamsize>(size));
                // The digest tells the worker when the file changed meanwhile; one that became shorter cannot even be sent.
                if (!stream || static_cast<std::size_t>(stream.gcount()) != size) throw std::runtime_error("cannot read " + file.path + " while it is sent");
                link_->Send(protocol::Encode(protocol::FilePart{index, offset, part.data(), size}));
                offset += size;
            } while (offset < file.size);
        }
    }

    std::shared_ptr<Link> link_;
    ComputerDescription description_;
    std::size_t threads_;
};

} // namespace

std::variant<protocol::Welcome, protocol::Refusal> Introduce(transport::Channel& channel, protocol::Introduction const& introduction)
{
    try
    {
        channel.Send(protocol::Encode(introduction));
        auto const answer = channel.Receive(AnswerPatience);
        if (!answer) throw ComputerLost("the other computer does not answer");
        if (protocol::KindOf(*answer) == MessageKind::Refusal) return protocol::DecodeRefusal(*answer);
        return protocol::DecodeWelcome(*answer);
    }
    catch (transport::ChannelClosed const& closed)
    {
        throw ComputerLost(closed.what());
    }
    catch (protocol::MalformedMessage const& error)
    {
        throw ComputerLost(error.what());
    }
}

std::shared_ptr<ConnectedComputer> MakeRemoteComputer(std::unique_ptr<transport::Channel> channel, ComputerDescription description, std::string name,
    std::size_t threads, ProgressListener listener)
{
    return std::make_shared<RemoteComputer>(std::move(channel), std::move(description), std::move(name), threads, std::move(listener));
}

} // namespace ppokit::distributed::coordinator

namespace ppokit::distributed {

std::string ShownText(std::string const& text)
{
    // Enough for any reason; a message may be 256 MiB long.
    constexpr std::size_t Most = 4000;
    return protocol::ShownLines(std::string_view(text).substr(0, Most));
}

} // namespace ppokit::distributed
