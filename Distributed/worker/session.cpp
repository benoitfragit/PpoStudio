// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/worker/session.cpp
 * @brief Projects, permissions and programs, in the order the main program asks.
 */
#include "worker/session.hpp"

#include "host/this_computer.hpp"
#include "worker/code_digest.hpp"
#include "worker/job_program.hpp"

#include <algorithm>
#include <array>
#include <string_view>

namespace ppokit::distributed::worker {
namespace {

using namespace std::chrono_literals;
using protocol::MessageKind;
using protocol::Refusal;
using protocol::RefusalReason;

/** @brief Longest message before a project is accepted: a manifest of 20000 files. */
constexpr std::size_t BeforeProject = std::size_t{8} << 20U;

/** @brief Says no, and goes on. */
class Refused final : public std::runtime_error
{
public:
    Refused(RefusalReason why, std::string const& text) : std::runtime_error(text), reason(why) {}
    RefusalReason reason;
};

class Session final
{
public:
    Session(transport::Channel& channel, protocol::Identity const& main, Workshop const& workshop) : channel_(channel), main_(main), workshop_(workshop) {}

    void Run(std::function<void(std::string const&)> const& met)
    {
        auto const first = channel_.Receive(10s);
        if (!first) return channel_.Close("the main computer does not say what it wants");
        protocol::Introduction const introduction = protocol::DecodeIntroduction(*first);
        name_ = introduction.name;
        if (name_.empty()) name_ = "A computer without a name";
        if (met) met(name_);
        if (introduction.purpose == protocol::Purpose::Work)
        {
            job_ = workshop_.desk.Take(name_);
            if (!job_)
            {
                Refuse(RefusalReason::Busy, "it already helps another main program");
                // It leaves once it has read this.
                channel_.Receive(2s);
                return;
            }
        }
        protocol::Welcome welcome;
        welcome.ticket = workshop_.notebook.Meet(main_, introduction.ticket);
        welcome.codeSerial = workshop_.notebook.CodeSerial();
        welcome.self = host::Describe();
        welcome.self.id = protocol::Hex(workshop_.notebook.Id());
        welcome.self.name = workshop_.notebook.Name();
        welcome.self.threads = workshop_.Threads();
        channel_.AllowMessages(job_ ? BeforeProject : protocol::MaximumEcho + 64);
        channel_.Send(protocol::Encode(welcome));
        for (;;)
        {
            auto const message = channel_.Receive(250ms);
            if (message) Answer(*message);
            else if (!job_) TellStatus();
        }
    }

private:
    void Refuse(RefusalReason reason, std::string const& text) { channel_.Send(protocol::Encode(Refusal{reason, text})); }

    void TellStatus()
    {
        protocol::Status status;
        status.busy = workshop_.desk.Now().busy;
        status.threads = static_cast<std::uint16_t>(workshop_.Threads());
        if (told_ && status.busy == last_.busy && status.threads == last_.threads) return;
        channel_.Send(protocol::Encode(status));
        last_ = status;
        told_ = true;
    }

    void Answer(Bytes const& message)
    {
        try
        {
            MessageKind const kind = protocol::KindOf(message);
            if (kind == MessageKind::Echo) return Echo(protocol::DecodeEcho(message));
            if (!job_) throw protocol::MalformedMessage("a visitor asks for work");
            switch (kind)
            {
            case MessageKind::Project: return Receive(protocol::DecodeProject(message));
            case MessageKind::Start: return Start(protocol::DecodeStart(message));
            case MessageKind::Program: return Forward(message);
            case MessageKind::Stop:
                if (program_ && program_->Number() == protocol::DecodeProgram(message)) program_.reset();
                return;
            default: throw protocol::MalformedMessage("the main computer says something unexpected");
            }
        }
        catch (Refused const& refused)
        {
            Refuse(refused.reason, refused.what());
        }
    }

    void Echo(protocol::Echo const& asked)
    {
        if (asked.answer > protocol::MaximumEcho) throw protocol::MalformedMessage("an echo is too long");
        protocol::Echo echo;
        echo.size = asked.answer;
        channel_.Send(protocol::Encode(echo));
    }

    void Forward(Bytes const& message)
    {
        // For a former program: it ended while this was on its way.
        if (!program_ || protocol::DecodeProgram(message) != program_->Number()) return;
        program_->Give(Bytes(message.begin() + static_cast<std::ptrdiff_t>(protocol::ProgramHeader), message.end()));
    }

    void Receive(protocol::Project const& project)
    {
        program_.reset();
        ready_.clear();
        channel_.AllowMessages(BeforeProject);
        std::string const& name = project.name;
        if (name.empty()) throw Refused(RefusalReason::Impossible, "the project has no name");
        if (!project.folder.empty())
        {
            std::string const problem = protocol::PathProblem(project.folder);
            if (!problem.empty()) throw Refused(RefusalReason::Impossible, "the folder of the project is refused: " + problem);
        }
        try
        {
            protocol::CheckManifest(project.manifest, {});
            bool const always = workshop_.desk.Asked() == Permission::Always;
            auto grant = workshop_.notebook.Find(main_, name);
            // Before anything is written here: who was never allowed anything fills no disk.
            bool alwaysAllowed = grant && grant->always;
            bool fresh = false;
            if (!always && !grant)
            {
                alwaysAllowed = Ask(name, false) == Decision::AllowAlways;
                fresh = true;
            }
            auto arrival = workshop_.store.Begin(main_, name, project.manifest);
            if (!arrival->Missing().empty()) channel_.Send(protocol::Encode(protocol::Missing{arrival->Missing()}));
            while (!arrival->Complete())
            {
                auto const part = channel_.Receive(60s);
                if (!part) throw DamagedProject("the files of the project stopped arriving");
                arrival->Take(protocol::DecodeFilePart(*part));
            }
            std::string const key = workshop_.store.Finish(std::move(arrival));
            std::string const code = CodeDigest(project.manifest, workshop_.store.Files(key));
            if (!always)
            {
                bool const changed = !fresh && !alwaysAllowed && grant->code != code;
                if (changed) alwaysAllowed = AskAgain(name, key) == Decision::AllowAlways;
                if (fresh || changed) workshop_.notebook.Allow(main_, {name, code, alwaysAllowed});
            }
            folder_ = project.folder;
            ready_ = key;
            job_->Show(name);
            channel_.AllowMessages(MaximumProgramMessage + protocol::ProgramHeader);
            channel_.Send(protocol::Encode(protocol::Ready{key}));
        }
        catch (protocol::ManifestRefused const& refused)
        {
            throw Refused(RefusalReason::Impossible, std::string("the project is refused: ") + refused.what());
        }
        catch (DamagedProject const& damaged)
        {
            Abandon(RefusalReason::Damaged, damaged.what());
        }
        catch (StoreFull const& full)
        {
            Abandon(RefusalReason::Impossible, full.what());
        }
        catch (std::filesystem::filesystem_error const& error)
        {
            Abandon(RefusalReason::Impossible, "its disk cannot be used: " + error.code().message());
        }
    }

    /** @brief Says why, and ends the connection: parts of files may still be on their way, which nothing would tell from an answer. */
    void Abandon(RefusalReason reason, std::string const& text)
    {
        Refuse(reason, text);
        while (channel_.Receive(2s)) {}
        channel_.Close(text);
    }

    /** @throws Refused unless the user allows it. */
    Decision Ask(std::string const& project, bool changed)
    {
        std::string const here = workshop_.notebook.Name();
        if (workshop_.desk.Asked() == Permission::Nobody)
            throw Refused(RefusalReason::NotAllowed, "nobody can be asked there whether '" + project + "' may run: start ppokit-worker in a terminal or with its "
                "window, or with --allow-project always");
        channel_.Send(protocol::EncodeAsking());
        Question question;
        question.main = name_;
        question.project = project;
        question.changed = changed;
        auto const decision = workshop_.desk.Ask(main_, question, [this] { return channel_.Closed(); });
        if (!decision) throw Refused(RefusalReason::NotAllowed, "nobody answered the question about '" + project + "'");
        if (*decision == Decision::Refuse) throw Refused(RefusalReason::NotAllowed, "its user did not allow '" + project + "'");
        return *decision;
    }

    /** @brief The programs of `project` changed; they do not stay here when they are refused. */
    Decision AskAgain(std::string const& project, std::string const& key)
    {
        try
        {
            return Ask(project, true);
        }
        catch (Refused const&)
        {
            workshop_.store.Discard(key);
            throw;
        }
    }

    void Start(protocol::Start const& start)
    {
        program_.reset();
        if (ready_.empty() || start.project != ready_) throw Refused(RefusalReason::Impossible, "it does not hold this project");
        if (!IsServedCommand(start.command)) throw Refused(RefusalReason::Impossible, "it does not start '" + protocol::Shown(start.command) + "' for another computer");
        for (std::string const& argument : start.arguments)
            if (argument.compare(0, 9, "--project") == 0 || argument.compare(0, 9, "--threads") == 0 || argument.find('\0') != std::string::npos)
                throw Refused(RefusalReason::Impossible, "it chooses the project and the threads itself");
        std::error_code error;
        if (!std::filesystem::is_regular_file(workshop_.program, error))
            throw Refused(RefusalReason::Impossible, workshop_.program.filename().u8string() + " is not beside its ppokit-worker: install PPOStudio there again");
        std::uint64_t const memory = host::FreeMemory();
        if (memory != 0 && memory < workshop_.freeMemory) throw Refused(RefusalReason::Impossible, "it has almost no memory left: close programs there");

        JobProgram::Command command;
        command.program = workshop_.program;
        command.folder = workshop_.store.Work(ready_);
        command.log = workshop_.notebook.Folder() / "last-program.log";
        std::size_t const threads = std::clamp<std::size_t>(start.threads, 1, workshop_.Threads());
        command.arguments = {start.command, "--project", (workshop_.store.Files(ready_) / std::filesystem::u8path(folder_)).u8string(), "--threads",
            std::to_string(threads)};
        command.arguments.insert(command.arguments.end(), start.arguments.begin(), start.arguments.end());
        // Before the program can say anything.
        channel_.Send(protocol::EncodeStarted(start.program));
        try
        {
            program_ = std::make_unique<JobProgram>(command, start.program, channel_);
        }
        catch (std::runtime_error const& problem)
        {
            channel_.Send(protocol::Encode(protocol::Ended{start.program, 1, problem.what()}));
        }
    }

    transport::Channel& channel_;
    protocol::Identity main_;
    Workshop const& workshop_;
    std::string name_;
    std::unique_ptr<Desk::Job> job_;
    protocol::Status last_;
    bool told_ = false;
    /** @brief The project that may run, and its folder inside; empty before. */
    std::string ready_;
    std::string folder_;
    /** @brief Before the place is free again, the program is dead. */
    std::unique_ptr<JobProgram> program_;
};

} // namespace

bool IsServedCommand(std::string const& command) noexcept
{
    constexpr std::array<std::string_view, 3> Commands{"serve-episodes", "serve-collection", "serve-trial"};
    return std::find(Commands.begin(), Commands.end(), command) != Commands.end();
}

std::size_t Workshop::Threads() const
{
    std::size_t const lent = notebook.Threads();
    return std::min(lent == 0 ? host::Processors() : lent, host::Processors());
}

void Serve(transport::Channel& channel, protocol::Identity const& main, Workshop const& workshop, std::function<void(std::string const&)> const& met)
{
    try
    {
        Session(channel, main, workshop).Run(met);
    }
    catch (transport::ChannelClosed const&)
    {
        // The usual end.
    }
    catch (std::exception const& error)
    {
        channel.Close(error.what());
    }
}

} // namespace ppokit::distributed::worker
