// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/protocol/messages.cpp
 * @brief Writing and reading the messages of a protected channel.
 */
#include "protocol/messages.hpp"

#include "protocol/wire.hpp"

namespace ppokit::distributed::protocol {
namespace {

constexpr std::size_t MaximumName = 100;
constexpr std::size_t MaximumWord = 100;
constexpr std::size_t MaximumSentence = 1000;
constexpr std::size_t MaximumLog = 60000;

WireWriter Begin(MessageKind kind)
{
    WireWriter writer;
    writer.Number(static_cast<std::uint8_t>(kind));
    return writer;
}

WireReader Read(Bytes const& message, MessageKind kind)
{
    if (KindOf(message) != kind) throw MalformedMessage("the other computer says something unexpected");
    return {message.data() + 1, message.size() - 1};
}

std::string Name(WireReader& reader) { return Shown(reader.Text(MaximumName), MaximumName); }
std::string Word(WireReader& reader) { return Shown(reader.Text(MaximumWord), MaximumWord); }

/** @brief `text` for a log of several lines: its line ends stay. */
std::string ShownLines(std::string_view text)
{
    std::string shown;
    for (std::size_t start = 0;;)
    {
        std::size_t const end = text.find('\n', start);
        std::string_view line = text.substr(start, end == std::string_view::npos ? end : end - start);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        shown += Shown(line, MaximumLog);
        if (end == std::string_view::npos) return shown;
        shown += '\n';
        start = end + 1;
    }
}

} // namespace

MessageKind KindOf(Bytes const& message)
{
    if (message.empty() || message[0] < static_cast<std::uint8_t>(MessageKind::Introduction) || message[0] > static_cast<std::uint8_t>(MessageKind::Echo))
        throw MalformedMessage("the other computer says something unknown");
    return static_cast<MessageKind>(message[0]);
}

Bytes Encode(Introduction const& introduction)
{
    WireWriter writer = Begin(MessageKind::Introduction);
    writer.Number(static_cast<std::uint8_t>(introduction.purpose)).Raw(introduction.ticket);
    writer.Text(introduction.name, MaximumName).Text(introduction.variant, MaximumWord).Text(introduction.version, MaximumWord);
    return writer.Take();
}

Introduction DecodeIntroduction(Bytes const& message)
{
    WireReader reader = Read(message, MessageKind::Introduction);
    Introduction introduction;
    std::uint8_t const purpose = reader.Number<std::uint8_t>();
    if (purpose != static_cast<std::uint8_t>(Purpose::Work) && purpose != static_cast<std::uint8_t>(Purpose::Visit))
        throw MalformedMessage("the other computer wants something unknown");
    introduction.purpose = static_cast<Purpose>(purpose);
    introduction.ticket = reader.Raw<32>();
    introduction.name = Name(reader);
    introduction.variant = Word(reader);
    introduction.version = Word(reader);
    reader.End();
    return introduction;
}

Bytes Encode(Welcome const& welcome)
{
    ComputerDescription const& self = welcome.self;
    WireWriter writer = Begin(MessageKind::Welcome);
    writer.Raw(welcome.ticket).Number(welcome.codeSerial).Text(self.id, 32).Text(self.name, MaximumName);
    writer.Text(self.system, MaximumWord).Text(self.processor, MaximumWord).Text(self.variant, MaximumWord).Text(self.version, MaximumWord);
    writer.Number(static_cast<std::uint16_t>(std::min<std::size_t>(self.threads, 65535))).Number(self.memoryBytes);
    return writer.Take();
}

Welcome DecodeWelcome(Bytes const& message)
{
    WireReader reader = Read(message, MessageKind::Welcome);
    Welcome welcome;
    ComputerDescription& self = welcome.self;
    welcome.ticket = reader.Raw<32>();
    welcome.codeSerial = reader.Number<std::uint32_t>();
    self.id = reader.Text(32);
    Identity id;
    if (!FromHex(self.id, id)) throw MalformedMessage("the other computer has no identity");
    self.name = Name(reader);
    self.system = Word(reader);
    self.processor = Word(reader);
    self.variant = Word(reader);
    self.version = Word(reader);
    self.threads = std::max<std::size_t>(reader.Number<std::uint16_t>(), 1);
    self.memoryBytes = reader.Number<std::uint64_t>();
    reader.End();
    return welcome;
}

Bytes Encode(Status const& status)
{
    return Begin(MessageKind::Status).Number(static_cast<std::uint8_t>(status.busy)).Number(status.threads).Take();
}

Status DecodeStatus(Bytes const& message)
{
    WireReader reader = Read(message, MessageKind::Status);
    Status status;
    status.busy = reader.Flag();
    status.threads = reader.Number<std::uint16_t>();
    reader.End();
    return status;
}

Bytes Encode(Refusal const& refusal)
{
    return Begin(MessageKind::Refusal).Number(static_cast<std::uint8_t>(refusal.reason)).Text(refusal.text, MaximumSentence).Take();
}

Refusal DecodeRefusal(Bytes const& message)
{
    WireReader reader = Read(message, MessageKind::Refusal);
    Refusal refusal;
    std::uint8_t const reason = reader.Number<std::uint8_t>();
    if (reason < static_cast<std::uint8_t>(RefusalReason::Busy) || reason > static_cast<std::uint8_t>(RefusalReason::Damaged))
        throw MalformedMessage("the other computer refuses without a known reason");
    refusal.reason = static_cast<RefusalReason>(reason);
    refusal.text = Shown(reader.Text(MaximumSentence), MaximumSentence);
    reader.End();
    return refusal;
}

Bytes Encode(Project const& project)
{
    WireWriter writer = Begin(MessageKind::Project);
    writer.Text(project.name, MaximumName).Text(project.folder);
    Write(writer, project.manifest);
    return writer.Take();
}

Project DecodeProject(Bytes const& message)
{
    WireReader reader = Read(message, MessageKind::Project);
    Project project;
    project.name = Name(reader);
    project.folder = reader.Text(MaximumPath);
    project.manifest = ReadManifest(reader);
    reader.End();
    return project;
}

Bytes EncodeAsking() { return Begin(MessageKind::Asking).Take(); }

Bytes Encode(Missing const& missing)
{
    WireWriter writer = Begin(MessageKind::Missing);
    writer.Number(static_cast<std::uint32_t>(missing.files.size()));
    for (std::uint32_t const file : missing.files) writer.Number(file);
    return writer.Take();
}

Missing DecodeMissing(Bytes const& message)
{
    WireReader reader = Read(message, MessageKind::Missing);
    Missing missing;
    std::size_t const count = reader.Number<std::uint32_t>();
    if (count != reader.Left() / 4) throw MalformedMessage("a list of files of the other computer is cut");
    missing.files.reserve(count);
    for (std::size_t index = 0; index < count; ++index) missing.files.push_back(reader.Number<std::uint32_t>());
    reader.End();
    return missing;
}

Bytes Encode(FilePart const& part)
{
    return Begin(MessageKind::FilePart).Number(part.file).Number(part.offset).Raw(part.bytes, part.size).Take();
}

FilePart DecodeFilePart(Bytes const& message)
{
    WireReader reader = Read(message, MessageKind::FilePart);
    FilePart part;
    part.file = reader.Number<std::uint32_t>();
    part.offset = reader.Number<std::uint64_t>();
    part.size = reader.Left();
    if (part.size > MaximumFilePart) throw MalformedMessage("a part of a file of the other computer is too long");
    part.bytes = reader.Raw(part.size);
    return part;
}

Bytes Encode(Ready const& ready) { return Begin(MessageKind::Ready).Text(ready.key, MaximumWord).Take(); }

Ready DecodeReady(Bytes const& message)
{
    WireReader reader = Read(message, MessageKind::Ready);
    Ready ready{reader.Text(MaximumWord)};
    reader.End();
    return ready;
}

Bytes Encode(Start const& start)
{
    WireWriter writer = Begin(MessageKind::Start);
    writer.Number(start.program).Text(start.project, MaximumWord).Text(start.command, MaximumWord).Number(start.threads);
    writer.Number(static_cast<std::uint16_t>(start.arguments.size()));
    for (std::string const& argument : start.arguments) writer.Text(argument);
    return writer.Take();
}

Start DecodeStart(Bytes const& message)
{
    WireReader reader = Read(message, MessageKind::Start);
    Start start;
    start.program = reader.Number<std::uint32_t>();
    start.project = reader.Text(MaximumWord);
    start.command = reader.Text(MaximumWord);
    start.threads = reader.Number<std::uint16_t>();
    std::size_t const count = reader.Number<std::uint16_t>();
    if (count > MaximumArguments) throw MalformedMessage("a command of the other computer has too many arguments");
    for (std::size_t index = 0; index < count; ++index)
    {
        start.arguments.push_back(reader.Text(MaximumArgument));
        std::string const& argument = start.arguments.back();
        std::uint32_t character = 0;
        for (std::size_t at = 0; at < argument.size();)
            if (!NextCharacter(argument, at, character) || character == 0) throw MalformedMessage("an argument of the other computer is not a text");
    }
    reader.End();
    return start;
}

Bytes EncodeStarted(std::uint32_t program) { return Begin(MessageKind::Started).Number(program).Take(); }
Bytes EncodeProgram(std::uint32_t program) { return Begin(MessageKind::Program).Number(program).Take(); }
Bytes EncodeStop(std::uint32_t program) { return Begin(MessageKind::Stop).Number(program).Take(); }

std::uint32_t DecodeProgram(Bytes const& message)
{
    MessageKind const kind = KindOf(message);
    if (kind != MessageKind::Started && kind != MessageKind::Program && kind != MessageKind::Stop)
        throw MalformedMessage("the other computer says something unexpected");
    WireReader reader(message.data() + 1, message.size() - 1);
    std::uint32_t const program = reader.Number<std::uint32_t>();
    if (kind != MessageKind::Program) reader.End();
    return program;
}

Bytes Encode(Ended const& ended)
{
    std::string_view log = ended.log;
    if (log.size() > MaximumLog) log.remove_prefix(log.size() - MaximumLog);
    return Begin(MessageKind::Ended).Number(ended.program).Number(ended.code).Text(log).Take();
}

Ended DecodeEnded(Bytes const& message)
{
    WireReader reader = Read(message, MessageKind::Ended);
    Ended ended;
    ended.program = reader.Number<std::uint32_t>();
    ended.code = reader.Number<std::uint32_t>();
    ended.log = ShownLines(reader.Text(MaximumLog));
    reader.End();
    return ended;
}

Bytes Encode(Echo const& echo)
{
    Bytes const contents(echo.size, std::uint8_t{0x5A});
    return Begin(MessageKind::Echo).Number(echo.answer).Raw(contents.data(), contents.size()).Take();
}

Echo DecodeEcho(Bytes const& message)
{
    WireReader reader = Read(message, MessageKind::Echo);
    Echo echo;
    echo.answer = reader.Number<std::uint32_t>();
    echo.size = reader.Left();
    if (echo.answer > MaximumEcho || echo.size > MaximumEcho) throw MalformedMessage("an echo of the other computer is too long");
    return echo;
}

} // namespace ppokit::distributed::protocol
