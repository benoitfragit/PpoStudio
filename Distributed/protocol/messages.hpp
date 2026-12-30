// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/protocol/messages.hpp
 * @brief What a main computer and a worker say once their channel is protected.
 * @details
 *     main                                   worker
 *     Introduction (who, what for)     ->
 *                                      <-    Welcome (its description), or Refusal
 *     Project (its files)              ->
 *                                      <-    Asking (its user is asked), Missing (which files), Ready or Refusal
 *     FilePart...                      ->
 *     Start (a command)                ->
 *                                      <-    Started or Refusal
 *     Program (a message)             <->    Program
 *                                      <-    Ended (code, last lines of its log), when it ends by itself
 *     Stop                             ->
 *     Echo                             ->
 *                                      <-    Echo
 *                                      <-    Status, to a visitor, when it changes
 * The first byte is the kind. Every Decode throws MalformedMessage for anything else than a whole message of its kind.
 */
#pragma once

#include "ppokit/distributed/bytes.hpp"
#include "ppokit/distributed/computers.hpp"
#include "protocol/greeting.hpp"
#include "protocol/manifest.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace ppokit::distributed::protocol {

enum class MessageKind : std::uint8_t
{
    Introduction = 1,
    Welcome,
    Status,
    Refusal,
    Project,
    Asking,
    Missing,
    FilePart,
    Ready,
    Start,
    Started,
    Program,
    Stop,
    Ended,
    Echo,
};

/** @brief Drawn by the worker for each main computer it meets: who holds the code cannot pass for another of them. */
using Ticket = std::array<std::uint8_t, 32>;

/** @brief What the main program came for. */
enum class Purpose : std::uint8_t
{
    /** @brief To work: one main program at a time. */
    Work = 1,
    /** @brief To be known, or to see whether the worker is there and busy. */
    Visit = 2,
};

struct Introduction final
{
    Purpose purpose = Purpose::Visit;
    /** @brief The one of the last Welcome; zeros at first. */
    Ticket ticket{};
    std::string name;
    std::string variant;
    std::string version;
};

struct Welcome final
{
    Ticket ticket{};
    std::uint32_t codeSerial = 0;
    ComputerDescription self;
};

/** @brief Told to a visitor each time it changes. */
struct Status final
{
    bool busy = false;
    std::uint16_t threads = 1;
};

/** @brief Why the worker does not do what was asked. */
enum class RefusalReason : std::uint8_t
{
    /** @brief It works for another main program. */
    Busy = 1,
    /** @brief Its user said no, or nobody is there to say yes. */
    NotAllowed = 2,
    /** @brief The project, the command or the state of this computer. */
    Impossible = 3,
    /** @brief A file did not arrive as announced. */
    Damaged = 4,
};

struct Refusal final
{
    RefusalReason reason = RefusalReason::Impossible;
    /** @brief A sentence for the user of the main computer. */
    std::string text;
};

struct Project final
{
    std::string name;
    /** @brief The folder of project.json inside the files; empty for their root. */
    std::string folder;
    Manifest manifest;
};

/** @brief The files to send, by their place in the manifest, in the order they are wanted. */
struct Missing final
{
    std::vector<std::uint32_t> files;
};

/** @brief Bytes of the file `file`: the parts of a file follow each other from its start. */
struct FilePart final
{
    std::uint32_t file = 0;
    std::uint64_t offset = 0;
    std::uint8_t const* bytes = nullptr;
    std::size_t size = 0;
};
/** @brief Contents carried by one FilePart at most. */
inline constexpr std::size_t MaximumFilePart = std::size_t{1} << 20U;

struct Ready final
{
    /** @brief What Start calls this project. */
    std::string key;
};

struct Start final
{
    /** @brief Repeated in Started, Program, Stop and Ended: what is left of a former program is recognised. */
    std::uint32_t program = 0;
    std::string project;
    std::string command;
    std::vector<std::string> arguments;
    std::uint16_t threads = 1;
};
inline constexpr std::size_t MaximumArguments = 64;
inline constexpr std::size_t MaximumArgument = 4096;

struct Ended final
{
    std::uint32_t program = 0;
    std::uint32_t code = 0;
    /** @brief The end of its error output. */
    std::string log;
};

/** @brief Answered by an Echo that carries `answer` bytes: latency and throughput. */
struct Echo final
{
    std::uint32_t answer = 0;
    std::size_t size = 0;
};
inline constexpr std::size_t MaximumEcho = std::size_t{1} << 20U;

/** @brief In front of a message of a program: the kind and the number of the program. */
inline constexpr std::size_t ProgramHeader = 5;

/** @throws MalformedMessage for an empty message or an unknown kind. */
MessageKind KindOf(Bytes const& message);
/** @brief Shown, for a log of several lines: its line ends stay. */
std::string ShownLines(std::string_view text);

Bytes Encode(Introduction const& introduction);
Bytes Encode(Welcome const& welcome);
Bytes Encode(Status const& status);
Bytes Encode(Refusal const& refusal);
Bytes Encode(Project const& project);
Bytes EncodeAsking();
Bytes Encode(Missing const& missing);
Bytes Encode(FilePart const& part);
Bytes Encode(Ready const& ready);
Bytes Encode(Start const& start);
Bytes EncodeStarted(std::uint32_t program);
/** @brief The ProgramHeader; the message of the program goes behind. */
Bytes EncodeProgram(std::uint32_t program);
Bytes EncodeStop(std::uint32_t program);
Bytes Encode(Ended const& ended);
Bytes Encode(Echo const& echo);

Introduction DecodeIntroduction(Bytes const& message);
Welcome DecodeWelcome(Bytes const& message);
Status DecodeStatus(Bytes const& message);
Refusal DecodeRefusal(Bytes const& message);
/** @brief CheckManifest and PathProblem are still to be asked. */
Project DecodeProject(Bytes const& message);
Missing DecodeMissing(Bytes const& message);
/** @brief Its bytes stay in `message`. */
FilePart DecodeFilePart(Bytes const& message);
Ready DecodeReady(Bytes const& message);
Start DecodeStart(Bytes const& message);
/** @brief Of Started, Program or Stop: which program it is about. */
std::uint32_t DecodeProgram(Bytes const& message);
Ended DecodeEnded(Bytes const& message);
Echo DecodeEcho(Bytes const& message);

} // namespace ppokit::distributed::protocol
