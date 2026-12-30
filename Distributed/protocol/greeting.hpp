// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/protocol/greeting.hpp
 * @brief What is said in the clear, before the keys: announcements and offers in UDP, then the greetings of a connection.
 * @details Anyone on the network can read and write these. Nothing is decided on them but whom to talk to: who the other
 * computer is, its code proves it next.
 */
#pragma once

#include "ppokit/distributed/bytes.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <string>

namespace ppokit::distributed::protocol {

/** @brief Two computers of another protocol do not talk. Raised with each change of a message. */
inline constexpr std::uint16_t ProtocolVersion = 1;

/** @brief The same bytes as protection::Identity and protection::Nonce, without knowing that module. */
using Identity = std::array<std::uint8_t, 16>;
using Nonce = std::array<std::uint8_t, 32>;
/** @brief Drawn again with each announcement: an offer repeats it, which only who heard it can do. */
using Tag = std::array<std::uint8_t, 8>;

/** @brief No greeting nor datagram is longer: more is refused before it is read. */
inline constexpr std::size_t MaximumGreeting = 1024;

/** @brief What a worker says of itself to whoever listens. */
struct Announcement final
{
    std::uint16_t protocol = ProtocolVersion;
    Tag tag{};
    Identity worker{};
    /** @brief Drawn with the code, public: a paired computer sees that the code was changed. */
    std::uint32_t codeSerial = 0;
    /** @brief It works for a main computer. */
    bool busy = false;
    std::uint16_t threads = 1;
    std::string name;
    std::string variant;
    std::string version;
};

/** @brief The answer of a main program that wants this worker: where it listens. */
struct Offer final
{
    std::uint16_t protocol = ProtocolVersion;
    Tag tag{};
    Identity main{};
    /** @brief Drawn by each main program: two on the same computer are two offers. */
    Tag program{};
    std::uint16_t port = 0;
};

Bytes Encode(Announcement const& announcement);
Bytes Encode(Offer const& offer);
/** @return Nothing for bytes that are not one. Those of another protocol give only `protocol`, `worker` and the texts. */
std::optional<Announcement> DecodeAnnouncement(std::uint8_t const* bytes, std::size_t size);
std::optional<Offer> DecodeOffer(std::uint8_t const* bytes, std::size_t size);

/** @brief First words of the worker, which calls. */
struct WorkerGreeting final
{
    Nonce nonce{};
    Announcement self;
};

/** @brief First words of the main computer, when it knows a code for this worker. */
struct MainGreeting final
{
    Nonce nonce{};
    Identity main{};
};

/** @brief Why a computer does not go on, in the clear: good for a message to the user, and for nothing else. */
enum class Farewell : std::uint8_t
{
    /** @brief The main computer has no code for this worker. */
    NotPaired = 1,
    /** @brief The other end does not have the same code. */
    WrongCode = 2,
    OtherProtocol = 3,
};

Bytes Encode(WorkerGreeting const& greeting);
Bytes Encode(MainGreeting const& greeting);
Bytes Encode(Farewell farewell);
/** @throws MalformedMessage */
WorkerGreeting DecodeWorkerGreeting(Bytes const& bytes);
/** @throws MalformedMessage */
MainGreeting DecodeMainGreeting(Bytes const& bytes);
/** @return Nothing when `bytes` are something else. */
std::optional<Farewell> DecodeFarewell(Bytes const& bytes);

} // namespace ppokit::distributed::protocol
