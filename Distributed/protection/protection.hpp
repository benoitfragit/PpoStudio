// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/protection/protection.hpp
 * @brief A channel that only two computers that know the same code can read and write.
 * @details The interface is ours, and its one implementation in the programs is sodium_protection.cpp: replacing
 * libsodium is writing that file again. The tests of the transport use another one, which no program links.
 *
 * What it promises: a message that was changed, cut, repeated, sent back to its author, put in another order or taken from
 * another session does not open. What it does not: hide the number and the size of the messages, nor protect a recorded
 * session from someone who learns the code later.
 */
#pragma once

#include "ppokit/distributed/bytes.hpp"
#include "protection/pairing_code.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace ppokit::distributed::protection {

/** @brief The stable identity of a computer. Public. */
using Identity = std::array<std::uint8_t, 16>;
/** @brief Drawn by each computer for each session: two sessions never share a key. Public. */
using Nonce = std::array<std::uint8_t, 32>;

/** @brief Which end of the channel this program is: each direction has its own key. */
enum class Side : std::uint8_t { Main, Worker };

/** @brief What both ends must agree on for their keys to be the same. */
struct SessionTerms final
{
    PairingCode code;
    Side side = Side::Main;
    /** @brief Version of the protocol: another one gives other keys. */
    std::uint16_t protocol = 0;
    Identity main{};
    Identity worker{};
    Nonce mainNonce{};
    Nonce workerNonce{};
};

/** @brief The two directions of a channel. One thread may seal while another opens. */
class Session
{
public:
    virtual ~Session() = default;

    /** @brief What sealing adds at most to a message; the first one adds the most. */
    virtual std::size_t Overhead() const noexcept = 0;

    /** @brief Appends the sealed form of a message to `sealed`. To be opened in the order they were sealed. */
    virtual void Seal(std::uint8_t const* message, std::size_t size, Bytes& sealed) = 0;

    /**
     * @brief Replaces `message` by what the other end sealed.
     * @return False when it is not its next message, whatever the reason: the channel is then to be closed, and
     *         nothing opens any more.
     */
    virtual bool Open(std::uint8_t const* sealed, std::size_t size, Bytes& message) = 0;
};

/** @brief Random numbers nobody can guess, and sessions. Any thread may use it. */
class Protection
{
public:
    virtual ~Protection() = default;
    virtual void Random(std::uint8_t* bytes, std::size_t count) const = 0;
    virtual std::unique_ptr<Session> OpenSession(SessionTerms const& terms) const = 0;

    template<std::size_t Size>
    std::array<std::uint8_t, Size> Random() const
    {
        std::array<std::uint8_t, Size> bytes{};
        Random(bytes.data(), bytes.size());
        return bytes;
    }
    PairingCode NewCode() const { return PairingCode(Random<PairingCode::RandomBytes>()); }
};

/**
 * @brief The protection of the programs: BLAKE2b for the keys, XChaCha20-Poly1305 (crypto_secretstream) for the messages.
 * @throws std::runtime_error when libsodium cannot start.
 */
Protection const& SodiumProtection();

} // namespace ppokit::distributed::protection
