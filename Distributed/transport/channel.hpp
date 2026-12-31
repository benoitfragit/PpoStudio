// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/transport/channel.hpp
 * @brief Whole messages between two computers that proved to each other that they know the same code.
 * @details On the stream, everything is a frame: its size on four bytes, compared with the largest one allowed before
 * anything is read, then its bytes. Two greetings go in the clear (protocol/greeting.hpp), then every frame is a sealed
 * record of at most 64 KiB. A long message is cut in records, so that no computer holds more than it asked for.
 *
 * A record that does not open, or that says something impossible, ends the channel: nothing is repaired. A computer that
 * says nothing for `silence` is lost: each one sends a small record when it has nothing else to say.
 */
#pragma once

#include "ppokit/distributed/computers.hpp"
#include "protection/protection.hpp"
#include "protocol/greeting.hpp"
#include "transport/byte_stream.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

namespace ppokit::distributed::transport {

/** @brief The channel is over; what() is a sentence for the user. */
class ChannelClosed final : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

/** @brief The two computers do not agree to talk. */
class HandshakeFailed final : public std::runtime_error
{
public:
    explicit HandshakeFailed(std::string const& message, std::optional<protocol::Farewell> said = std::nullopt)
        : std::runtime_error(message), farewell(said) {}
    /** @brief What the other computer said when it left; anyone could have written it. */
    std::optional<protocol::Farewell> farewell;
};

struct ChannelSettings final
{
    /** @brief The whole handshake must end within it. */
    std::chrono::milliseconds handshake{5000};
    /** @brief A computer that has nothing to say says so that often. */
    std::chrono::milliseconds heartbeat{3000};
    /** @brief A computer that says nothing for so long is lost: unplugged, frozen or asleep. */
    std::chrono::milliseconds silence{15000};
    /** @brief Until AllowMessages: enough to say who one is. */
    std::size_t firstMessages = std::size_t{64} << 10U;
    /** @brief Messages received and not yet taken: beyond, the other computer waits. */
    std::size_t queued = std::size_t{512} << 20U;
};

/** @brief Any thread may send; one at a time may receive. */
class Channel final
{
public:
    /** @brief After the handshake (Call, Answer). */
    Channel(std::unique_ptr<ByteStream> stream, std::unique_ptr<protection::Session> session, ChannelSettings const& settings);
    /** @brief Says goodbye when it can be said at once, then closes. */
    ~Channel();
    Channel(Channel const&) = delete;
    Channel& operator=(Channel const&) = delete;

    /**
     * @brief Sends `head` then `body` as one message, which is not empty; returns once the last byte is given to the stream.
     * @throws ChannelClosed
     */
    void Send(Bytes const& head, Bytes const& body = {});

    /**
     * @brief The next message; nothing when `patience` ran out.
     * @throws ChannelClosed once the channel is over and every message it had received was taken.
     */
    std::optional<Bytes> Receive(std::chrono::milliseconds patience);

    /** @brief From now on, messages of at most `size` bytes are accepted. */
    void AllowMessages(std::size_t size) noexcept { largest_ = size; }

    /** @brief Ends the channel: who waits on it is told `reason`. Any thread. */
    void Close(std::string const& reason) noexcept;
    bool Closed() const noexcept { return closed_; }
    TrafficReport Traffic() const noexcept;
    /** @brief Of the messages received, whole or not yet: what keeps the channel alive does not count. */
    std::uint64_t MessageBytes() const noexcept { return messageBytes_; }

private:
    enum class Record : std::uint8_t;

    void ReadRecords();
    void KeepAlive();
    void SendRecord(Record kind, std::uint8_t const* first, std::size_t firstSize, std::uint8_t const* second, std::size_t secondSize);
    /** @brief Reads the message `record` belongs to. @return False when the other computer left. */
    bool TakeRecord(Bytes const& record);

    std::unique_ptr<ByteStream> stream_;
    std::unique_ptr<protection::Session> session_;
    ChannelSettings settings_;
    std::atomic<std::size_t> largest_;
    std::atomic<bool> closed_{false};
    std::atomic<std::uint64_t> sent_{0};
    std::atomic<std::uint64_t> received_{0};
    std::atomic<std::uint64_t> messageBytes_{0};
    std::atomic<std::int64_t> latency_{0};

    std::timed_mutex sending_;
    Bytes plain_;
    Bytes frame_;

    std::mutex mutex_;
    std::condition_variable changed_;
    std::string reason_;
    std::deque<Bytes> messages_;
    std::size_t queued_ = 0;
    std::optional<std::uint32_t> pong_;
    std::uint32_t pinged_ = 0;
    std::chrono::steady_clock::time_point pingedAt_{};

    // Of the reading thread alone.
    Bytes partial_;
    std::size_t expected_ = 0;

    std::thread reader_;
    std::thread keeper_;
};

/** @brief A worker that calls, and how it presents itself. */
struct Caller final
{
    protocol::Announcement self;
    protection::PairingCode code;
};

/** @brief A channel, and who is at the other end: its code proved it. */
template<typename Peer>
struct Reached final
{
    std::unique_ptr<Channel> channel;
    Peer peer;
};

/**
 * @brief The worker's half of the handshake, on a connection it made.
 * @throws HandshakeFailed; StreamClosed
 */
Reached<protocol::Identity> Call(std::unique_ptr<ByteStream> stream, Caller const& caller, protection::Protection const& protection,
    ChannelSettings const& settings);

/** @brief The code a main computer knows for the worker that presents itself so; nothing when it knows none. */
using CodeFor = std::function<std::optional<protection::PairingCode>(protocol::Announcement const&)>;

/**
 * @brief The main computer's half, on a connection it accepted.
 * @param seen Told what the worker says of itself, true or not, before anything is proved.
 * @throws HandshakeFailed; StreamClosed
 */
Reached<protocol::Announcement> Answer(std::unique_ptr<ByteStream> stream, protocol::Identity const& main, CodeFor const& codeFor,
    std::function<void(protocol::Announcement const&)> const& seen, protection::Protection const& protection, ChannelSettings const& settings);

} // namespace ppokit::distributed::transport
