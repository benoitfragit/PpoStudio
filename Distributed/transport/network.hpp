// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/transport/network.hpp
 * @brief The sockets of the work on several computers: TCP for the messages, UDP to find each other. IPv4.
 */
#pragma once

#include "ppokit/distributed/bytes.hpp"
#include "transport/byte_stream.hpp"

#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::distributed::transport {

/**
 * @brief The ports tried by a main program, in UDP and in TCP: the first that is free for both. So four main programs of a
 * computer can work with others at the same time (Studio, which watches them, is one).
 */
inline constexpr std::uint16_t FirstPort = 47810;
inline constexpr std::uint16_t Ports = 4;

/** @brief Where to look for the other computers. */
struct NetworkSettings final
{
    std::uint16_t firstPort = FirstPort;
    /** @brief Only the programs of this computer: 127.0.0.1 is the only address listened on, and announced to. */
    bool loopback = false;
};

/**
 * @brief The settings of this program: all the networks, unless PPOKIT_COMPUTERS_LOOPBACK gives a first port; the programs of
 * this computer then only see each other, on that port and the three next. For the tests, that must not meet other computers.
 * @throws std::runtime_error for a value that is not a port.
 */
NetworkSettings NetworkFromEnvironment();

struct Endpoint final
{
    /** @brief 192.168.1.20 is 0xC0A80114. */
    std::uint32_t address = 0;
    std::uint16_t port = 0;
};

std::string AddressText(std::uint32_t address);
/** @brief Four numbers with dots, spaces around allowed. */
std::optional<std::uint32_t> ParseAddress(std::string const& text);

/** @brief The IPv4 networks this computer is on, without the loopback; none when the system does not say. */
struct LocalNetwork final
{
    std::uint32_t address = 0;
    std::uint32_t broadcast = 0;
};
std::vector<LocalNetwork> LocalNetworks();

/** @brief Datagrams from anywhere, to anywhere, also to a whole network. */
class DatagramSocket final
{
public:
    /** @param port 0 for any. @throws std::runtime_error when it is taken. */
    explicit DatagramSocket(std::uint16_t port, bool loopback);
    ~DatagramSocket();
    DatagramSocket(DatagramSocket const&) = delete;
    DatagramSocket& operator=(DatagramSocket const&) = delete;

    /** @brief A datagram that cannot leave is lost, as any may be. */
    void Send(Bytes const& datagram, Endpoint const& to) noexcept;

    struct Received final
    {
        Bytes datagram;
        Endpoint from;
    };
    /** @brief The next one of at most MaximumGreeting bytes; nothing when `patience` ran out. */
    std::optional<Received> Receive(std::chrono::milliseconds patience);

private:
    std::intptr_t socket_;
};

/** @brief The connections that arrive on a port. */
class StreamListener final
{
public:
    /** @throws std::runtime_error when the port is taken. */
    StreamListener(std::uint16_t port, bool loopback);
    ~StreamListener();
    StreamListener(StreamListener const&) = delete;
    StreamListener& operator=(StreamListener const&) = delete;

    struct Accepted final
    {
        std::unique_ptr<ByteStream> stream;
        Endpoint from;
    };
    std::optional<Accepted> Accept(std::chrono::milliseconds patience);

private:
    std::intptr_t socket_;
};

/** @throws StreamClosed when nobody answers there within `patience`. */
std::unique_ptr<ByteStream> Connect(Endpoint const& to, std::chrono::milliseconds patience);

} // namespace ppokit::distributed::transport
