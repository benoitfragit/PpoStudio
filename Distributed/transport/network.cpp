// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/transport/network.cpp
 * @brief IPv4 sockets of Windows and of Linux behind the same few calls.
 * @details Every socket is non-blocking, and every wait is cut in short ones: a stream closed by another thread is
 * noticed without closing a socket that is being used. What the sockets listen on: every address of the computer, since it may
 * have a cable and a Wi-Fi, or 127.0.0.1 alone.
 */
#include "transport/network.hpp"

#include "protocol/greeting.hpp"
#include "socket_platform.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <system_error>
#include <thread>

#if !defined(_WIN32)
#include <cerrno>
#include <ifaddrs.h>
#include <net/if.h>
#include <netinet/tcp.h>
#include <poll.h>
#endif

namespace ppokit::distributed::transport {
namespace {

using live::CloseSocket;
using live::Native;
using live::NoSocket;
using Clock = std::chrono::steady_clock;

/** @brief The longest wait without a look at what another thread may have asked. */
constexpr std::chrono::milliseconds Slice{100};

int LastError() noexcept
{
#if defined(_WIN32)
    return WSAGetLastError();
#else
    return errno;
#endif
}

/** @brief The error that says "not now". */
bool WouldBlock(int error) noexcept
{
#if defined(_WIN32)
    return error == WSAEWOULDBLOCK;
#else
    return error == EAGAIN || error == EWOULDBLOCK || error == EINTR || error == EINPROGRESS;
#endif
}

std::string Reason(int error) { return std::system_category().message(error); }

/** @brief Waits at most a Slice until the socket can be read, or written; true also when it failed. */
bool Wait(std::intptr_t socket, bool write, std::chrono::milliseconds patience) noexcept
{
    int const milliseconds = static_cast<int>(std::max<std::int64_t>(0, std::min(patience, Slice).count()));
#if defined(_WIN32)
    // WSAPoll of older Windows never tells that a connection failed; select does, and holds any socket there.
    fd_set wanted;
    fd_set failed;
    FD_ZERO(&wanted);
    FD_ZERO(&failed);
    FD_SET(Native(socket), &wanted);
    FD_SET(Native(socket), &failed);
    timeval const time{0, milliseconds * 1000};
    return select(0, write ? nullptr : &wanted, write ? &wanted : nullptr, &failed, &time) != 0;
#else
    pollfd descriptor{Native(socket), static_cast<short>(write ? POLLOUT : POLLIN), 0};
    return ::poll(&descriptor, 1, milliseconds) > 0;
#endif
}

sockaddr_in Address(std::uint32_t address, std::uint16_t port) noexcept
{
    sockaddr_in native = live::Loopback(port);
    native.sin_addr.s_addr = htonl(address);
    return native;
}

Endpoint From(sockaddr_in const& address) noexcept { return {ntohl(address.sin_addr.s_addr), ntohs(address.sin_port)}; }

/** @brief A non-blocking socket that no program started later inherits. */
std::intptr_t Open(int type, int protocol)
{
    live::StartSockets();
#if defined(_WIN32)
    auto const socket = static_cast<std::intptr_t>(
        WSASocketW(AF_INET, type, protocol, nullptr, 0, WSA_FLAG_OVERLAPPED | WSA_FLAG_NO_HANDLE_INHERIT));
#else
    auto const socket = static_cast<std::intptr_t>(::socket(AF_INET, type | SOCK_CLOEXEC, protocol));
#endif
    if (socket == NoSocket) throw std::runtime_error("the network cannot be used: " + Reason(LastError()));
    if (!live::SetNonBlocking(socket))
    {
        CloseSocket(socket);
        throw std::runtime_error("the network cannot be used");
    }
    return socket;
}

void Enable(std::intptr_t socket, int level, int option) noexcept
{
    int const yes = 1;
    setsockopt(Native(socket), level, option, reinterpret_cast<char const*>(&yes), sizeof yes);
}

/** @brief Binds, and closes the socket when the port is taken. */
void Bind(std::intptr_t socket, std::uint16_t port, bool loopback)
{
#if defined(_WIN32)
    // Without it, another program could take the same port.
    Enable(socket, SOL_SOCKET, SO_EXCLUSIVEADDRUSE);
#endif
    sockaddr_in const address = Address(loopback ? INADDR_LOOPBACK : INADDR_ANY, port);
    if (bind(Native(socket), reinterpret_cast<sockaddr const*>(&address), sizeof address) == 0) return;
    std::string const reason = Reason(LastError());
    CloseSocket(socket);
    throw std::runtime_error("the port " + std::to_string(port) + " cannot be used: " + reason);
}

class TcpStream final : public ByteStream
{
public:
    explicit TcpStream(std::intptr_t socket) noexcept : socket_(socket) { Enable(socket, IPPROTO_TCP, TCP_NODELAY); }
    ~TcpStream() override
    {
        Close();
        CloseSocket(socket_);
    }

    std::size_t Read(std::uint8_t* bytes, std::size_t size, std::chrono::milliseconds patience) override
    {
        auto const end = Clock::now() + patience;
        for (;;)
        {
            RequireOpen();
            auto const read = recv(Native(socket_), reinterpret_cast<char*>(bytes), Length(size), 0);
            if (read > 0) return static_cast<std::size_t>(read);
            if (read == 0) throw StreamClosed("the other computer closed the connection");
            int const error = LastError();
            if (!WouldBlock(error)) throw StreamClosed("the connection is lost: " + Reason(error));
            auto const now = Clock::now();
            if (now >= end) return 0;
            Wait(socket_, false, std::chrono::ceil<std::chrono::milliseconds>(end - now));
        }
    }

    void Write(std::uint8_t const* bytes, std::size_t size, std::chrono::milliseconds patience) override
    {
#if defined(MSG_NOSIGNAL)
        constexpr int Flags = MSG_NOSIGNAL;
#else
        constexpr int Flags = 0;
#endif
        auto const end = Clock::now() + patience;
        while (size > 0)
        {
            RequireOpen();
            auto const sent = send(Native(socket_), reinterpret_cast<char const*>(bytes), Length(size), Flags);
            if (sent > 0)
            {
                bytes += sent;
                size -= static_cast<std::size_t>(sent);
                continue;
            }
            int const error = LastError();
            if (!WouldBlock(error)) throw StreamClosed("the connection is lost: " + Reason(error));
            auto const now = Clock::now();
            if (now >= end) throw StreamClosed("the other computer reads nothing");
            Wait(socket_, true, std::chrono::ceil<std::chrono::milliseconds>(end - now));
        }
    }

    void Close() noexcept override
    {
        if (closed_.exchange(true)) return;
#if defined(_WIN32)
        shutdown(Native(socket_), SD_BOTH);
#else
        shutdown(Native(socket_), SHUT_RDWR);
#endif
    }

private:
#if defined(_WIN32)
    static int Length(std::size_t size) noexcept { return static_cast<int>(std::min<std::size_t>(size, 1U << 20U)); }
#else
    static std::size_t Length(std::size_t size) noexcept { return size; }
#endif
    void RequireOpen() const
    {
        if (closed_) throw StreamClosed("the connection is closed");
    }

    std::intptr_t socket_;
    std::atomic<bool> closed_{false};
};

} // namespace

NetworkSettings NetworkFromEnvironment()
{
    NetworkSettings settings;
    char const* const asked = std::getenv("PPOKIT_COMPUTERS_LOOPBACK");
    if (asked == nullptr || asked[0] == '\0') return settings;
    std::string const text = asked;
    std::size_t read = 0;
    unsigned long port = 0;
    if (text.size() <= 5 && text.find_first_not_of("0123456789") == std::string::npos) port = std::stoul(text, &read);
    if (read != text.size() || port < 1024 || port > 65535UL - Ports)
        throw std::runtime_error("PPOKIT_COMPUTERS_LOOPBACK is a port, from 1024 to " + std::to_string(65535 - Ports));
    settings.firstPort = static_cast<std::uint16_t>(port);
    settings.loopback = true;
    return settings;
}

std::string AddressText(std::uint32_t address)
{
    return std::to_string(address >> 24U) + "." + std::to_string((address >> 16U) & 255U) + "." + std::to_string((address >> 8U) & 255U) + "."
        + std::to_string(address & 255U);
}

std::optional<std::uint32_t> ParseAddress(std::string const& text)
{
    std::size_t const first = text.find_first_not_of(" \t");
    if (first == std::string::npos) return std::nullopt;
    std::string const address = text.substr(first, text.find_last_not_of(" \t") - first + 1);
    in_addr native{};
    if (inet_pton(AF_INET, address.c_str(), &native) != 1) return std::nullopt;
    return ntohl(native.s_addr);
}

std::vector<LocalNetwork> LocalNetworks()
{
    std::vector<LocalNetwork> networks;
    auto const add = [&networks](sockaddr const* address, sockaddr const* mask) {
        std::uint32_t const own = From(*reinterpret_cast<sockaddr_in const*>(address)).address;
        std::uint32_t const network = From(*reinterpret_cast<sockaddr_in const*>(mask)).address;
        if (own != 0) networks.push_back({own, own | ~network});
    };
#if defined(_WIN32)
    std::intptr_t socket = NoSocket;
    try
    {
        socket = Open(SOCK_DGRAM, IPPROTO_UDP);
    }
    catch (std::runtime_error const&)
    {
        return networks;
    }
    std::vector<INTERFACE_INFO> interfaces(64);
    DWORD bytes = 0;
    if (WSAIoctl(Native(socket), SIO_GET_INTERFACE_LIST, nullptr, 0, interfaces.data(),
            static_cast<DWORD>(interfaces.size() * sizeof(INTERFACE_INFO)), &bytes, nullptr, nullptr)
        != 0)
        bytes = 0;
    CloseSocket(socket);
    interfaces.resize(bytes / sizeof(INTERFACE_INFO));
    for (INTERFACE_INFO const& entry : interfaces)
        if ((entry.iiFlags & IFF_UP) != 0 && (entry.iiFlags & IFF_LOOPBACK) == 0 && entry.iiAddress.Address.sa_family == AF_INET)
            add(&entry.iiAddress.Address, &entry.iiNetmask.Address);
#else
    ifaddrs* interfaces = nullptr;
    if (getifaddrs(&interfaces) != 0) return networks;
    for (ifaddrs const* entry = interfaces; entry != nullptr; entry = entry->ifa_next)
        if ((entry->ifa_flags & IFF_UP) != 0 && (entry->ifa_flags & IFF_LOOPBACK) == 0 && entry->ifa_addr != nullptr && entry->ifa_netmask != nullptr
            && entry->ifa_addr->sa_family == AF_INET)
            add(entry->ifa_addr, entry->ifa_netmask);
    freeifaddrs(interfaces);
#endif
    return networks;
}

DatagramSocket::DatagramSocket(std::uint16_t port, bool loopback) : socket_(Open(SOCK_DGRAM, IPPROTO_UDP))
{
    Bind(socket_, port, loopback);
    Enable(socket_, SOL_SOCKET, SO_BROADCAST);
}

DatagramSocket::~DatagramSocket() { CloseSocket(socket_); }

void DatagramSocket::Send(Bytes const& datagram, Endpoint const& to) noexcept
{
    sockaddr_in const address = Address(to.address, to.port);
    [[maybe_unused]] auto const sent = sendto(Native(socket_), reinterpret_cast<char const*>(datagram.data()),
        static_cast<int>(datagram.size()), 0, reinterpret_cast<sockaddr const*>(&address), sizeof address);
}

std::optional<DatagramSocket::Received> DatagramSocket::Receive(std::chrono::milliseconds patience)
{
    auto const end = Clock::now() + patience;
    Received received;
    received.datagram.resize(protocol::MaximumGreeting);
    for (;;)
    {
        sockaddr_in from{};
        socklen_t size = sizeof from;
        auto const read = recvfrom(Native(socket_), reinterpret_cast<char*>(received.datagram.data()), static_cast<int>(received.datagram.size()), 0,
            reinterpret_cast<sockaddr*>(&from), &size);
        if (read > 0)
        {
            received.datagram.resize(static_cast<std::size_t>(read));
            received.from = From(from);
            return received;
        }
        // Windows tells here that a former datagram found nobody, or that one was too long: neither ends the wait.
        auto const now = Clock::now();
        if (now >= end) return std::nullopt;
        if (read < 0 && WouldBlock(LastError())) Wait(socket_, false, std::chrono::ceil<std::chrono::milliseconds>(end - now));
    }
}

StreamListener::StreamListener(std::uint16_t port, bool loopback) : socket_(Open(SOCK_STREAM, IPPROTO_TCP))
{
#if !defined(_WIN32)
    // The port of a program that just ended can be used at once; two programs still cannot listen on it.
    Enable(socket_, SOL_SOCKET, SO_REUSEADDR);
#endif
    Bind(socket_, port, loopback);
    if (listen(Native(socket_), 16) == 0) return;
    std::string const reason = Reason(LastError());
    CloseSocket(socket_);
    throw std::runtime_error("the port " + std::to_string(port) + " cannot be used: " + reason);
}

StreamListener::~StreamListener() { CloseSocket(socket_); }

std::optional<StreamListener::Accepted> StreamListener::Accept(std::chrono::milliseconds patience)
{
    auto const end = Clock::now() + patience;
    for (;;)
    {
        sockaddr_in from{};
        socklen_t size = sizeof from;
#if defined(_WIN32)
        auto const socket = static_cast<std::intptr_t>(accept(Native(socket_), reinterpret_cast<sockaddr*>(&from), &size));
        if (socket != NoSocket) SetHandleInformation(reinterpret_cast<HANDLE>(socket), HANDLE_FLAG_INHERIT, 0);
#else
        auto const socket = static_cast<std::intptr_t>(::accept4(Native(socket_), reinterpret_cast<sockaddr*>(&from), &size, SOCK_CLOEXEC));
#endif
        if (socket != NoSocket)
        {
            if (live::SetNonBlocking(socket)) return Accepted{std::make_unique<TcpStream>(socket), From(from)};
            CloseSocket(socket);
        }
        // Too many files open, for example: the connection still waits, and would be tried again at once for ever.
        else if (!WouldBlock(LastError())) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        auto const now = Clock::now();
        if (now >= end) return std::nullopt;
        Wait(socket_, false, std::chrono::ceil<std::chrono::milliseconds>(end - now));
    }
}

std::unique_ptr<ByteStream> Connect(Endpoint const& to, std::chrono::milliseconds patience)
{
    std::intptr_t const socket = Open(SOCK_STREAM, IPPROTO_TCP);
    auto stream = std::make_unique<TcpStream>(socket);
    std::string const where = AddressText(to.address) + ", port " + std::to_string(to.port);
    sockaddr_in const address = Address(to.address, to.port);
    if (connect(Native(socket), reinterpret_cast<sockaddr const*>(&address), sizeof address) == 0) return stream;
    int error = LastError();
    auto const end = Clock::now() + patience;
    if (WouldBlock(error))
    {
        while (!Wait(socket, true, std::chrono::ceil<std::chrono::milliseconds>(end - Clock::now())))
            if (Clock::now() >= end) throw StreamClosed("nobody answers at " + where);
        socklen_t size = sizeof error;
        if (getsockopt(Native(socket), SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&error), &size) != 0) error = LastError();
    }
    if (error != 0) throw StreamClosed("no connection to " + where + ": " + Reason(error));
    return stream;
}

} // namespace ppokit::distributed::transport
