// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/transport/byte_stream.hpp
 * @brief Bytes in order between two ends: a TCP connection (network.hpp), or a pair in this program.
 */
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>

namespace ppokit::distributed::transport {

/** @brief The stream is over: closed by one end, or broken. */
class StreamClosed final : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

/** @brief A wait without an end; Close still ends it. */
inline constexpr std::chrono::milliseconds Forever = std::chrono::hours(24 * 365);

/** @brief One thread may read while another writes; any thread may close. */
class ByteStream
{
public:
    virtual ~ByteStream() = default;

    /**
     * @brief Reads what is there, at most `size` bytes, once there is something.
     * @return 0 when `patience` ran out first.
     * @throws StreamClosed
     */
    virtual std::size_t Read(std::uint8_t* bytes, std::size_t size, std::chrono::milliseconds patience) = 0;

    /** @brief Writes all of it. @throws StreamClosed, also when the other end did not take it within `patience`. */
    virtual void Write(std::uint8_t const* bytes, std::size_t size, std::chrono::milliseconds patience) = 0;

    /** @brief Ends the stream for both ends, and wakes who waits on it. */
    virtual void Close() noexcept = 0;
};

/** @brief Two ends in this program, for the computers it plays itself. */
std::pair<std::unique_ptr<ByteStream>, std::unique_ptr<ByteStream>> MemoryStreams();

} // namespace ppokit::distributed::transport
