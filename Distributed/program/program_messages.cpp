// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/program/program_messages.cpp
 * @brief Keeping the standard output for the messages.
 */
#include "ppokit/distributed/program_messages.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <stdexcept>

#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#else
#include <csignal>
#include <unistd.h>
#endif

namespace ppokit::distributed {
namespace {

/** @brief One call never moves more: Windows counts in int. */
constexpr std::size_t Slice = std::size_t{1} << 20U;

#if defined(_WIN32)
int Duplicate(int file) { return _dup(file); }
bool Redirect(int from, int to) { return _dup2(from, to) == 0; }
int ReadSome(int file, void* bytes, std::size_t size) { return _read(file, bytes, static_cast<unsigned>(size)); }
int WriteSome(int file, void const* bytes, std::size_t size) { return _write(file, bytes, static_cast<unsigned>(size)); }
void CloseFile(int file) { _close(file); }
#else
int Duplicate(int file) { return ::dup(file); }
bool Redirect(int from, int to) { return ::dup2(from, to) >= 0; }
ssize_t ReadSome(int file, void* bytes, std::size_t size) { return ::read(file, bytes, size); }
ssize_t WriteSome(int file, void const* bytes, std::size_t size) { return ::write(file, bytes, size); }
void CloseFile(int file) { ::close(file); }
#endif

/** @return The bytes read before the end, `size` when there is none. */
std::size_t ReadAll(int file, std::uint8_t* bytes, std::size_t size)
{
    std::size_t done = 0;
    while (done < size)
    {
        auto const count = ReadSome(file, bytes + done, std::min(size - done, Slice));
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) break;
        done += static_cast<std::size_t>(count);
    }
    return done;
}

void WriteAll(int file, std::uint8_t const* bytes, std::size_t size)
{
    while (size != 0)
    {
        auto const count = WriteSome(file, bytes, std::min(size, Slice));
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) throw std::runtime_error("the main program does not listen any more");
        bytes += count;
        size -= static_cast<std::size_t>(count);
    }
}

} // namespace

ProgramMessages::ProgramMessages() : input_(Duplicate(0)), output_(Duplicate(1))
{
    std::fflush(stdout);
    if (input_ < 0 || output_ < 0 || !Redirect(2, 1))
    {
        if (input_ >= 0) CloseFile(input_);
        if (output_ >= 0) CloseFile(output_);
        throw std::runtime_error("this command is started by ppokit-worker: it talks to the main program through its input and its output");
    }
#if defined(_WIN32)
    _setmode(input_, _O_BINARY);
    _setmode(output_, _O_BINARY);
#else
    // A main program that left is an error to handle, not a signal that kills.
    std::signal(SIGPIPE, SIG_IGN);
#endif
}

ProgramMessages::~ProgramMessages()
{
    CloseFile(input_);
    CloseFile(output_);
}

std::optional<Bytes> ProgramMessages::Receive()
{
    std::array<std::uint8_t, 4> header{};
    std::size_t const read = ReadAll(input_, header.data(), header.size());
    if (read == 0) return std::nullopt;
    std::size_t size = 0;
    for (std::size_t byte = 0; byte < header.size(); ++byte) size |= static_cast<std::size_t>(header[byte]) << (8 * byte);
    if (read != header.size() || size > MaximumProgramMessage) throw std::runtime_error("what the main program sends is not a message");
    Bytes message(size);
    if (ReadAll(input_, message.data(), size) != size) throw std::runtime_error("a message of the main program is cut");
    return message;
}

void ProgramMessages::Send(Bytes const& message)
{
    if (message.size() > MaximumProgramMessage) throw std::length_error("a message for the main program is longer than 256 MiB");
    std::array<std::uint8_t, 4> header{};
    for (std::size_t byte = 0; byte < header.size(); ++byte) header[byte] = static_cast<std::uint8_t>(message.size() >> (8 * byte));
    WriteAll(output_, header.data(), header.size());
    WriteAll(output_, message.data(), message.size());
}

} // namespace ppokit::distributed
