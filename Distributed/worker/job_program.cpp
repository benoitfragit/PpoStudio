// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/worker/job_program.cpp
 * @brief Three pipes, three threads.
 */
#include "worker/job_program.hpp"

#include "protocol/messages.hpp"

#include <algorithm>
#include <array>

namespace ppokit::distributed::worker {

using namespace std::chrono_literals;
using runtime::ChildProcess;

JobProgram::JobProgram(Command const& command, std::uint32_t number, transport::Channel& channel)
    : number_(number), channel_(channel), logFile_(command.log, std::ios::binary),
      process_(command.program, command.arguments, command.folder, ChildProcess::Streams::Separate)
{
    try
    {
        threads_.emplace_back([this] { WriteInput(); });
        threads_.emplace_back([this] { ReadErrors(); });
        threads_.emplace_back([this] { ReadOutput(); });
    }
    catch (...)
    {
        {
            std::lock_guard<std::mutex> const lock(mutex_);
            stopping_ = true;
        }
        process_.Kill();
        changed_.notify_all();
        for (std::thread& thread : threads_) thread.join();
        throw;
    }
}

JobProgram::~JobProgram()
{
    {
        std::lock_guard<std::mutex> const lock(mutex_);
        stopping_ = true;
    }
    process_.Kill();
    changed_.notify_all();
    for (std::thread& thread : threads_) thread.join();
}

void JobProgram::Give(Bytes message)
{
    std::unique_lock<std::mutex> lock(mutex_);
    while (queued_ > MaximumProgramMessage && !inputClosed_ && !channel_.Closed()) changed_.wait_for(lock, 100ms);
    if (inputClosed_) return;
    queued_ += message.size();
    input_.push_back(std::move(message));
    changed_.notify_all();
}

void JobProgram::WriteInput()
{
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;)
    {
        changed_.wait(lock, [this] { return stopping_ || inputClosed_ || !input_.empty(); });
        if (stopping_ || inputClosed_) return;
        Bytes const message = std::move(input_.front());
        input_.pop_front();
        lock.unlock();
        protocol::WireWriter size;
        Bytes const header = size.Number(static_cast<std::uint32_t>(message.size())).Take();
        bool const written = process_.Write(header.data(), header.size()) && process_.Write(message.data(), message.size());
        lock.lock();
        queued_ -= message.size();
        if (!written) inputClosed_ = true;
        changed_.notify_all();
    }
}

ChildProcess::Read JobProgram::ReadSome(ChildProcess::Output output, void* bytes, std::size_t size)
{
    bool ended = false;
    for (;;)
    {
        ChildProcess::Read const read = process_.ReadSome(output, bytes, size, 200ms);
        if (read.bytes != 0 || read.ended || ended || stopping_) return {read.bytes, read.ended || (read.bytes == 0 && (ended || stopping_))};
        // Read once more after its end: what it wrote last is still in the pipe.
        ended = process_.ExitCode().has_value();
    }
}

bool JobProgram::ReadWhole(std::uint8_t* bytes, std::size_t size)
{
    while (size != 0)
    {
        ChildProcess::Read const read = ReadSome(ChildProcess::Output::Standard, bytes, size);
        bytes += read.bytes;
        size -= read.bytes;
        if (read.ended && size != 0) return false;
    }
    return true;
}

void JobProgram::ReadOutput()
{
    try
    {
        Bytes const head = protocol::EncodeProgram(number_);
        std::array<std::uint8_t, 4> header{};
        while (ReadWhole(header.data(), header.size()))
        {
            std::size_t const size = protocol::WireReader(header.data(), header.size()).Number<std::uint32_t>();
            if (size > MaximumProgramMessage)
            {
                process_.Kill();
                return Finish("it wrote something that is not a message");
            }
            Bytes message(size);
            if (!ReadWhole(message.data(), message.size())) return Finish(stopping_ ? "" : "it ended in the middle of a message");
            channel_.Send(head, message);
        }
        Finish("");
    }
    catch (transport::ChannelClosed const&)
    {
        // The main computer is gone: the session ends this program.
    }
    catch (std::bad_alloc const&)
    {
        process_.Kill();
        channel_.Close("no memory is left on the other computer");
    }
}

void JobProgram::ReadErrors()
{
    std::array<char, 4096> bytes{};
    for (;;)
    {
        ChildProcess::Read const read = ReadSome(ChildProcess::Output::Errors, bytes.data(), bytes.size());
        logFile_.write(bytes.data(), static_cast<std::streamsize>(read.bytes)).flush();
        std::lock_guard<std::mutex> const lock(mutex_);
        log_.append(bytes.data(), read.bytes);
        if (log_.size() > 2 * KeptLog) log_.erase(0, log_.size() - KeptLog);
        if (!read.ended) continue;
        errorsRead_ = true;
        changed_.notify_all();
        return;
    }
}

void JobProgram::Finish(std::string const& problem)
{
    // It closed its output: it is about to end, or it is of no use any more.
    for (int wait = 0; wait < 500 && !stopping_ && !process_.ExitCode(); ++wait) std::this_thread::sleep_for(10ms);
    bool const lingers = !process_.ExitCode();
    process_.Kill();
    std::unique_lock<std::mutex> lock(mutex_);
    changed_.wait(lock, [this] { return errorsRead_; });
    inputClosed_ = true;
    changed_.notify_all();
    if (stopping_) return;
    protocol::Ended ended;
    ended.program = number_;
    int const code = process_.ExitCode().value_or(1);
    ended.code = static_cast<std::uint32_t>(code != 0 || problem.empty() ? code : 1);
    if (!problem.empty()) log_ += (log_.empty() || log_.back() == '\n' ? "" : "\n") + problem + "\n";
    if (lingers && problem.empty()) log_ += "it closed its output and did not end\n";
    ended.log = log_.size() > KeptLog ? log_.substr(log_.size() - KeptLog) : log_;
    lock.unlock();
    channel_.Send(protocol::Encode(ended));
}

} // namespace ppokit::distributed::worker
