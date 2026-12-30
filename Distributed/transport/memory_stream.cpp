// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/transport/memory_stream.cpp
 * @brief Two ends of a stream in the memory of this program.
 */
#include "transport/byte_stream.hpp"

#include <algorithm>
#include <condition_variable>
#include <mutex>
#include <vector>

namespace ppokit::distributed::transport {
namespace {

/** @brief One direction. It holds as much as the buffers of a connection, so that a writer waits for a slow reader. */
class Pipe final
{
public:
    std::size_t Read(std::uint8_t* bytes, std::size_t size, std::chrono::milliseconds patience)
    {
        std::unique_lock<std::mutex> lock(mutex_);
        changed_.wait_for(lock, patience, [this] { return first_ != held_.size() || closed_; });
        std::size_t const count = std::min(size, held_.size() - first_);
        if (count == 0 && closed_) throw StreamClosed("the other end closed the stream");
        std::copy_n(held_.begin() + static_cast<std::ptrdiff_t>(first_), count, bytes);
        first_ += count;
        if (first_ == held_.size())
        {
            held_.clear();
            first_ = 0;
        }
        changed_.notify_all();
        return count;
    }

    void Write(std::uint8_t const* bytes, std::size_t size, std::chrono::milliseconds patience)
    {
        auto const end = std::chrono::steady_clock::now() + patience;
        std::unique_lock<std::mutex> lock(mutex_);
        while (size > 0)
        {
            bool const room = changed_.wait_until(lock, end, [this] { return held_.size() < Capacity || closed_; });
            if (closed_) throw StreamClosed("the other end closed the stream");
            if (!room) throw StreamClosed("the other end reads nothing");
            std::size_t const count = std::min(size, Capacity - held_.size());
            held_.insert(held_.end(), bytes, bytes + count);
            bytes += count;
            size -= count;
            changed_.notify_all();
        }
    }

    void Close() noexcept
    {
        std::lock_guard<std::mutex> const lock(mutex_);
        closed_ = true;
        changed_.notify_all();
    }

private:
    static constexpr std::size_t Capacity = std::size_t{1} << 20U;

    std::mutex mutex_;
    std::condition_variable changed_;
    std::vector<std::uint8_t> held_;
    std::size_t first_ = 0;
    bool closed_ = false;
};

class MemoryStream final : public ByteStream
{
public:
    MemoryStream(std::shared_ptr<Pipe> in, std::shared_ptr<Pipe> out) noexcept : in_(std::move(in)), out_(std::move(out)) {}
    ~MemoryStream() override { Close(); }
    std::size_t Read(std::uint8_t* bytes, std::size_t size, std::chrono::milliseconds patience) override { return in_->Read(bytes, size, patience); }
    void Write(std::uint8_t const* bytes, std::size_t size, std::chrono::milliseconds patience) override { out_->Write(bytes, size, patience); }
    void Close() noexcept override
    {
        in_->Close();
        out_->Close();
    }

private:
    std::shared_ptr<Pipe> in_;
    std::shared_ptr<Pipe> out_;
};

} // namespace

std::pair<std::unique_ptr<ByteStream>, std::unique_ptr<ByteStream>> MemoryStreams()
{
    auto const there = std::make_shared<Pipe>();
    auto const back = std::make_shared<Pipe>();
    return {std::make_unique<MemoryStream>(back, there), std::make_unique<MemoryStream>(there, back)};
}

} // namespace ppokit::distributed::transport
