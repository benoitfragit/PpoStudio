// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/transport/channel.cpp
 * @brief The handshake, the records and the signs of life of a channel.
 */
#include "transport/channel.hpp"

#include "protocol/wire.hpp"

#include <algorithm>
#include <new>

namespace ppokit::distributed::transport {

using Clock = std::chrono::steady_clock;
using protocol::Farewell;

/** @brief What a record holds, in its first byte. */
enum class Channel::Record : std::uint8_t
{
    /** @brief The size of a message on four bytes, then its first bytes. */
    First = 1,
    /** @brief The next bytes of the message begun. */
    More = 2,
    /** @brief A number, to be sent back in a Pong. */
    Ping = 3,
    Pong = 4,
    Goodbye = 5,
};

namespace {

constexpr std::size_t FrameHeader = 4;
/** @brief Bytes of a message in one record. */
constexpr std::size_t RecordContents = std::size_t{64} << 10U;
/** @brief The largest thing a record holds before it is sealed: its kind, a size, contents. */
constexpr std::size_t LargestRecord = 1 + 4 + RecordContents;
/** @brief What a message takes in the queue beside its bytes: many small ones are not free. */
constexpr std::size_t QueuedMessage = 64;
/** @brief A goodbye is worth no longer wait. */
constexpr std::chrono::milliseconds GoodbyePatience{200};

/** @brief Both ends prove that they have the keys by sealing these. */
constexpr char MainProof[] = "PPOStudio main computer";
constexpr char WorkerProof[] = "PPOStudio worker";

void WriteSize(std::uint8_t* at, std::size_t size) noexcept
{
    for (std::size_t byte = 0; byte < FrameHeader; ++byte) at[byte] = static_cast<std::uint8_t>(size >> (8 * byte));
}

/** @brief Reads all of `bytes`; `patience` is that of each wait, `end` that of the whole. @return False when one ran out. */
bool ReadAll(ByteStream& stream, std::uint8_t* bytes, std::size_t size, std::chrono::milliseconds patience, Clock::time_point end = Clock::time_point::max())
{
    while (size > 0)
    {
        auto const now = Clock::now();
        if (now >= end) return false;
        std::chrono::milliseconds wait = patience;
        if (end != Clock::time_point::max()) wait = std::min(wait, std::chrono::ceil<std::chrono::milliseconds>(end - now));
        std::size_t const read = stream.Read(bytes, size, wait);
        if (read == 0) return false;
        bytes += read;
        size -= read;
    }
    return true;
}

/** @brief The frames of a handshake, that must end at a fixed time, whatever trickles in. */
class Greeter final
{
public:
    Greeter(ByteStream& stream, std::chrono::milliseconds patience) : stream_(stream), end_(Clock::now() + patience), patience_(patience) {}

    void Send(Bytes const& frame)
    {
        Bytes framed(FrameHeader);
        WriteSize(framed.data(), frame.size());
        framed.insert(framed.end(), frame.begin(), frame.end());
        stream_.Write(framed.data(), framed.size(), patience_);
    }

    Bytes Receive()
    {
        std::array<std::uint8_t, FrameHeader> header{};
        Read(header.data(), header.size());
        std::size_t const size = protocol::WireReader(header.data(), header.size()).Number<std::uint32_t>();
        if (size == 0 || size > protocol::MaximumGreeting) throw HandshakeFailed("the other computer does not speak as PPOStudio does");
        Bytes frame(size);
        Read(frame.data(), frame.size());
        return frame;
    }

    /** @brief Tells the other computer why, if it still listens, and throws. */
    [[noreturn]] void Leave(Farewell farewell, std::string const& why)
    {
        try
        {
            Send(protocol::Encode(farewell));
        }
        catch (StreamClosed const&) {}
        throw HandshakeFailed(why);
    }

    void SendProof(protection::Session& session, char const* proof, std::size_t size)
    {
        Bytes sealed;
        session.Seal(reinterpret_cast<std::uint8_t const*>(proof), size, sealed);
        Send(sealed);
    }

    static bool Proves(protection::Session& session, Bytes const& sealed, char const* proof, std::size_t size)
    {
        Bytes said;
        return session.Open(sealed.data(), sealed.size(), said) && said.size() == size
            && std::equal(said.begin(), said.end(), reinterpret_cast<std::uint8_t const*>(proof));
    }

private:
    void Read(std::uint8_t* bytes, std::size_t size)
    {
        if (!ReadAll(stream_, bytes, size, patience_, end_)) throw HandshakeFailed("the other computer took too long to say who it is");
    }

    ByteStream& stream_;
    Clock::time_point end_;
    std::chrono::milliseconds patience_;
};

[[noreturn]] void ThrowFarewell(Farewell farewell)
{
    switch (farewell)
    {
    case Farewell::NotPaired: throw HandshakeFailed("the main computer does not know this computer: type its code there", farewell);
    case Farewell::WrongCode: throw HandshakeFailed("the two computers do not have the same code", farewell);
    case Farewell::OtherProtocol: break;
    }
    throw HandshakeFailed("the two computers do not have the same version of PPOStudio", farewell);
}

template<typename Decode>
auto Understand(Decode&& decode)
{
    try
    {
        return decode();
    }
    catch (protocol::MalformedMessage const& error)
    {
        throw HandshakeFailed(error.what());
    }
}

} // namespace

Reached<protocol::Identity> Call(std::unique_ptr<ByteStream> stream, Caller const& caller, protection::Protection const& protection,
    ChannelSettings const& settings)
{
    Greeter greeter(*stream, settings.handshake);
    protocol::WorkerGreeting mine;
    mine.nonce = protection.Random<32>();
    mine.self = caller.self;
    greeter.Send(protocol::Encode(mine));

    Bytes const answer = greeter.Receive();
    if (auto const farewell = protocol::DecodeFarewell(answer)) ThrowFarewell(*farewell);
    auto const theirs = Understand([&] { return protocol::DecodeMainGreeting(answer); });
    protection::SessionTerms terms{caller.code};
    terms.side = protection::Side::Worker;
    terms.protocol = protocol::ProtocolVersion;
    terms.main = theirs.main;
    terms.worker = caller.self.worker;
    terms.mainNonce = theirs.nonce;
    terms.workerNonce = mine.nonce;
    std::unique_ptr<protection::Session> session = protection.OpenSession(terms);
    if (!Greeter::Proves(*session, greeter.Receive(), MainProof, sizeof MainProof))
        greeter.Leave(Farewell::WrongCode, "the main computer does not have the code of this computer");
    greeter.SendProof(*session, WorkerProof, sizeof WorkerProof);
    return {std::make_unique<Channel>(std::move(stream), std::move(session), settings), theirs.main};
}

Reached<protocol::Announcement> Answer(std::unique_ptr<ByteStream> stream, protocol::Identity const& main, CodeFor const& codeFor,
    std::function<void(protocol::Announcement const&)> const& seen, protection::Protection const& protection, ChannelSettings const& settings)
{
    Greeter greeter(*stream, settings.handshake);
    Bytes const greeting = greeter.Receive();
    auto theirs = Understand([&] { return protocol::DecodeWorkerGreeting(greeting); });
    if (seen) seen(theirs.self);
    if (theirs.self.protocol != protocol::ProtocolVersion)
        greeter.Leave(Farewell::OtherProtocol, "the two computers do not have the same version of PPOStudio");
    std::optional<protection::PairingCode> const code = codeFor(theirs.self);
    if (!code) greeter.Leave(Farewell::NotPaired, "a computer that was not added called");

    protocol::MainGreeting mine;
    mine.nonce = protection.Random<32>();
    mine.main = main;
    protection::SessionTerms terms{*code};
    terms.side = protection::Side::Main;
    terms.protocol = protocol::ProtocolVersion;
    terms.main = main;
    terms.worker = theirs.self.worker;
    terms.mainNonce = mine.nonce;
    terms.workerNonce = theirs.nonce;
    std::unique_ptr<protection::Session> session = protection.OpenSession(terms);
    greeter.Send(protocol::Encode(mine));
    greeter.SendProof(*session, MainProof, sizeof MainProof);
    Bytes const answer = greeter.Receive();
    if (auto const farewell = protocol::DecodeFarewell(answer)) ThrowFarewell(*farewell);
    if (!Greeter::Proves(*session, answer, WorkerProof, sizeof WorkerProof))
        throw HandshakeFailed("the two computers do not have the same code", Farewell::WrongCode);
    return {std::make_unique<Channel>(std::move(stream), std::move(session), settings), std::move(theirs.self)};
}

Channel::Channel(std::unique_ptr<ByteStream> stream, std::unique_ptr<protection::Session> session, ChannelSettings const& settings)
    : stream_(std::move(stream)), session_(std::move(session)), settings_(settings), largest_(settings.firstMessages)
{
    reader_ = std::thread([this] { ReadRecords(); });
    try
    {
        keeper_ = std::thread([this] { KeepAlive(); });
    }
    catch (...)
    {
        Close("no thread is left");
        reader_.join();
        throw;
    }
}

Channel::~Channel()
{
    // Not try_lock_for: ThreadSanitizer of GCC 13 does not see the lock it takes, and reports races that are not there.
    if (!closed_ && sending_.try_lock_until(std::chrono::system_clock::now() + GoodbyePatience))
    {
        std::lock_guard<std::timed_mutex> const lock(sending_, std::adopt_lock);
        try
        {
            SendRecord(Record::Goodbye, nullptr, 0, nullptr, 0);
        }
        catch (std::exception const&) {}
    }
    Close("this computer ended the connection");
    reader_.join();
    keeper_.join();
}

void Channel::Close(std::string const& reason) noexcept
{
    {
        std::lock_guard<std::mutex> const lock(mutex_);
        if (!closed_)
        {
            try
            {
                reason_ = reason;
            }
            catch (std::bad_alloc const&) {}
            closed_ = true;
        }
    }
    stream_->Close();
    changed_.notify_all();
}

TrafficReport Channel::Traffic() const noexcept { return {sent_, received_, std::chrono::microseconds(latency_)}; }

void Channel::SendRecord(Record kind, std::uint8_t const* first, std::size_t firstSize, std::uint8_t const* second, std::size_t secondSize)
{
    plain_.clear();
    plain_.push_back(static_cast<std::uint8_t>(kind));
    plain_.insert(plain_.end(), first, first + firstSize);
    plain_.insert(plain_.end(), second, second + secondSize);
    frame_.resize(FrameHeader);
    session_->Seal(plain_.data(), plain_.size(), frame_);
    WriteSize(frame_.data(), frame_.size() - FrameHeader);
    // No limit for the others: when the other computer is lost, the reading thread sees it and closes the stream.
    stream_->Write(frame_.data(), frame_.size(), kind == Record::Goodbye ? GoodbyePatience : Forever);
    sent_ += frame_.size();
}

void Channel::Send(Bytes const& head, Bytes const& body)
{
    std::size_t const total = head.size() + body.size();
    if (total == 0 || total > UINT32_MAX) throw std::length_error("a message holds from one byte to 4 GiB");
    std::lock_guard<std::timed_mutex> const lock(sending_);
    try
    {
        Bytes const size = protocol::WireWriter().Number(static_cast<std::uint32_t>(total)).Take();
        // The first record holds the head, which is short or alone; the others are cut in what is left.
        std::size_t headSent = std::min(head.size(), RecordContents);
        std::size_t bodySent = std::min(body.size(), RecordContents - headSent);
        Bytes start = size;
        start.insert(start.end(), head.begin(), head.begin() + static_cast<std::ptrdiff_t>(headSent));
        if (closed_) throw StreamClosed("the connection is closed");
        SendRecord(Record::First, start.data(), start.size(), body.data(), bodySent);
        while (headSent + bodySent < total)
        {
            std::size_t const headPart = std::min(head.size() - headSent, RecordContents);
            std::size_t const bodyPart = std::min(body.size() - bodySent, RecordContents - headPart);
            SendRecord(Record::More, head.data() + headSent, headPart, body.data() + bodySent, bodyPart);
            headSent += headPart;
            bodySent += bodyPart;
        }
    }
    catch (StreamClosed const& error)
    {
        Close(error.what());
        std::lock_guard<std::mutex> const reading(mutex_);
        throw ChannelClosed(reason_);
    }
    catch (...)
    {
        // A message half sent cannot be followed by another.
        Close("a message could not be sent");
        throw;
    }
}

std::optional<Bytes> Channel::Receive(std::chrono::milliseconds patience)
{
    std::unique_lock<std::mutex> lock(mutex_);
    changed_.wait_for(lock, patience, [this] { return !messages_.empty() || closed_; });
    if (messages_.empty())
    {
        if (closed_) throw ChannelClosed(reason_);
        return std::nullopt;
    }
    Bytes message = std::move(messages_.front());
    messages_.pop_front();
    queued_ -= message.size() + QueuedMessage;
    changed_.notify_all();
    return message;
}

bool Channel::TakeRecord(Bytes const& record)
{
    protocol::WireReader reader(record);
    auto const kind = static_cast<Record>(reader.Number<std::uint8_t>());
    switch (kind)
    {
    case Record::First:
        if (expected_ != 0) throw protocol::MalformedMessage("a message of the other computer is not finished");
        expected_ = reader.Number<std::uint32_t>();
        if (expected_ == 0 || expected_ > largest_) throw protocol::MalformedMessage("a message of the other computer is too long");
        // What the message announces is not asked for before it comes.
        partial_.reserve(std::min(expected_, std::size_t{1} << 20U));
        [[fallthrough]];
    case Record::More:
    {
        std::size_t const size = reader.Left();
        if (size == 0 || size > expected_ - partial_.size())
            throw protocol::MalformedMessage("a message of the other computer is not as long as it said");
        std::uint8_t const* const bytes = reader.Raw(size);
        // Twice what came at most, and never more than announced: in 32 bits, a long message fills a good part of the memory.
        if (partial_.size() + size > partial_.capacity()) partial_.reserve(std::min(expected_, 2 * (partial_.size() + size)));
        partial_.insert(partial_.end(), bytes, bytes + size);
        messageBytes_ += size;
        if (partial_.size() != expected_) return true;
        std::unique_lock<std::mutex> lock(mutex_);
        changed_.wait(lock, [this] { return queued_ < settings_.queued || closed_; });
        queued_ += partial_.size() + QueuedMessage;
        messages_.push_back(std::move(partial_));
        partial_ = Bytes();
        expected_ = 0;
        changed_.notify_all();
        return true;
    }
    case Record::Ping:
    {
        std::lock_guard<std::mutex> const lock(mutex_);
        pong_ = reader.Number<std::uint32_t>();
        reader.End();
        changed_.notify_all();
        return true;
    }
    case Record::Pong:
    {
        std::lock_guard<std::mutex> const lock(mutex_);
        if (reader.Number<std::uint32_t>() == pinged_)
            latency_ = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - pingedAt_).count();
        reader.End();
        return true;
    }
    case Record::Goodbye: reader.End(); return false;
    }
    throw protocol::MalformedMessage("the other computer says something unknown");
}

void Channel::ReadRecords()
{
    std::string reason = "the other computer ended the connection";
    try
    {
        Bytes sealed;
        Bytes record;
        for (;;)
        {
            std::array<std::uint8_t, FrameHeader> header{};
            if (!ReadAll(*stream_, header.data(), header.size(), settings_.silence))
            {
                reason = "the other computer no longer answers";
                break;
            }
            std::size_t const size = protocol::WireReader(header.data(), header.size()).Number<std::uint32_t>();
            if (size > LargestRecord + session_->Overhead()) throw protocol::MalformedMessage("a record of the other computer is too long");
            sealed.resize(size);
            if (!ReadAll(*stream_, sealed.data(), size, settings_.silence))
            {
                reason = "the other computer no longer answers";
                break;
            }
            received_ += FrameHeader + size;
            if (!session_->Open(sealed.data(), size, record))
            {
                reason = "what came from the network was altered: the connection is closed";
                break;
            }
            if (!TakeRecord(record)) break;
        }
    }
    catch (std::bad_alloc const&)
    {
        reason = "no memory is left for a message of the other computer";
    }
    catch (std::exception const& error)
    {
        reason = error.what();
    }
    Close(reason);
}

void Channel::KeepAlive()
{
    // Also while messages go out: a long one is itself a sign of life, and the answers tell the latency.
    Clock::time_point next = Clock::now();
    for (;;)
    {
        std::optional<std::uint32_t> pong;
        std::uint32_t ping = 0;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            changed_.wait_until(lock, next, [this] { return pong_.has_value() || closed_; });
            if (closed_) return;
            pong.swap(pong_);
            if (!pong) ping = ++pinged_;
        }
        Bytes const number = protocol::WireWriter().Number(pong ? *pong : ping).Take();
        std::lock_guard<std::timed_mutex> const sending(sending_);
        try
        {
            if (closed_) return;
            if (!pong)
            {
                std::lock_guard<std::mutex> const lock(mutex_);
                pingedAt_ = Clock::now();
                next = pingedAt_ + settings_.heartbeat;
            }
            SendRecord(pong ? Record::Pong : Record::Ping, number.data(), number.size(), nullptr, 0);
        }
        catch (StreamClosed const&)
        {
            // The reading thread ends the channel: a goodbye that says why may still be there to read.
            return;
        }
        catch (std::exception const& error)
        {
            Close(error.what());
            return;
        }
    }
}

} // namespace ppokit::distributed::transport
