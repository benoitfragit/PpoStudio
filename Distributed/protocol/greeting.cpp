// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/protocol/greeting.cpp
 * @brief Writing and reading what is said in the clear.
 */
#include "protocol/greeting.hpp"

#include "protocol/wire.hpp"

namespace ppokit::distributed::protocol {
namespace {

constexpr std::array<std::uint8_t, 4> AnnouncementMark{'P', 'P', 'K', 'A'};
constexpr std::array<std::uint8_t, 4> OfferMark{'P', 'P', 'K', 'O'};
constexpr std::array<std::uint8_t, 4> WorkerMark{'P', 'P', 'K', 'W'};
constexpr std::array<std::uint8_t, 4> MainMark{'P', 'P', 'K', 'M'};
constexpr std::array<std::uint8_t, 4> FarewellMark{'P', 'P', 'K', 'F'};
constexpr std::size_t MaximumName = 100;
constexpr std::size_t MaximumWord = 40;

void Mark(WireReader& reader, std::array<std::uint8_t, 4> const& mark)
{
    if (reader.Raw<4>() != mark) throw MalformedMessage("this is not a message of PPOStudio");
}

/** @brief The mark, the version and the texts stay in front in every protocol, so that any version can name this one. */
void Write(WireWriter& writer, Announcement const& self)
{
    writer.Raw(AnnouncementMark).Number(self.protocol).Raw(self.worker);
    writer.Text(self.name, MaximumName).Text(self.variant, MaximumWord).Text(self.version, MaximumWord);
    writer.Raw(self.tag).Number(self.codeSerial).Number(static_cast<std::uint8_t>(self.busy)).Number(self.threads);
}

Announcement ReadAnnouncement(WireReader& reader)
{
    Announcement self;
    Mark(reader, AnnouncementMark);
    self.protocol = reader.Number<std::uint16_t>();
    self.worker = reader.Raw<16>();
    self.name = Shown(reader.Text(MaximumName), MaximumName);
    self.variant = Shown(reader.Text(MaximumWord), MaximumWord);
    self.version = Shown(reader.Text(MaximumWord), MaximumWord);
    if (self.protocol != ProtocolVersion) return self;
    self.tag = reader.Raw<8>();
    self.codeSerial = reader.Number<std::uint32_t>();
    self.busy = reader.Flag();
    self.threads = reader.Number<std::uint16_t>();
    reader.End();
    return self;
}

} // namespace

Bytes Encode(Announcement const& announcement)
{
    WireWriter writer;
    Write(writer, announcement);
    return writer.Take();
}

Bytes Encode(Offer const& offer)
{
    WireWriter writer;
    writer.Raw(OfferMark).Number(offer.protocol).Raw(offer.tag).Raw(offer.main).Raw(offer.program).Number(offer.port);
    return writer.Take();
}

std::optional<Announcement> DecodeAnnouncement(std::uint8_t const* bytes, std::size_t size)
{
    try
    {
        WireReader reader(bytes, size);
        return ReadAnnouncement(reader);
    }
    catch (MalformedMessage const&)
    {
        return std::nullopt;
    }
}

std::optional<Offer> DecodeOffer(std::uint8_t const* bytes, std::size_t size)
{
    try
    {
        WireReader reader(bytes, size);
        Mark(reader, OfferMark);
        Offer offer;
        offer.protocol = reader.Number<std::uint16_t>();
        offer.tag = reader.Raw<8>();
        offer.main = reader.Raw<16>();
        offer.program = reader.Raw<8>();
        offer.port = reader.Number<std::uint16_t>();
        reader.End();
        return offer;
    }
    catch (MalformedMessage const&)
    {
        return std::nullopt;
    }
}

Bytes Encode(WorkerGreeting const& greeting)
{
    WireWriter writer;
    writer.Raw(WorkerMark).Raw(greeting.nonce);
    Write(writer, greeting.self);
    return writer.Take();
}

Bytes Encode(MainGreeting const& greeting)
{
    WireWriter writer;
    writer.Raw(MainMark).Raw(greeting.nonce).Raw(greeting.main);
    return writer.Take();
}

Bytes Encode(Farewell farewell)
{
    WireWriter writer;
    writer.Raw(FarewellMark).Number(static_cast<std::uint8_t>(farewell));
    return writer.Take();
}

WorkerGreeting DecodeWorkerGreeting(Bytes const& bytes)
{
    WireReader reader(bytes);
    Mark(reader, WorkerMark);
    WorkerGreeting greeting;
    greeting.nonce = reader.Raw<32>();
    greeting.self = ReadAnnouncement(reader);
    return greeting;
}

MainGreeting DecodeMainGreeting(Bytes const& bytes)
{
    WireReader reader(bytes);
    Mark(reader, MainMark);
    MainGreeting greeting;
    greeting.nonce = reader.Raw<32>();
    greeting.main = reader.Raw<16>();
    reader.End();
    return greeting;
}

std::optional<Farewell> DecodeFarewell(Bytes const& bytes)
{
    // A sealed message is longer: the two are never mistaken.
    if (bytes.size() != FarewellMark.size() + 1 || !std::equal(FarewellMark.begin(), FarewellMark.end(), bytes.begin())) return std::nullopt;
    std::uint8_t const reason = bytes.back();
    if (reason < static_cast<std::uint8_t>(Farewell::NotPaired) || reason > static_cast<std::uint8_t>(Farewell::OtherProtocol)) return std::nullopt;
    return static_cast<Farewell>(reason);
}

} // namespace ppokit::distributed::protocol
