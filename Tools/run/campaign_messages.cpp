// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "campaign_messages.hpp"

#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/collection/byte_stream.hpp"

#include <algorithm>
#include <cstring>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ppokit::tools {
namespace {

using distributed::Bytes;

constexpr char Magic[] = {'P', 'P', 'E', 'V'};
constexpr std::uint8_t FormatVersion = 2;
constexpr std::size_t HeaderSize = sizeof Magic + 2;

class Writer final
{
public:
    explicit Writer(CampaignMessageKind kind) : out_(text_)
    {
        for (char const letter : Magic) out_.U8(static_cast<std::uint8_t>(letter));
        out_.U8(FormatVersion);
        out_.U8(static_cast<std::uint8_t>(kind));
    }
    Writer& Number(std::uint64_t value)
    {
        out_.U64(value);
        return *this;
    }
    Writer& Byte(std::uint8_t value)
    {
        out_.U8(value);
        return *this;
    }
    /** @brief The bits of a number, those of a metric that does not apply (NaN) included. */
    Writer& Double(double value)
    {
        std::uint64_t bits = 0;
        std::memcpy(&bits, &value, sizeof bits);
        return Number(bits);
    }
    Writer& Doubles(std::vector<double> const& values)
    {
        Number(values.size());
        for (double const value : values) Double(value);
        return *this;
    }
    Writer& Text(std::string const& text)
    {
        out_.Text(text);
        return *this;
    }
    /** @brief A file and its digest, checked where it arrives. */
    Writer& File(std::string const& contents) { return Text(contents).Text(artifacts::Sha256Hex(contents)); }

    Bytes Take() const
    {
        if (text_.size() > distributed::MaximumProgramMessage)
            throw std::length_error("this evaluation is too large to be sent to another computer");
        return {text_.begin(), text_.end()};
    }

private:
    std::string text_;
    collection::ByteWriter out_;
};

class Reader final
{
public:
    Reader(Bytes const& message, CampaignMessageKind kind) : in_(message.data(), message.size())
    {
        if (KindOfCampaignMessage(message) != kind) throw std::runtime_error("this is another message of an evaluation");
        for (std::size_t index = 0; index < HeaderSize; ++index) in_.U8();
    }
    std::uint64_t Number() { return in_.U64(); }
    std::uint8_t Byte() { return in_.U8(); }
    bool Flag()
    {
        std::uint8_t const value = in_.U8();
        if (value > 1) throw std::runtime_error("a message of an evaluation holds neither yes nor no");
        return value == 1;
    }
    std::size_t Size()
    {
        std::uint64_t const value = in_.U64();
        if (value > std::numeric_limits<std::size_t>::max()) throw std::runtime_error("a number of an evaluation is too large for this computer");
        return static_cast<std::size_t>(value);
    }
    /** @brief A number of entries, each of at least `entryBytes` in the message: it asks for no memory before that is checked. */
    std::size_t Count(std::size_t entryBytes)
    {
        std::uint64_t const count = in_.U64();
        if (count > in_.Left() / entryBytes) throw std::runtime_error("a message of an evaluation is cut short");
        return static_cast<std::size_t>(count);
    }
    double Double()
    {
        std::uint64_t const bits = in_.U64();
        double value = 0.0;
        std::memcpy(&value, &bits, sizeof value);
        return value;
    }
    std::vector<double> Doubles()
    {
        std::vector<double> values(Count(sizeof(double)));
        for (double& value : values) value = Double();
        return values;
    }
    std::string Text()
    {
        std::string text(Count(1), '\0');
        for (char& letter : text) letter = static_cast<char>(in_.U8());
        return text;
    }
    std::string File()
    {
        std::string contents = Text();
        if (Text() != artifacts::Sha256Hex(contents)) throw std::runtime_error("a policy sent for an evaluation is damaged");
        return contents;
    }
    void End() const { in_.RequireEnd(); }

private:
    collection::ByteReader in_;
};

} // namespace

bool IsCampaignMessage(Bytes const& message) noexcept
{
    return message.size() >= HeaderSize
        && std::equal(std::begin(Magic), std::end(Magic), message.begin(), [](char expected, std::uint8_t byte) { return static_cast<std::uint8_t>(expected) == byte; });
}

CampaignMessageKind KindOfCampaignMessage(Bytes const& message)
{
    if (!IsCampaignMessage(message)) throw std::runtime_error("this is not a message of an evaluation");
    if (message[sizeof Magic] != FormatVersion)
        throw std::runtime_error("this evaluation is in version " + std::to_string(message[sizeof Magic]) + " of its format, and this program reads version "
            + std::to_string(FormatVersion) + ": use the same PPOStudio on every computer");
    std::uint8_t const kind = message[sizeof Magic + 1];
    if (kind < static_cast<std::uint8_t>(CampaignMessageKind::Campaign) || kind > static_cast<std::uint8_t>(CampaignMessageKind::Over))
        throw std::runtime_error("this is no known message of an evaluation");
    return static_cast<CampaignMessageKind>(kind);
}

Bytes Encode(CampaignOrder const& order)
{
    Writer out(CampaignMessageKind::Campaign);
    out.Number(order.number).Text(order.suite).File(order.policy).File(order.opponent).Byte(order.trainingState ? 1 : 0);
    if (order.trainingState) out.Text(*order.trainingState);
    out.Doubles(order.weights).Byte(order.curriculum ? 1 : 0);
    if (order.curriculum) out.Text(order.curriculum->name).Text(order.curriculum->payload).Number(order.curriculum->index);
    return out.Take();
}

CampaignOrder ReadCampaignOrder(Bytes const& message)
{
    Reader in(message, CampaignMessageKind::Campaign);
    CampaignOrder order;
    order.number = in.Number();
    order.suite = in.Text();
    order.policy = in.File();
    order.opponent = in.File();
    if (in.Flag()) order.trainingState = in.Text();
    order.weights = in.Doubles();
    if (in.Flag())
    {
        CurriculumEvaluationContext stage;
        stage.name = in.Text();
        stage.payload = in.Text();
        stage.index = in.Size();
        order.curriculum = std::move(stage);
    }
    in.End();
    return order;
}

Bytes Encode(CampaignPacket const& packet)
{
    Writer out(CampaignMessageKind::Packet);
    out.Number(packet.campaign).Number(packet.number).Number(packet.groups.size());
    for (std::size_t const group : packet.groups) out.Number(group);
    return out.Take();
}

CampaignPacket ReadCampaignPacket(Bytes const& message)
{
    Reader in(message, CampaignMessageKind::Packet);
    CampaignPacket packet;
    packet.campaign = in.Number();
    packet.number = in.Number();
    packet.groups.resize(in.Count(sizeof(std::uint64_t)));
    for (std::size_t& group : packet.groups) group = in.Size();
    in.End();
    return packet;
}

Bytes Encode(PlayedPacket const& played)
{
    Writer out(CampaignMessageKind::Played);
    out.Number(played.campaign).Number(played.number).Number(played.groups.size());
    for (SeedGroupResult const& group : played.groups)
    {
        out.Number(group.group).Number(group.episodes.size());
        for (eval::EpisodeResult const& episode : group.episodes)
            out.Number(episode.seed).Double(episode.episodeReturn).Number(episode.length).Byte(episode.terminated ? 1 : 0).Doubles(episode.metrics);
        out.Number(group.matches.size());
        for (int const match : group.matches) out.Byte(static_cast<std::uint8_t>(match + 1));
        out.Byte(group.context ? 1 : 0);
        if (group.context) out.Text(group.context->environmentState).Doubles(group.context->rewardWeights);
    }
    return out.Take();
}

PlayedPacket ReadPlayedPacket(Bytes const& message)
{
    // What the shortest group and the shortest episode take.
    constexpr std::size_t GroupBytes = 3 * sizeof(std::uint64_t) + 1;
    constexpr std::size_t EpisodeBytes = 4 * sizeof(std::uint64_t) + 1;
    Reader in(message, CampaignMessageKind::Played);
    PlayedPacket played;
    played.campaign = in.Number();
    played.number = in.Number();
    played.groups.resize(in.Count(GroupBytes));
    for (SeedGroupResult& group : played.groups)
    {
        group.group = in.Size();
        group.episodes.resize(in.Count(EpisodeBytes));
        for (eval::EpisodeResult& episode : group.episodes)
        {
            std::uint64_t const seed = in.Number();
            if (seed > std::numeric_limits<std::uint32_t>::max()) throw std::runtime_error("a seed of an evaluation is too large");
            episode.seed = static_cast<std::uint32_t>(seed);
            episode.episodeReturn = in.Double();
            episode.length = in.Size();
            episode.terminated = in.Flag();
            episode.metrics = in.Doubles();
        }
        group.matches.resize(in.Count(1));
        for (int& match : group.matches)
        {
            std::uint8_t const value = in.Byte();
            if (value > 2) throw std::runtime_error("a match is won, lost or a draw");
            match = static_cast<int>(value) - 1;
        }
        if (in.Flag())
        {
            CampaignContext context;
            context.environmentState = in.Text();
            // It goes into the report, which is JSON.
            if (!distributed::IsUtf8(context.environmentState)) throw std::runtime_error("the state of a game is not a text");
            context.rewardWeights = in.Doubles();
            group.context = std::move(context);
        }
    }
    in.End();
    return played;
}

Bytes Encode(FailedPacket const& failed)
{
    return Writer(CampaignMessageKind::Failed).Number(failed.campaign).Number(failed.number).Text(failed.reason).Take();
}

FailedPacket ReadFailedPacket(Bytes const& message)
{
    Reader in(message, CampaignMessageKind::Failed);
    FailedPacket failed;
    failed.campaign = in.Number();
    failed.number = in.Number();
    failed.reason = in.Text();
    in.End();
    return failed;
}

Bytes Encode(CampaignOver const& over) { return Writer(CampaignMessageKind::Over).Number(over.campaign).Take(); }

CampaignOver ReadCampaignOver(Bytes const& message)
{
    Reader in(message, CampaignMessageKind::Over);
    CampaignOver const over{in.Number()};
    in.End();
    return over;
}

} // namespace ppokit::tools
