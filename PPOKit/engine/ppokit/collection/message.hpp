// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/collection/message.hpp
 * @brief The two messages between a learner and the collectors of its rollout: what both begin and end with.
 * @details A *snapshot* goes from the learner to a collector: the actor, what it reads its observations
 * through, and for each environment its generator, its memory and its episode. A *segment* comes
 * back: the rows of the rollout of these environments, their generators and memories after it.
 *
 *     header | body, written and read by the learners | digest of all that precedes (8 bytes)
 *
 * Numbers are little-endian. The header says what the message is about (Header); a receiver
 * compares it with what it expects before it reads the body, and applies nothing until the
 * whole message has been read and accepted.
 *
 * The networks are named by a digest of their identity and of the settings that give the body its
 * shape (NetworkDigest), the policy by its number of updates and by a digest of its values: the
 * segment of another training that made as many updates is refused.
 */
#pragma once

#include "ppokit/artifacts/artifact.hpp"
#include "ppokit/artifacts/random_state.hpp"
#include "ppokit/collection/byte_stream.hpp"
#include "ppokit/core/running_moments.hpp"
#include "ppokit/graph/environment_random.hpp"
#include "ppokit/graph/graph.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ppokit::collection {

/** @brief Version of the bytes of both messages. */
inline constexpr std::uint32_t FormatVersion = 1;

enum class Kind : std::uint32_t
{
    Snapshot = 1,
    Segment = 2,
};

/** @brief What a message is about. */
struct Header final
{
    Kind kind = Kind::Snapshot;
    /** @brief NetworkDigest: the networks, and the settings that give the body its shape. */
    std::uint64_t networks = 0;
    /** @brief Updates the policy has made. */
    std::uint64_t updates = 0;
    /** @brief Digest of the policy: weights and statistics. */
    std::uint64_t policy = 0;
    /** @brief Environments of the whole rollout; the message holds `first` to `first + count - 1`. */
    std::uint32_t environments = 0;
    std::uint32_t first = 0;
    std::uint32_t count = 0;
    /** @brief Steps of each environment in a rollout. */
    std::uint32_t steps = 0;
};

inline constexpr char Magic[8] = {'P', 'P', 'O', 'K', 'S', 'T', 'E', 'P'};
/** @brief Bytes of the magic, the version and the Header; and of the digest at the end. */
inline constexpr std::size_t HeaderSize = sizeof Magic + 2 * sizeof(std::uint32_t) + 3 * sizeof(std::uint64_t)
    + 4 * sizeof(std::uint32_t);
inline constexpr std::size_t DigestSize = sizeof(std::uint64_t);

/** @brief A size of this computer as the messages hold it. @throws std::length_error for one they cannot hold. */
inline std::uint32_t Count32(std::size_t count)
{
    if (count > std::numeric_limits<std::uint32_t>::max())
    {
        throw std::length_error("PPOKit collection: a rollout too large to be shared");
    }
    return static_cast<std::uint32_t>(count);
}

inline void WriteHeader(ByteWriter& out, Header const& header)
{
    for (char const letter : Magic)
    {
        out.U8(static_cast<std::uint8_t>(letter));
    }
    out.U32(FormatVersion);
    out.U32(static_cast<std::uint32_t>(header.kind));
    out.U64(header.networks);
    out.U64(header.updates);
    out.U64(header.policy);
    out.U32(header.environments);
    out.U32(header.first);
    out.U32(header.count);
    out.U32(header.steps);
}

/** @brief Ends a message: the digest of all that was written. */
inline void Seal(ByteWriter& out)
{
    out.U64(Digest(out.Data(), out.Size()));
}

/** @brief A message whose bytes are whole: its header, and a reader at the start of its body. */
struct Message final
{
    Header header;
    ByteReader body;
};

/**
 * @brief Opens a message: magic, version, kind and digest.
 * @throws std::runtime_error saying what is wrong with it.
 */
inline Message Open(std::string_view bytes, Kind kind)
{
    char const* const name = kind == Kind::Snapshot ? "snapshot: " : "segment: ";
    if (bytes.size() < HeaderSize + DigestSize)
    {
        throw std::runtime_error(std::string(name) + "cut short");
    }
    if (!std::equal(std::begin(Magic), std::end(Magic), bytes.begin()))
    {
        throw std::runtime_error(std::string(name) + "these are not the steps of a PPOKit rollout");
    }
    std::size_t const sealed = bytes.size() - DigestSize;
    ByteReader reader(bytes.data() + sizeof Magic, sealed - sizeof Magic);
    std::uint32_t const version = reader.U32();
    if (version != FormatVersion)
    {
        throw std::runtime_error(std::string(name) + "written in version " + std::to_string(version) + " of the format, this "
            + "program reads version " + std::to_string(FormatVersion) + ": use the same PPOStudio on every computer");
    }
    if (ByteReader(bytes.data() + sealed, DigestSize).U64() != Digest(bytes.data(), sealed))
    {
        throw std::runtime_error(std::string(name) + "damaged bytes");
    }
    Header header;
    std::uint32_t const found = reader.U32();
    if (found != static_cast<std::uint32_t>(kind))
    {
        throw std::runtime_error(std::string(name) + "this is another kind of message");
    }
    header.kind = kind;
    header.networks = reader.U64();
    header.updates = reader.U64();
    header.policy = reader.U64();
    header.environments = reader.U32();
    header.first = reader.U32();
    header.count = reader.U32();
    header.steps = reader.U32();
    if (header.count == 0 || header.first >= header.environments || header.count > header.environments - header.first)
    {
        throw std::runtime_error(std::string(name) + "environments " + std::to_string(header.first) + " to "
            + std::to_string(std::uint64_t{header.first} + header.count) + " of " + std::to_string(header.environments));
    }
    return {header, reader};
}

/**
 * @brief Begins the snapshot of environments `first` to `first + count - 1` of the learner `learner` describes.
 * @throws std::invalid_argument for environments it does not have.
 */
inline void WriteSnapshotHeader(ByteWriter& out, Header learner, std::size_t first, std::size_t count)
{
    if (count == 0 || first >= learner.environments || count > learner.environments - first)
    {
        throw std::invalid_argument("PPOKit collection: " + std::to_string(count) + " environments from " + std::to_string(first)
            + " on, of a learner of " + std::to_string(learner.environments));
    }
    learner.kind = Kind::Snapshot;
    learner.first = Count32(first);
    learner.count = Count32(count);
    WriteHeader(out, learner);
}

/** @brief Refuses a message of other networks or of another rollout. @throws std::runtime_error. */
inline void RequireNetworks(Header const& header, std::uint64_t networks, std::size_t steps)
{
    if (header.networks != networks || header.steps != steps)
    {
        throw std::runtime_error("these steps are of another project: the task, the networks, sequence_length and the steps of each "
                                 "environment must be the same");
    }
}

/** @brief Refuses a snapshot that a collector of `environments` environments cannot play. @throws std::runtime_error. */
inline void RequirePlayable(Header const& snapshot, std::uint64_t networks, std::size_t steps, std::size_t environments)
{
    RequireNetworks(snapshot, networks, steps);
    if (snapshot.count != environments)
    {
        throw std::runtime_error("of " + std::to_string(snapshot.count) + " environments, for a collector of "
            + std::to_string(environments));
    }
}

/**
 * @brief Opens the segments of a rollout of `expected.environments` environments, collected with the
 *        policy `expected` describes, and orders them by environment.
 * @throws std::runtime_error for a segment of other networks or of another policy, an environment
 *         missing or given twice.
 */
inline std::vector<Message> OpenSegments(std::vector<std::string_view> const& segments, Header const& expected)
{
    std::vector<Message> opened;
    opened.reserve(segments.size());
    for (std::string_view const segment : segments)
    {
        opened.push_back(Open(segment, Kind::Segment));
        Header const& header = opened.back().header;
        RequireNetworks(header, expected.networks, expected.steps);
        if (header.updates != expected.updates || header.policy != expected.policy)
        {
            throw std::runtime_error("segment: collected with the policy of update " + std::to_string(header.updates)
                + (header.updates == expected.updates ? ", but another one" : ", the learner is at update "
                    + std::to_string(expected.updates)));
        }
        if (header.environments != expected.environments)
        {
            throw std::runtime_error("segment: of a rollout of " + std::to_string(header.environments) + " environments, not "
                + std::to_string(expected.environments));
        }
    }
    std::sort(opened.begin(), opened.end(),
        [](Message const& a, Message const& b) { return a.header.first < b.header.first; });
    std::uint32_t next = 0;
    for (Message const& message : opened)
    {
        if (message.header.first != next)
        {
            throw std::runtime_error("segments: environment " + std::to_string(std::min(next, message.header.first))
                + (message.header.first < next ? " is given twice" : " is missing"));
        }
        next += message.header.count;
    }
    if (next != expected.environments)
    {
        throw std::runtime_error("segments: environment " + std::to_string(next) + " is missing");
    }
    return opened;
}

/**
 * @brief Digest of what gives the messages their meaning and their shape.
 * @param identity Task and networks (schema::ArtifactIdentityOf).
 * @param sequenceLength Steps of a sequence: which rows carry the state of a memory.
 * @param agents Agents of an environment.
 */
inline std::uint64_t NetworkDigest(artifacts::ArtifactIdentity const& identity, std::size_t sequenceLength, std::size_t agents)
{
    std::string text;
    ByteWriter out(text);
    // The header line of a checkpoint names the task, the networks and their hashes.
    artifacts::ArtifactHeader header;
    header.identity = identity;
    out.Text(artifacts::HeaderLine(header));
    out.U64(sequenceLength);
    out.U64(agents);
    return Digest(text.data(), text.size());
}

/** @brief The values of the parameters of a network, one tensor after the other. */
inline void WriteParameters(ByteWriter& out, std::vector<graph::Parameter*> const& parameters)
{
    for (graph::Parameter const* parameter : parameters)
    {
        out.Floats(parameter->value.data(), parameter->value.size());
    }
}

/** @brief Values for each of `parameters`, whose sizes are those of the reader's own network. */
inline std::vector<std::vector<float>> ReadParameters(ByteReader& in, std::vector<graph::Parameter*> const& parameters)
{
    std::vector<std::vector<float>> values;
    values.reserve(parameters.size());
    for (graph::Parameter const* parameter : parameters)
    {
        values.emplace_back(parameter->value.size());
        in.Floats(values.back().data(), values.back().size());
    }
    return values;
}

inline void WriteMoments(ByteWriter& out, std::vector<core::RunningMoments> const& statistics)
{
    for (core::RunningMoments const& moments : statistics)
    {
        out.F64(moments.count);
        out.F64(moments.mean);
        out.F64(moments.m2);
    }
}

/** @brief `count` statistics. @throws std::runtime_error for some that no values can have. */
inline std::vector<core::RunningMoments> ReadMoments(ByteReader& in, std::size_t count)
{
    std::vector<core::RunningMoments> statistics(count);
    for (core::RunningMoments& moments : statistics)
    {
        moments.count = in.F64();
        moments.mean = in.F64();
        moments.m2 = in.F64();
        if (!moments.Valid())
        {
            throw std::runtime_error("impossible statistics");
        }
    }
    return statistics;
}

inline void WriteGenerator(ByteWriter& out, std::mt19937 const& engine)
{
    std::vector<std::uint32_t> const words = artifacts::StandardRandomWords(engine);
    out.Words(words.data(), words.size());
}

/**
 * @brief A generator, as WriteGenerator wrote it.
 * @throws std::runtime_error for the one state no seed gives and no draw leaves: it draws zeros
 *         for ever, and a normal draw would never end.
 */
inline std::mt19937 ReadGenerator(ByteReader& in)
{
    std::vector<std::uint32_t> words(artifacts::RandomStateWords);
    in.Words(words.data(), words.size());
    constexpr std::uint32_t UpperBit = 0x80000000U; // Of the first word, the others bits are never read.
    bool const draws = (words[0] & UpperBit) != 0U
        || std::any_of(words.begin() + 1, words.end(), [](std::uint32_t word) { return word != 0U; });
    if (!draws)
    {
        throw std::runtime_error("a random state that draws nothing");
    }
    return artifacts::EngineOfWords(words);
}

} // namespace ppokit::collection
