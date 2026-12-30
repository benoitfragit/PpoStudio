// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/collection_messages.hpp
 * @brief The messages between a training and `ppokit-run serve-collection`, which plays some of its environments elsewhere.
 * @details The training gives orders, each with a number; the other program gives every answer the number of its order. A training that
 * gives a collection up sends the next order at once: what comes later for a former number is dropped. An order is answered by
 * `State` (Prepare, Stage, Weights), by one `Rollout` for each span (Collect) or by `Speed` (Measure); by `Failed` when it cannot be
 * carried out. `Working` says from time to time that it is being played, `Policy` has no answer.
 *
 * Numbers are little-endian and a double travels as its bits. What is read is not trusted: every reader throws std::runtime_error,
 * never reads past the end, and asks for memory in proportion to the message or to the shape that the reader itself knows.
 */
#pragma once

#include "collection.hpp"
#include "ppokit/distributed/bytes.hpp"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ppokit::tools {

enum class CollectionMessageKind : std::uint8_t
{
    Prepare = 1,
    Stage = 2,
    Weights = 3,
    Policy = 4,
    Collect = 5,
    Measure = 6,
    State = 101,
    Rollout = 102,
    Speed = 103,
    Working = 104,
    Failed = 105,
};

struct CollectionMessageHead final
{
    CollectionMessageKind kind = CollectionMessageKind::Working;
    std::uint64_t number = 0;
};

/** @brief A frozen policy of a self-play training. */
struct PolicyMessage final
{
    std::string digest;
    std::string bytes;
};

/** @brief Play for a moment, then answer with `answerBytes` more bytes, to know the speed of the network. */
struct MeasureMessage final
{
    CollectionOrder order;
    std::uint32_t milliseconds = 0;
    std::uint32_t answerBytes = 0;
};

/** @throws std::runtime_error for something else, or for another version of the format. */
CollectionMessageHead HeadOf(distributed::Bytes const& message);

distributed::Bytes Encode(std::uint64_t number, CollectionStart const& start);
distributed::Bytes Encode(std::uint64_t number, StageToPlay const& stage);
distributed::Bytes EncodeWeights(std::uint64_t number, std::vector<double> const& weights);
distributed::Bytes Encode(std::uint64_t number, PolicyMessage const& policy);
distributed::Bytes Encode(std::uint64_t number, CollectionOrder const& order);
distributed::Bytes Encode(std::uint64_t number, MeasureMessage const& measure);
distributed::Bytes Encode(std::uint64_t number, CollectionState const& state);
distributed::Bytes Encode(std::uint64_t number, CollectedSpan const& collected);
distributed::Bytes Encode(std::uint64_t number, PlayingSpeed const& speed, std::size_t moreBytes);
distributed::Bytes EncodeWorking(std::uint64_t number);
distributed::Bytes EncodeFailed(std::uint64_t number, std::string const& reason);

/** @param environments Of the whole training: a span outside it is refused. */
CollectionStart ReadStart(distributed::Bytes const& message, std::size_t environments);
StageToPlay ReadStage(distributed::Bytes const& message);
std::vector<double> ReadWeights(distributed::Bytes const& message);
/** @throws std::runtime_error also when the bytes are not those of the digest, which then names a file. */
PolicyMessage ReadPolicy(distributed::Bytes const& message);
CollectionOrder ReadOrder(distributed::Bytes const& message);
MeasureMessage ReadMeasure(distributed::Bytes const& message);
CollectionState ReadState(distributed::Bytes const& message);
/** @brief The rollout of `span`, whose log has `shape`: RequireSound is still to be asked. */
CollectedSpan ReadRollout(distributed::Bytes const& message, EnvironmentSpan span, LogShape const& shape);
PlayingSpeed ReadSpeed(distributed::Bytes const& message);
std::string ReadFailed(distributed::Bytes const& message);

} // namespace ppokit::tools
