// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "trial_messages.hpp"

#include <algorithm>
#include <iterator>
#include <stdexcept>
#include <utility>

namespace ppokit::tools {
namespace {

using distributed::Bytes;

constexpr std::uint8_t Magic[] = {'P', 'P', 'T', 'R'};
constexpr std::uint8_t FormatVersion = 2;
constexpr std::size_t HeaderSize = sizeof Magic + 2 + sizeof(std::uint64_t);
constexpr char const* KindNames[] = {"sweep", "first_rung", "next_rung"};

Bytes BytesOf(Json const& value)
{
    std::string const text = value.dump();
    return {text.begin(), text.end()};
}

Variant ReadVariant(Json const& value)
{
    Variant variant{value.at("name").get<std::string>(), value.at("values")};
    if (!variant.values.is_object()) throw std::runtime_error("the values of a trial are not an object");
    return variant;
}

/** @brief A whole number of 64 bits: the library would convert any other one, and what is out of range has no conversion. */
std::uint64_t Count(Json const& value, char const* key)
{
    Json const& number = value.at(key);
    if (!number.is_number_unsigned()) throw std::runtime_error(std::string(key) + " of a trial is not a whole number");
    return number.get<std::uint64_t>();
}

std::optional<std::uint64_t> OptionalCount(Json const& value, char const* key)
{
    return value.contains(key) ? std::optional<std::uint64_t>(Count(value, key)) : std::nullopt;
}

} // namespace

Bytes Encode(TrialMessage const& message)
{
    Bytes bytes(std::begin(Magic), std::end(Magic));
    bytes.reserve(HeaderSize + message.contents.size());
    bytes.push_back(FormatVersion);
    bytes.push_back(static_cast<std::uint8_t>(message.kind));
    for (std::size_t byte = 0; byte < sizeof message.trial; ++byte) bytes.push_back(static_cast<std::uint8_t>(message.trial >> (8 * byte)));
    bytes.insert(bytes.end(), message.contents.begin(), message.contents.end());
    return bytes;
}

TrialMessage ReadTrialMessage(Bytes const& bytes)
{
    if (bytes.size() < HeaderSize || !std::equal(std::begin(Magic), std::end(Magic), bytes.begin())) throw std::runtime_error("this is not a message of a trial");
    std::uint8_t const* const fields = bytes.data() + sizeof Magic;
    if (fields[0] != FormatVersion) throw std::runtime_error("this trial is in another version of its format: use the same PPOStudio on every computer");
    if (fields[1] < static_cast<std::uint8_t>(TrialMessageKind::Order) || fields[1] > static_cast<std::uint8_t>(TrialMessageKind::Working))
        throw std::runtime_error("this is no known message of a trial");
    TrialMessage message;
    message.kind = static_cast<TrialMessageKind>(fields[1]);
    for (std::size_t byte = 0; byte < sizeof message.trial; ++byte) message.trial |= static_cast<std::uint64_t>(fields[2 + byte]) << (8 * byte);
    message.contents.assign(bytes.begin() + static_cast<std::ptrdiff_t>(HeaderSize), bytes.end());
    return message;
}

Bytes OrderContents(TrialOrder const& order)
{
    return BytesOf({{"kind", KindNames[static_cast<std::size_t>(order.kind)]}, {"name", order.name}, {"updates", order.rules.updates},
        {"section", order.rules.section}, {"suite", order.rules.suite}, {"rank_by", order.rules.rankBy}, {"threads", order.rules.threads},
        {"settings", {{"name", order.settings.name}, {"values", order.settings.values}}},
        {"weights", {{"name", order.weights.name}, {"values", order.weights.values}}}, {"seed", order.seed}});
}

TrialOrder ReadTrialOrder(Bytes const& contents)
{
    Json const value = Json::parse(contents.begin(), contents.end());
    TrialOrder order;
    auto const kind = std::find(std::begin(KindNames), std::end(KindNames), value.at("kind").get<std::string>());
    if (kind == std::end(KindNames)) throw std::runtime_error("this trial is of no known kind");
    order.kind = static_cast<TrialKind>(kind - std::begin(KindNames));
    order.name = value.at("name").get<std::string>();
    order.rules.updates = Count(value, "updates");
    order.rules.section = value.at("section").get<std::string>();
    order.rules.suite = value.at("suite").get<std::string>();
    order.rules.rankBy = value.at("rank_by").get<std::string>();
    order.rules.threads = std::max<std::size_t>(static_cast<std::size_t>(Count(value, "threads")), 1);
    order.settings = ReadVariant(value.at("settings"));
    order.weights = ReadVariant(value.at("weights"));
    order.seed = Count(value, "seed");
    return order;
}

Bytes ScoreContents(editor::TuneSeedScore const& score)
{
    Json value{{"seed", score.seed}, {"mean_return", score.meanReturn}};
    if (score.score) value["score"] = *score.score;
    if (score.stoppedAt) value["stopped_at"] = *score.stoppedAt;
    if (score.curriculumCompletedAt) value["curriculum_completed_at"] = *score.curriculumCompletedAt;
    return BytesOf(value);
}

editor::TuneSeedScore ReadTrialScore(Bytes const& contents)
{
    Json const value = Json::parse(contents.begin(), contents.end());
    editor::TuneSeedScore score;
    score.seed = Count(value, "seed");
    score.meanReturn = value.at("mean_return").get<double>();
    if (value.contains("score")) score.score = value.at("score").get<double>();
    score.stoppedAt = OptionalCount(value, "stopped_at");
    score.curriculumCompletedAt = OptionalCount(value, "curriculum_completed_at");
    return score;
}

} // namespace ppokit::tools
