// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "collection_messages.hpp"

#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/collection/byte_stream.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace ppokit::tools {
namespace {

using distributed::Bytes;
using Kind = CollectionMessageKind;

constexpr char Magic[] = {'P', 'P', 'C', 'O'};
constexpr std::uint8_t FormatVersion = 1;
constexpr std::size_t HeadSize = sizeof Magic + 2 + sizeof(std::uint64_t);

class Writer final
{
public:
    Writer(Kind kind, std::uint64_t number) : out_(text_)
    {
        for (char const letter : Magic) out_.U8(static_cast<std::uint8_t>(letter));
        out_.U8(FormatVersion);
        out_.U8(static_cast<std::uint8_t>(kind));
        out_.U64(number);
    }

    void Byte(std::uint8_t value) { out_.U8(value); }
    void Number(std::uint64_t value) { out_.U64(value); }
    void Text(std::string_view text) { out_.Text(text); }
    void Double(double value)
    {
        std::uint64_t bits = 0;
        std::memcpy(&bits, &value, sizeof bits);
        out_.U64(bits);
    }
    /** @brief The size of `values`, then each one. */
    template<typename Values, typename Write>
    void Each(Values const& values, Write&& write)
    {
        Number(values.size());
        for (auto const& value : values) write(value);
    }
    void Doubles(std::vector<double> const& values)
    {
        Each(values, [this](double value) { Double(value); });
    }
    void Texts(std::vector<std::string> const& texts)
    {
        Each(texts, [this](std::string const& text) { Text(text); });
    }
    void Numbers(std::vector<std::uint64_t> const& values)
    {
        Each(values, [this](std::uint64_t value) { Number(value); });
    }
    void Reserve(std::size_t size) { out_.Reserve(size); }
    Bytes Take() const { return {text_.begin(), text_.end()}; }

private:
    std::string text_;
    collection::ByteWriter out_;
};

class Reader final
{
public:
    explicit Reader(Bytes const& message, Kind kind) : in_(message.data(), message.size())
    {
        if (HeadOf(message).kind != kind) throw std::runtime_error("another message was expected");
        in_.Take(HeadSize);
    }

    std::uint8_t Byte() { return in_.U8(); }
    bool Flag()
    {
        std::uint8_t const value = in_.U8();
        if (value > 1) throw std::runtime_error("neither yes nor no");
        return value == 1;
    }
    std::uint64_t Number() { return in_.U64(); }
    std::uint32_t Number32()
    {
        std::uint64_t const value = in_.U64();
        if (value > UINT32_MAX) throw std::runtime_error("a number is too large");
        return static_cast<std::uint32_t>(value);
    }
    double Double()
    {
        std::uint64_t const bits = in_.U64();
        double value = 0.0;
        std::memcpy(&value, &bits, sizeof value);
        return value;
    }
    double Finite() { return in_.F64(); }
    std::string Text() { return std::string(in_.Text()); }
    /** @brief A size, then as many values of at least `smallest` bytes. */
    template<typename Value, typename Read>
    std::vector<Value> Each(std::size_t smallest, Read&& read)
    {
        return Each<Value>(smallest, std::numeric_limits<std::size_t>::max(), read);
    }
    /** @brief The same, for at most `most` values: one in memory may be many times larger than in the message. */
    template<typename Value, typename Read>
    std::vector<Value> Each(std::size_t smallest, std::size_t most, Read&& read)
    {
        std::uint64_t const count = Number();
        if (count > most) throw std::runtime_error("more values than there can be");
        if (count > in_.Left() / smallest) throw std::runtime_error("cut short");
        std::vector<Value> values;
        values.reserve(static_cast<std::size_t>(count));
        for (std::uint64_t index = 0; index < count; ++index) values.push_back(read());
        return values;
    }
    std::vector<double> Finites()
    {
        return Each<double>(sizeof(double), [this] { return Finite(); });
    }
    std::vector<std::string> Texts()
    {
        return Each<std::string>(sizeof(std::uint64_t), [this] { return Text(); });
    }
    std::vector<std::uint64_t> Numbers()
    {
        return Each<std::uint64_t>(sizeof(std::uint64_t), [this] { return Number(); });
    }
    std::size_t Left() const noexcept { return in_.Left(); }
    std::string_view Take(std::size_t size) { return in_.Take(size); }
    void End() const { in_.RequireEnd(); }

private:
    collection::ByteReader in_;
};

bool IsDigest(std::string const& text)
{
    return text.size() == 64 && text.find_first_not_of("0123456789abcdef") == std::string::npos;
}

std::string ReadDigest(Reader& in)
{
    std::string digest = in.Text();
    if (!IsDigest(digest)) throw std::runtime_error("this does not name a policy");
    return digest;
}

void Write(Writer& out, CollectionOrder const& order)
{
    out.Texts(order.snapshots);
    out.Texts(order.pool);
}

CollectionOrder ReadOrderFrom(Reader& in)
{
    CollectionOrder order;
    order.snapshots = in.Texts();
    order.pool = in.Each<std::string>(sizeof(std::uint64_t), [&] { return ReadDigest(in); });
    return order;
}

/** @brief The states of the games, which the training writes in its checkpoints: JSON, that holds only UTF-8. */
std::vector<std::string> ReadStates(Reader& in)
{
    std::vector<std::string> states = in.Texts();
    for (std::string const& state : states)
        if (!distributed::IsUtf8(state)) throw std::runtime_error("the state of a game is not a text");
    return states;
}

runtime::StepEnd ReadEnd(std::uint8_t byte)
{
    if (byte > static_cast<std::uint8_t>(runtime::StepEnd::Truncated)) throw std::runtime_error("an unknown end of step");
    return static_cast<runtime::StepEnd>(byte);
}

} // namespace

CollectionMessageHead HeadOf(Bytes const& message)
{
    if (message.size() < HeadSize || !std::equal(std::begin(Magic), std::end(Magic), message.begin()))
        throw std::runtime_error("this is not a message of a collection");
    collection::ByteReader in(message.data() + sizeof Magic, message.size() - sizeof Magic);
    if (in.U8() != FormatVersion) throw std::runtime_error("the collection messages of another PPOStudio");
    std::uint8_t const kind = in.U8();
    bool const known = (kind >= static_cast<std::uint8_t>(Kind::Prepare) && kind <= static_cast<std::uint8_t>(Kind::Measure))
        || (kind >= static_cast<std::uint8_t>(Kind::State) && kind <= static_cast<std::uint8_t>(Kind::Failed));
    if (!known) throw std::runtime_error("an unknown message of a collection");
    return {static_cast<Kind>(kind), in.U64()};
}

Bytes Encode(std::uint64_t number, CollectionStart const& start)
{
    Writer out(Kind::Prepare, number);
    out.Number(start.span.first);
    out.Number(start.span.count);
    out.Number(start.seed);
    for (auto const& state : start.states)
    {
        out.Byte(state ? 1 : 0);
        if (state) out.Text(*state);
    }
    out.Byte(start.stage ? 1 : 0);
    if (start.stage)
    {
        out.Text(start.stage->name);
        out.Text(start.stage->payload);
    }
    out.Doubles(start.weights);
    out.Byte(start.matches ? 1 : 0);
    if (start.matches)
    {
        out.Double(start.matches->scripted);
        out.Text(start.matches->script);
        out.Number(start.matches->seed);
        for (std::uint64_t const draws : start.matchDraws) out.Number(draws);
    }
    return out.Take();
}

CollectionStart ReadStart(Bytes const& message, std::size_t environments)
{
    Reader in(message, Kind::Prepare);
    std::uint64_t const first = in.Number();
    std::uint64_t const count = in.Number();
    if (count == 0 || first >= environments || count > environments - first) throw std::runtime_error("environments that the training does not have");
    CollectionStart start;
    start.span = {static_cast<std::size_t>(first), static_cast<std::size_t>(count)};
    start.seed = in.Number();
    for (std::size_t index = 0; index < start.span.count; ++index)
        start.states.push_back(in.Flag() ? std::optional<std::string>(in.Text()) : std::nullopt);
    if (in.Flag())
    {
        std::string name = in.Text();
        start.stage = StageToPlay{std::move(name), in.Text()};
    }
    start.weights = in.Finites();
    if (in.Flag())
    {
        MatchTerms terms;
        terms.scripted = in.Finite();
        if (terms.scripted < 0.0 || terms.scripted > 1.0) throw std::runtime_error("an impossible share of matches");
        terms.script = in.Text();
        terms.seed = in.Number();
        start.matches = std::move(terms);
        for (std::size_t index = 0; index < start.span.count; ++index) start.matchDraws.push_back(in.Number());
    }
    in.End();
    return start;
}

Bytes Encode(std::uint64_t number, StageToPlay const& stage)
{
    Writer out(Kind::Stage, number);
    out.Text(stage.name);
    out.Text(stage.payload);
    return out.Take();
}

StageToPlay ReadStage(Bytes const& message)
{
    Reader in(message, Kind::Stage);
    StageToPlay stage;
    stage.name = in.Text();
    stage.payload = in.Text();
    in.End();
    return stage;
}

Bytes EncodeWeights(std::uint64_t number, std::vector<double> const& weights)
{
    Writer out(Kind::Weights, number);
    out.Doubles(weights);
    return out.Take();
}

std::vector<double> ReadWeights(Bytes const& message)
{
    Reader in(message, Kind::Weights);
    std::vector<double> weights = in.Finites();
    in.End();
    return weights;
}

Bytes Encode(std::uint64_t number, PolicyMessage const& policy)
{
    Writer out(Kind::Policy, number);
    out.Text(policy.digest);
    out.Text(policy.bytes);
    return out.Take();
}

PolicyMessage ReadPolicy(Bytes const& message)
{
    Reader in(message, Kind::Policy);
    PolicyMessage policy;
    policy.digest = ReadDigest(in);
    policy.bytes = in.Text();
    in.End();
    if (artifacts::Sha256Hex(policy.bytes) != policy.digest) throw std::runtime_error("a policy was damaged on its way");
    return policy;
}

Bytes Encode(std::uint64_t number, CollectionOrder const& order)
{
    Writer out(Kind::Collect, number);
    Write(out, order);
    return out.Take();
}

CollectionOrder ReadOrder(Bytes const& message)
{
    Reader in(message, Kind::Collect);
    CollectionOrder order = ReadOrderFrom(in);
    in.End();
    return order;
}

Bytes Encode(std::uint64_t number, MeasureMessage const& measure)
{
    Writer out(Kind::Measure, number);
    Write(out, measure.order);
    out.Number(measure.milliseconds);
    out.Number(measure.answerBytes);
    return out.Take();
}

MeasureMessage ReadMeasure(Bytes const& message)
{
    Reader in(message, Kind::Measure);
    MeasureMessage measure;
    measure.order = ReadOrderFrom(in);
    measure.milliseconds = in.Number32();
    measure.answerBytes = in.Number32();
    if (measure.answerBytes > distributed::MaximumProgramMessage / 2) throw std::runtime_error("too long an answer is asked for");
    in.End();
    return measure;
}

Bytes Encode(std::uint64_t number, CollectionState const& state)
{
    Writer out(Kind::State, number);
    out.Doubles(state.weights);
    out.Texts(state.states);
    return out.Take();
}

CollectionState ReadState(Bytes const& message)
{
    Reader in(message, Kind::State);
    CollectionState state;
    state.weights = in.Finites();
    state.states = ReadStates(in);
    in.End();
    return state;
}

Bytes Encode(std::uint64_t number, CollectedSpan const& collected)
{
    CollectionLog const& log = collected.log;
    Writer out(Kind::Rollout, number);
    out.Reserve(collected.segment.size() + log.acted.size() * (1 + sizeof(double) * (1 + log.shape.channels)) + log.ends.size());
    out.Number(log.span.first);
    out.Number(log.span.count);
    for (std::size_t row = 0; row < log.ends.size(); ++row)
    {
        out.Byte(static_cast<std::uint8_t>(log.ends[row]));
        for (std::size_t agent = 0; agent < log.shape.agents; ++agent)
        {
            // An absent agent takes one byte.
            std::size_t const acting = row * log.shape.agents + agent;
            out.Byte(log.acted[acting]);
            if (log.acted[acting] == 0) continue;
            out.Double(log.rewards[acting]);
            for (std::size_t channel = 0; channel < log.shape.channels; ++channel) out.Double(log.channels[acting * log.shape.channels + channel]);
        }
    }
    out.Each(log.episodes, [&](EndedEpisode const& episode) {
        for (double const metric : episode.metrics) out.Double(metric);
        out.Byte(episode.match ? 1 : 0);
        if (!episode.match) return;
        out.Byte(static_cast<std::uint8_t>(episode.match->result + 1));
        out.Text(episode.match->opponent);
    });
    out.Texts(log.states);
    out.Numbers(log.matchDraws);
    for (double const seconds : {log.decideSeconds, log.environmentSeconds, log.recordSeconds}) out.Double(seconds);
    out.Text(collected.segment);
    return out.Take();
}

CollectedSpan ReadRollout(Bytes const& message, EnvironmentSpan span, LogShape const& shape)
{
    Reader in(message, Kind::Rollout);
    if (in.Number() != span.first || in.Number() != span.count) throw std::runtime_error("the steps of other environments");
    // A step takes a byte, and one for each agent: a message too short for the shape asks for no memory.
    if (in.Left() / (1 + shape.agents) < shape.steps * span.count) throw std::runtime_error("cut short");
    CollectedSpan collected{{}, CollectionLog(span, shape)};
    CollectionLog& log = collected.log;
    for (std::size_t row = 0; row < log.ends.size(); ++row)
    {
        log.ends[row] = ReadEnd(in.Byte());
        for (std::size_t agent = 0; agent < shape.agents; ++agent)
        {
            std::size_t const acting = row * shape.agents + agent;
            if (!in.Flag()) continue;
            log.acted[acting] = 1;
            log.rewards[acting] = in.Finite();
            for (std::size_t channel = 0; channel < shape.channels; ++channel) log.channels[acting * shape.channels + channel] = in.Double();
        }
    }
    auto const ended = static_cast<std::size_t>(std::count_if(log.ends.begin(), log.ends.end(), [](runtime::StepEnd end) { return runtime::EndsEpisode(end); }));
    log.episodes = in.Each<EndedEpisode>(1 + shape.metrics * sizeof(double), ended, [&] {
        EndedEpisode episode;
        for (std::size_t metric = 0; metric < shape.metrics; ++metric) episode.metrics.push_back(in.Double());
        if (!in.Flag()) return episode;
        EndedMatch match;
        match.result = static_cast<int>(in.Byte()) - 1;
        match.opponent = in.Text();
        if (!match.opponent.empty() && !IsDigest(match.opponent)) throw std::runtime_error("this does not name a policy");
        episode.match = std::move(match);
        return episode;
    });
    log.states = ReadStates(in);
    log.matchDraws = in.Numbers();
    for (double* const seconds : {&log.decideSeconds, &log.environmentSeconds, &log.recordSeconds})
    {
        *seconds = in.Finite();
        if (*seconds < 0.0) throw std::runtime_error("a time before the start");
    }
    collected.segment = in.Text();
    in.End();
    return collected;
}

Bytes Encode(std::uint64_t number, PlayingSpeed const& speed, std::size_t moreBytes)
{
    Writer out(Kind::Speed, number);
    out.Number(speed.steps);
    out.Double(speed.seconds);
    Bytes message = out.Take();
    message.resize(message.size() + moreBytes, 0);
    return message;
}

PlayingSpeed ReadSpeed(Bytes const& message)
{
    Reader in(message, Kind::Speed);
    PlayingSpeed speed;
    speed.steps = in.Number32();
    speed.seconds = in.Finite();
    if (speed.steps == 0 || speed.seconds <= 0.0) throw std::runtime_error("it played nothing");
    return speed;
}

Bytes EncodeWorking(std::uint64_t number) { return Writer(Kind::Working, number).Take(); }

Bytes EncodeFailed(std::uint64_t number, std::string const& reason)
{
    Writer out(Kind::Failed, number);
    out.Text(reason);
    return out.Take();
}

std::string ReadFailed(Bytes const& message)
{
    Reader in(message, Kind::Failed);
    std::string reason = in.Text();
    in.End();
    return reason;
}

} // namespace ppokit::tools
