// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/compute/recipe.cpp
 * @brief The recipe of each block, and the hash of a computation.
 */
#include "ppokit/compute/recipe.hpp"

#include "ppokit/artifacts/sha256.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>

namespace ppokit::compute {
namespace {

using schema::ComputeBlock;
using schema::ComputeType;
using Values = std::vector<std::uint32_t>;

constexpr double Pi = 3.141592653589793;
constexpr double TwoPi = 6.283185307179586;

/** @brief Whether the set that the input `set` reads has an entity at this place. */
std::uint32_t Presence(Recipe& recipe, ComputeBlock const& set, std::size_t entity, std::uint32_t name)
{
    return recipe.AddSignal(static_cast<std::uint32_t>(set.signal), static_cast<std::uint32_t>(set.capacity * set.size + entity), name);
}

/**
 * @brief Calls `write` for each place of a set, once without a set.
 * @details It writes the same terms for each entity: those of a later one say which they repeat.
 */
template<typename Write>
void EachEntity(Recipe& recipe, std::size_t capacity, Write&& write)
{
    std::size_t const first = recipe.terms.size();
    for (std::size_t entity = 0; entity < std::max<std::size_t>(1, capacity); ++entity)
    {
        std::size_t const start = recipe.terms.size();
        write(entity);
        for (std::size_t term = start; term < recipe.terms.size(); ++term)
            recipe.terms[term].first = static_cast<std::uint32_t>(first + term - start);
    }
}

/** @brief Writes the operations of one block, all in its precision. */
class Writer final
{
public:
    Writer(Recipe& recipe, std::vector<ComputeBlock> const& blocks, std::size_t block)
        : recipe_(recipe), blocks_(blocks), block_(blocks[block]), name_(static_cast<std::uint32_t>(block))
    {
    }

    std::uint32_t Constant(double value)
    {
        return recipe_.AddConstant(block_.single ? static_cast<double>(static_cast<float>(value)) : value, name_);
    }
    std::uint32_t operator()(Operation operation, std::uint32_t a, std::uint32_t b = 0, std::uint32_t c = 0)
    {
        return recipe_.Add(operation, block_.single, name_, a, b, c);
    }

    /** @brief The values of each port, for one entity; a computation in single precision reads them as `float`. */
    std::vector<Values> Inputs(std::vector<Values> const& computed, std::size_t entity)
    {
        std::vector<Values> inputs;
        for (schema::ComputePort const& port : block_.ports)
        {
            Values values;
            if (port.source)
            {
                ComputeBlock const& source = blocks_[*port.source];
                std::uint32_t const* const from = computed[*port.source].data() + (source.entities ? entity * source.size : 0);
                for (std::size_t value = 0; value < source.size; ++value)
                    values.push_back(block_.single ? (*this)(Operation::ToSingle, from[value]) : from[value]);
            }
            else
                for (double const value : port.constants) values.push_back(Constant(value));
            inputs.push_back(std::move(values));
        }
        return inputs;
    }

    /** @brief The values of the block; those of each entity, one entity after the other, when it gives a set. */
    Values Write(std::vector<Values> const& computed)
    {
        if (block_.type >= ComputeType::SetCount) return Gather(computed);
        Values all;
        EachEntity(recipe_, block_.capacity, [&](std::size_t entity) {
            Values const own = WriteOne(computed, entity);
            all.insert(all.end(), own.begin(), own.end());
        });
        return all;
    }

private:
    Values WriteOne(std::vector<Values> const& computed, std::size_t entity)
    {
        std::vector<Values> const in = Inputs(computed, entity);
        auto const at = [&](std::size_t port, std::size_t index) { return in[port][in[port].size() == 1 ? 0 : index]; };
        auto const each = [&](auto&& one) {
            Values out;
            for (std::size_t index = 0; index < block_.size; ++index) out.push_back(one(index));
            return out;
        };
        auto const direct = [&](Operation operation) {
            return each([&](std::size_t k) {
                return (*this)(operation, at(0, k), in.size() > 1 ? at(1, k) : 0, in.size() > 2 ? at(2, k) : 0);
            });
        };
        switch (block_.type)
        {
        case ComputeType::Input:
            return each([&](std::size_t k) {
                return recipe_.AddSignal(static_cast<std::uint32_t>(block_.signal), static_cast<std::uint32_t>(entity * block_.size + k), name_);
            });
        case ComputeType::SetPresent:
            return {Presence(recipe_, blocks_[*block_.entities], entity, name_)};
        case ComputeType::Policy:
        {
            std::uint32_t const index = static_cast<std::uint32_t>(recipe_.policies.size());
            PolicyCall& call = recipe_.policies.emplace_back();
            call.spec = *block_.policy;
            for (Values const& port : in) call.inputs.insert(call.inputs.end(), port.begin(), port.end());
            return each([&](std::size_t k) {
                Term term;
                term.kind = TermKind::Policy;
                term.signal = index;
                term.component = static_cast<std::uint32_t>(k);
                term.block = name_;
                term.first = static_cast<std::uint32_t>(recipe_.terms.size());
                recipe_.terms.push_back(term);
                return static_cast<std::uint32_t>(recipe_.terms.size() - 1);
            });
        }
        case ComputeType::Concat:
        {
            Values all;
            for (Values const& values : in) all.insert(all.end(), values.begin(), values.end());
            return all;
        }
        case ComputeType::Select:
            return each([&](std::size_t k) { return in[0][block_.indices[k]]; });
        case ComputeType::Subtract:
            return direct(Operation::Subtract);
        case ComputeType::Multiply:
            return direct(Operation::Multiply);
        case ComputeType::Divide:
            return direct(Operation::Divide);
        case ComputeType::Sine:
            return direct(Operation::Sine);
        case ComputeType::Cosine:
            return direct(Operation::Cosine);
        case ComputeType::ArcSine:
            return direct(Operation::ArcSine);
        case ComputeType::Add:
            return direct(Operation::Add);
        case ComputeType::Absolute:
            return direct(Operation::Absolute);
        case ComputeType::SquareRoot:
            return direct(Operation::SquareRoot);
        case ComputeType::HyperbolicTangent:
            return direct(Operation::HyperbolicTangent);
        case ComputeType::ArcTangent:
            return direct(Operation::ArcTangent);
        case ComputeType::Minimum:
            return direct(Operation::Minimum);
        case ComputeType::Maximum:
            return direct(Operation::Maximum);
        case ComputeType::Exponential:
            return direct(Operation::Exponential);
        case ComputeType::Logarithm:
            return direct(Operation::Logarithm);
        case ComputeType::Dot:
        {
            Values left;
            Values right;
            for (std::size_t index = 0; index < std::max(in[0].size(), in[1].size()); ++index)
            {
                left.push_back(at(0, index));
                right.push_back(at(1, index));
            }
            return {Dot(left, right)};
        }
        case ComputeType::Delay:
        case ComputeType::Change:
        case ComputeType::Smooth:
        case ComputeType::Total:
            return each([&](std::size_t k) { return Remember(at(0, k), k); });
        case ComputeType::Clamp:
            return direct(Operation::Clamp);
        case ComputeType::Less:
            return direct(Operation::Less);
        case ComputeType::Greater:
            return direct(Operation::Greater);
        case ComputeType::If:
            return direct(Operation::Choose);
        case ComputeType::Length:
            return {(*this)(Operation::SquareRoot, Dot(in[0], in[0]))};
        case ComputeType::Range:
            return each([&](std::size_t k) { return Range(at(0, k), at(1, k), at(2, k)); });
        case ComputeType::SoftSaturate:
            return each([&](std::size_t k) { return SoftSaturate(at(0, k)); });
        case ComputeType::WrapAngle:
            return each([&](std::size_t k) { return WrapAngle(at(0, k)); });
        case ComputeType::ToBodyFrame:
            return ToBodyFrame(in[0], in[1][0], in[2][0], in[3][0]);
        default:
            break;
        }
        throw std::logic_error("a block without a recipe");
    }

    std::uint32_t Watched(Watch watch, Operation operation, std::uint32_t a, std::uint32_t b = 0, std::uint32_t c = 0)
    {
        std::uint32_t const term = (*this)(operation, a, b, c);
        recipe_.terms[term].watch = watch;
        return term;
    }

    /** @brief One value of a block that remembers. At the first step, all it could have kept is the value it reads. */
    std::uint32_t Remember(std::uint32_t value, std::size_t index)
    {
        auto const signal = static_cast<std::uint32_t>(block_.signal);
        std::uint32_t const follows = recipe_.AddSignal(signal, 0, name_);
        // Written by the block, not by its author: whoever compares the sides played is not asked for a first step.
        auto const unlessFirst = [&](std::uint32_t then, std::uint32_t first) { return Watched(Watch::Nothing, Operation::Choose, follows, then, first); };
        std::size_t const place = block_.memory + index * block_.steps;
        if (recipe_.kept.empty()) recipe_.kept.push_back(recipe_.AddConstant(1.0, name_));
        recipe_.kept.resize(std::max(recipe_.kept.size(), place + block_.steps));
        if (block_.type == ComputeType::Delay)
        {
            // The last value first: each one goes a place further at every step.
            std::uint32_t given = value;
            for (std::size_t step = 0; step < block_.steps; ++step)
            {
                recipe_.kept[place + step] = given;
                given = unlessFirst(recipe_.AddSignal(signal, static_cast<std::uint32_t>(place + step), name_), value);
            }
            return given;
        }
        std::uint32_t const last = recipe_.AddSignal(signal, static_cast<std::uint32_t>(place), name_);
        if (block_.type == ComputeType::Change)
        {
            recipe_.kept[place] = value;
            return (*this)(Operation::Subtract, value, unlessFirst(last, value));
        }
        std::uint32_t const next = block_.type == ComputeType::Total
            ? (*this)(Operation::Add, last, value)
            : (*this)(Operation::Add, (*this)(Operation::Multiply, Constant(block_.keep), last),
                  (*this)(Operation::Multiply, Constant(1.0 - block_.keep), value));
        recipe_.kept[place] = unlessFirst(next, value);
        return recipe_.kept[place];
    }

    /**
     * @brief The entities present, in the order of their places, gathered in one value for each of theirs.
     * @details An empty place costs a test: what its value would need is not computed.
     */
    Values Gather(std::vector<Values> const& computed)
    {
        ComputeBlock const& set = blocks_[*blocks_[*block_.ports[0].source].entities];
        bool const smallest = block_.type == ComputeType::SetMinimum || block_.type == ComputeType::SetNearest;
        bool const sums = block_.type == ComputeType::SetSum || block_.type == ComputeType::SetMean;
        double const infinity = std::numeric_limits<double>::infinity();
        std::uint32_t const start = Constant(sums ? 0.0 : smallest ? infinity : -infinity);
        Values values(block_.type == ComputeType::SetCount ? 0 : block_.size, start);
        std::uint32_t best = start;
        std::uint32_t const one = Constant(1.0);
        std::uint32_t const zero = Constant(0.0);
        std::uint32_t count = zero;
        EachEntity(recipe_, set.capacity, [&](std::size_t entity) {
            std::uint32_t const present = Presence(recipe_, set, entity, name_);
            // An entity takes the place of what was gathered before it, or leaves it.
            auto const where = [&](std::uint32_t condition, std::uint32_t taken, std::uint32_t kept) {
                return Watched(Watch::Nothing, Operation::Choose, condition, taken, kept);
            };
            count = where(present, (*this)(Operation::Add, count, one), count);
            if (values.empty()) return;
            std::vector<Values> const in = Inputs(computed, entity);
            std::uint32_t taken = present;
            if (block_.type == ComputeType::SetNearest)
            {
                taken = where(present, Watched(Watch::Best, Operation::Less, in[1][0], best), zero);
                best = where(taken, in[1][0], best);
            }
            for (std::size_t value = 0; value < values.size(); ++value)
            {
                std::uint32_t const own = in[0][value];
                std::uint32_t const gathered = sums ? (*this)(Operation::Add, values[value], own)
                    : block_.type == ComputeType::SetNearest
                    ? own
                    : Watched(Watch::Best, smallest ? Operation::Minimum : Operation::Maximum, values[value], own);
                values[value] = where(taken, gathered, values[value]);
            }
        });
        if (block_.type == ComputeType::SetCount) return {count};
        if (block_.type == ComputeType::SetSum) return values;
        std::uint32_t const otherwise = Constant(block_.otherwise);
        for (std::uint32_t& value : values)
        {
            std::uint32_t const filled = block_.type == ComputeType::SetMean ? (*this)(Operation::Divide, value, count) : value;
            value = Watched(Watch::Filled, Operation::Choose, count, filled, otherwise);
        }
        return values;
    }

    /** @brief ((a0 b0 + a1 b1) + a2 b2) + ... */
    std::uint32_t Dot(Values const& a, Values const& b)
    {
        std::uint32_t sum = (*this)(Operation::Multiply, a[0], b[0]);
        for (std::size_t index = 1; index < a.size(); ++index)
            sum = (*this)(Operation::Add, sum, (*this)(Operation::Multiply, a[index], b[index]));
        return sum;
    }

    /** @brief 2 ((x - low) / (high - low)) - 1 */
    std::uint32_t Range(std::uint32_t x, std::uint32_t low, std::uint32_t high)
    {
        std::uint32_t const part = (*this)(Operation::Divide, (*this)(Operation::Subtract, x, low), (*this)(Operation::Subtract, high, low));
        return (*this)(Operation::Subtract, (*this)(Operation::Multiply, Constant(2.0), part), Constant(1.0));
    }

    /** @brief abs(z) <= 1 ? z : copysign(1 + tanh(abs(z) - 1), z) */
    std::uint32_t SoftSaturate(std::uint32_t z)
    {
        std::uint32_t const magnitude = (*this)(Operation::Absolute, z);
        std::uint32_t const one = Constant(1.0);
        std::uint32_t const inside = (*this)(Operation::LessEqual, magnitude, one);
        std::uint32_t const beyond = (*this)(Operation::HyperbolicTangent, (*this)(Operation::Subtract, magnitude, one));
        return (*this)(Operation::Choose, inside, z, (*this)(Operation::CopySign, (*this)(Operation::Add, one, beyond), z));
    }

    /** @brief r = remainder(x, 2 pi); r <= -pi ? pi : r */
    std::uint32_t WrapAngle(std::uint32_t x)
    {
        std::uint32_t const wrapped = (*this)(Operation::Remainder, x, Constant(TwoPi));
        std::uint32_t const pi = Constant(Pi);
        return (*this)(Operation::Choose, (*this)(Operation::LessEqual, wrapped, (*this)(Operation::Negate, pi)), pi, wrapped);
    }

    /**
     * @brief The transpose of the attitude applied to `v`: heading, then pitch, then roll.
     * @details Its columns are the forward, right and up axes of the aircraft, in north, east, up; a roll to the
     * right and a nose up are positive, a heading goes from the north to the east.
     */
    Values ToBodyFrame(Values const& v, std::uint32_t roll, std::uint32_t pitch, std::uint32_t heading)
    {
        auto const times = [&](std::uint32_t a, std::uint32_t b) { return (*this)(Operation::Multiply, a, b); };
        std::uint32_t const sr = (*this)(Operation::Sine, roll);
        std::uint32_t const cr = (*this)(Operation::Cosine, roll);
        std::uint32_t const sp = (*this)(Operation::Sine, pitch);
        std::uint32_t const cp = (*this)(Operation::Cosine, pitch);
        std::uint32_t const sh = (*this)(Operation::Sine, heading);
        std::uint32_t const ch = (*this)(Operation::Cosine, heading);
        Values const forward{times(cp, ch), times(cp, sh), sp};
        Values const right{(*this)(Operation::Subtract, times(times(sr, sp), ch), times(cr, sh)),
            (*this)(Operation::Add, times(times(sr, sp), sh), times(cr, ch)), times((*this)(Operation::Negate, sr), cp)};
        Values const up{(*this)(Operation::Negate, (*this)(Operation::Add, times(times(cr, sp), ch), times(sr, sh))),
            (*this)(Operation::Negate, (*this)(Operation::Subtract, times(times(cr, sp), sh), times(sr, ch))), times(cr, cp)};
        return {Dot(forward, v), Dot(right, v), Dot(up, v)};
    }

    Recipe& recipe_;
    std::vector<ComputeBlock> const& blocks_;
    ComputeBlock const& block_;
    std::uint32_t name_;
};

/** @brief A text and its length, so that two texts in a row are read in one way only. */
void Append(std::string& canonical, std::string const& text)
{
    canonical += std::to_string(text.size());
    canonical += ':';
    canonical += text;
}

std::uint64_t HashOf(std::string const& canonical)
{
    return std::stoull(artifacts::Sha256Hex(canonical).substr(0, 16), nullptr, 16);
}

std::string Bits(double value)
{
    std::uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof bits);
    return std::to_string(bits);
}

/** @brief The values of each block, in the order of `blocks`. */
std::vector<Values> WriteBlocks(Recipe& recipe, std::vector<ComputeBlock> const& blocks)
{
    std::vector<Values> computed;
    for (std::size_t block = 0; block < blocks.size(); ++block)
    {
        recipe.blocks.push_back(blocks[block].name);
        computed.push_back(Writer(recipe, blocks, block).Write(computed));
        recipe.values.push_back(computed.back());
    }
    return computed;
}

/** @brief Hash the entire call once even when many outputs are read. The folder name is not part of its identity. */
std::string PolicyDigest(PolicyCall const& call, std::vector<std::string> const& digests)
{
    std::string canonical = "policy/1 ";
    Append(canonical, std::to_string(call.spec.every));
    for (auto const& [file, hash] : call.spec.sha256)
    {
        Append(canonical, file);
        Append(canonical, hash);
    }
    canonical += " inputs ";
    for (std::uint32_t const input : call.inputs) Append(canonical, digests[input]);
    return artifacts::Sha256Hex(canonical);
}

} // namespace

std::uint32_t Recipe::AddSignal(std::uint32_t signal, std::uint32_t component, std::uint32_t block)
{
    Term term;
    term.kind = TermKind::Signal;
    term.signal = signal;
    term.component = component;
    term.block = block;
    term.first = static_cast<std::uint32_t>(terms.size());
    terms.push_back(term);
    return static_cast<std::uint32_t>(terms.size() - 1);
}

std::uint32_t Recipe::AddConstant(double value, std::uint32_t block)
{
    Term term;
    term.constant = value;
    term.block = block;
    term.first = static_cast<std::uint32_t>(terms.size());
    terms.push_back(term);
    return static_cast<std::uint32_t>(terms.size() - 1);
}

std::uint32_t Recipe::Add(Operation operation, bool single, std::uint32_t block, std::uint32_t a, std::uint32_t b, std::uint32_t c)
{
    Term term;
    term.kind = TermKind::Operation;
    term.operation = operation;
    term.single = single;
    term.arguments = {a, b, c};
    term.block = block;
    term.first = static_cast<std::uint32_t>(terms.size());
    for (std::size_t index = 0; index < ArgumentCount(operation); ++index)
        if (term.arguments[index] >= terms.size()) throw std::logic_error("an operation reads the terms before it");
    terms.push_back(term);
    return static_cast<std::uint32_t>(terms.size() - 1);
}

Recipe Expand(schema::ComputeSchema const& compute)
{
    Recipe recipe;
    recipe.signals = compute.signals;
    std::vector<Values> const computed = WriteBlocks(recipe, compute.blocks);
    for (schema::ComputeGroup const& group : compute.groups)
    {
        recipe.groups.push_back({group.name, group.native, group.Size(), group.capacity});
        std::uint32_t const nobody = group.entities ? recipe.AddConstant(0.0, 0) : 0;
        EachEntity(recipe, group.capacity, [&](std::size_t entity) {
            for (schema::ComputeField const& field : group.fields)
            {
                ComputeBlock const& block = compute.blocks[field.block];
                auto const name = static_cast<std::uint32_t>(field.block);
                std::uint32_t value = computed[field.block][block.entities ? entity : 0];
                if (group.entities && block.type != ComputeType::SetPresent)
                {
                    value = recipe.Add(Operation::Choose, false, name, Presence(recipe, compute.blocks[*group.entities], entity, name), value, nobody);
                    recipe.terms[value].watch = Watch::Place;
                }
                recipe.outputs.push_back({group.name + "." + field.name, value, name, std::nullopt});
                if (group.entities) recipe.outputs.back().entity = static_cast<std::uint32_t>(entity);
            }
        });
    }
    return recipe;
}

Recipe ExpandRewards(schema::ComputeRewards const& rewards)
{
    Recipe recipe;
    recipe.purpose = "reward";
    recipe.signals = rewards.signals;
    std::vector<Values> const computed = WriteBlocks(recipe, rewards.blocks);
    for (schema::ComputeReward const& channel : rewards.channels)
        recipe.outputs.push_back({channel.name, computed[channel.block][0], static_cast<std::uint32_t>(channel.block), std::nullopt});
    return recipe;
}

Recipe ExpandActions(schema::ComputeActions const& actions)
{
    Recipe recipe;
    recipe.purpose = "command";
    recipe.signals = actions.signals;
    std::vector<Values> const computed = WriteBlocks(recipe, actions.blocks);
    recipe.groups.push_back({"commands", false, actions.commands.size(), 0});
    for (schema::ComputeCommand const& command : actions.commands)
        recipe.outputs.push_back({command.name, computed[command.block][0], static_cast<std::uint32_t>(command.block), std::nullopt});
    return recipe;
}

std::vector<double> Evaluate(Recipe const& recipe, double const* signals, std::vector<double> const& policies)
{
    std::vector<std::size_t> firstOfPolicy;
    std::size_t outputs = 0;
    for (PolicyCall const& call : recipe.policies)
    {
        firstOfPolicy.push_back(outputs);
        outputs += call.spec.outputs.size();
    }
    std::vector<std::size_t> first;
    std::size_t size = 0;
    for (schema::SignalSpec const& signal : recipe.signals)
    {
        first.push_back(size);
        size += signal.size;
    }
    std::vector<double> values(recipe.terms.size());
    for (std::size_t index = 0; index < values.size(); ++index)
    {
        Term const& term = recipe.terms[index];
        auto const& a = term.arguments;
        if (term.kind == TermKind::Constant)
            values[index] = term.constant;
        else if (term.kind == TermKind::Signal)
            values[index] = signals[first[term.signal] + term.component];
        else if (term.kind == TermKind::Policy)
            values[index] = policies.size() == outputs ? policies[firstOfPolicy[term.signal] + term.component] : std::numeric_limits<double>::quiet_NaN();
        else
            values[index] = Apply(term.operation, term.single, values[a[0]], values[a[1]], values[a[2]]);
    }
    return values;
}

std::optional<std::uint64_t> ComputationHash(Recipe const& recipe)
{
    if (recipe.outputs.empty()) return std::nullopt;
    std::vector<std::string> digests;
    digests.reserve(recipe.terms.size());
    std::vector<std::string> policies(recipe.policies.size());
    for (Term const& term : recipe.terms)
    {
        std::string canonical;
        switch (term.kind)
        {
        case TermKind::Signal:
        {
            schema::SignalSpec const& signal = recipe.signals[term.signal];
            canonical = "signal ";
            Append(canonical, signal.name);
            Append(canonical, schema::SignalKindName(signal.kind));
            Append(canonical, std::to_string(signal.size));
            Append(canonical, signal.unit);
            for (std::string const& name : signal.names) Append(canonical, name);
            if (signal.team) canonical += "team ";
            Append(canonical, "value " + std::to_string(term.component));
            break;
        }
        case TermKind::Constant:
            canonical = "constant " + Bits(term.constant);
            break;
        case TermKind::Policy:
        {
            std::string& digest = policies[term.signal];
            if (digest.empty()) digest = PolicyDigest(recipe.policies[term.signal], digests);
            canonical = "policy " + digest + " value " + std::to_string(term.component);
            break;
        }
        case TermKind::Operation:
            canonical = std::string(OperationName(term.operation)) + (term.single ? " float" : " double");
            for (std::size_t index = 0; index < ArgumentCount(term.operation); ++index) canonical += " " + digests[term.arguments[index]];
            break;
        }
        digests.push_back(artifacts::Sha256Hex(canonical));
    }
    std::string canonical = "ppokit.compute/1";
    // Every policy runs, even one whose outputs a later select drops. Keep their pins independent of drawing order.
    for (std::string const& digest : std::set<std::string>(policies.begin(), policies.end())) canonical += " policy " + digest;
    std::size_t output = 0;
    for (OutputGroup const& group : recipe.groups)
    {
        canonical += group.native ? " native " : " computed";
        if (group.native) Append(canonical, group.name);
        if (group.capacity != 0) canonical += " set " + std::to_string(group.capacity);
        for (std::size_t index = 0; index < group.outputs; ++index) canonical += " " + digests[recipe.outputs[output++].term];
    }
    if (!recipe.kept.empty()) canonical += " kept";
    for (std::uint32_t const term : recipe.kept) canonical += " " + digests[term];
    return HashOf(canonical);
}

std::optional<std::uint64_t> ComputationHash(schema::ComputeSchema const& compute)
{
    std::optional<std::uint64_t> const observation = ComputationHash(Expand(compute));
    std::optional<std::uint64_t> const commands = ComputationHash(ExpandActions(compute.actions));
    if (!commands) return observation;
    std::string canonical = "ppokit.compute/1 actions " + (observation ? std::to_string(*observation) : "native") + " " + std::to_string(*commands);
    for (schema::ComputeCommand const& command : compute.actions.commands) Append(canonical, command.name);
    return HashOf(canonical);
}

} // namespace ppokit::compute
