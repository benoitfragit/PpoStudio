// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/compute/recipe.cpp
 * @brief The recipe of each block, and the hash of a computation.
 */
#include "ppokit/compute/recipe.hpp"

#include "ppokit/artifacts/sha256.hpp"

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

/** @brief Writes the operations of one block, all in its precision. */
class Writer final
{
public:
    Writer(Recipe& recipe, ComputeBlock const& block, std::uint32_t name) : recipe_(recipe), block_(block), name_(name) {}

    std::uint32_t Constant(double value)
    {
        return recipe_.AddConstant(block_.single ? static_cast<double>(static_cast<float>(value)) : value, name_);
    }
    std::uint32_t operator()(Operation operation, std::uint32_t a, std::uint32_t b = 0, std::uint32_t c = 0)
    {
        return recipe_.Add(operation, block_.single, name_, a, b, c);
    }

    /** @brief The values of each port; a computation in single precision reads them as `float`. */
    std::vector<Values> Inputs(std::vector<Values> const& computed)
    {
        std::vector<Values> inputs;
        for (schema::ComputePort const& port : block_.ports)
        {
            Values values;
            if (port.source)
                for (std::uint32_t const value : computed[*port.source])
                    values.push_back(block_.single ? (*this)(Operation::ToSingle, value) : value);
            else
                for (double const value : port.constants) values.push_back(Constant(value));
            inputs.push_back(std::move(values));
        }
        return inputs;
    }

    Values Write(std::vector<Values> const& computed)
    {
        std::vector<Values> const in = Inputs(computed);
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
                return recipe_.AddSignal(static_cast<std::uint32_t>(block_.signal), static_cast<std::uint32_t>(k), name_);
            });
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
        }
        throw std::logic_error("a block without a recipe");
    }

private:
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

std::string Bits(double value)
{
    std::uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof bits);
    return std::to_string(bits);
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
    terms.push_back(term);
    return static_cast<std::uint32_t>(terms.size() - 1);
}

std::uint32_t Recipe::AddConstant(double value, std::uint32_t block)
{
    Term term;
    term.constant = value;
    term.block = block;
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
    for (std::size_t index = 0; index < ArgumentCount(operation); ++index)
        if (term.arguments[index] >= terms.size()) throw std::logic_error("an operation reads the terms before it");
    terms.push_back(term);
    return static_cast<std::uint32_t>(terms.size() - 1);
}

Recipe Expand(schema::ComputeSchema const& compute)
{
    Recipe recipe;
    recipe.signals = compute.signals;
    std::vector<Values> computed;
    for (ComputeBlock const& block : compute.blocks)
    {
        recipe.blocks.push_back(block.name);
        computed.push_back(Writer(recipe, block, static_cast<std::uint32_t>(recipe.blocks.size() - 1)).Write(computed));
    }
    for (schema::ComputeGroup const& group : compute.groups)
    {
        recipe.groups.push_back({group.name, group.native, group.fields.size()});
        for (schema::ComputeField const& field : group.fields)
            recipe.outputs.push_back({group.name + "." + field.name, computed[field.block][0], static_cast<std::uint32_t>(field.block)});
    }
    return recipe;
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
        for (std::size_t index = 0; index < group.outputs; ++index) canonical += " " + digests[recipe.outputs[output++].term];
    }
    return std::stoull(artifacts::Sha256Hex(canonical).substr(0, 16), nullptr, 16);
}

} // namespace ppokit::compute
