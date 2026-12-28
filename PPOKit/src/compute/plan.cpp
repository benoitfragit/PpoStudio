// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/compute/plan.cpp
 * @brief From a recipe to a list of instructions, and back to the names when a value is not finite.
 */
#include "ppokit/compute/plan.hpp"

#include "ppokit/compute/frozen_policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace ppokit::compute {
namespace {

constexpr std::uint32_t None = 0xffff'ffffU;

/** @brief The terms that matter: equal ones made one, roundings of what is already a `float` left out. */
class Simplifier final
{
public:
    explicit Simplifier(Recipe const& recipe)
    {
        same_.reserve(recipe.terms.size());
        for (Term term : recipe.terms) same_.push_back(Keep(term));
    }
    std::vector<Term> const& Terms() const noexcept { return terms_; }
    /** @brief The term kept for one of the recipe. */
    std::uint32_t Of(std::uint32_t term) const noexcept { return same_[term]; }

private:
    using Key = std::tuple<std::uint8_t, std::uint8_t, bool, std::uint64_t, std::uint32_t, std::uint32_t, std::uint32_t>;

    std::uint32_t Keep(Term term)
    {
        std::uint64_t bits = 0;
        std::array<std::uint32_t, 3> reads{0, 0, 0};
        if (term.kind == TermKind::Constant) std::memcpy(&bits, &term.constant, sizeof bits);
        if (term.kind == TermKind::Signal || term.kind == TermKind::Policy) reads = {term.signal, term.component, 0};
        if (term.kind == TermKind::Operation)
        {
            for (std::size_t index = 0; index < ArgumentCount(term.operation); ++index) reads[index] = same_[term.arguments[index]];
            if (term.operation == Operation::ToSingle && isSingle_[reads[0]]) return reads[0];
            term.arguments = reads;
        }
        Key const key{static_cast<std::uint8_t>(term.kind), static_cast<std::uint8_t>(term.operation), term.single, bits, reads[0], reads[1], reads[2]};
        auto const [found, added] = known_.try_emplace(key, static_cast<std::uint32_t>(terms_.size()));
        if (added)
        {
            terms_.push_back(term);
            isSingle_.push_back(IsSingle(term));
        }
        return found->second;
    }

    /** @brief Whether a term always holds a `float` value. */
    static bool IsSingle(Term const& term) noexcept
    {
        if (term.kind == TermKind::Policy) return true;
        if (term.kind == TermKind::Constant) return static_cast<double>(static_cast<float>(term.constant)) == term.constant;
        return term.kind == TermKind::Operation && (term.single || term.operation == Operation::ToSingle);
    }

    std::vector<std::uint32_t> same_;
    std::vector<Term> terms_;
    std::vector<bool> isSingle_;
    std::map<Key, std::uint32_t> known_;
};

/** @brief Terms computed together: all of the plan, or one side of a choice and what only this side reads. */
struct Region final
{
    std::uint32_t parent = None;
    std::uint32_t depth = 0;
    std::uint32_t next = None; ///< While the regions are given: the operation that comes next in this one.
    std::vector<std::uint32_t> terms;
};

/**
 * @brief Gives each term the smallest region that holds all its readers, then writes the regions one in the other.
 * @details Choices in a row on the same condition are one choice: their sides are the same regions.
 */
class Emitter final
{
public:
    Emitter(std::vector<Term> const& terms, std::vector<std::uint32_t> const& registers, std::vector<std::uint32_t> const& outputs)
        : terms_(terms), registers_(registers), region_(terms.size(), None), sides_(terms.size(), {None, None}), follows_(terms.size(), false)
    {
        regions_.emplace_back();
        for (std::uint32_t const output : outputs) Read(output, 0);
        // The readers of a term come after it: its region is known when its turn comes.
        for (std::size_t index = terms_.size(); index-- > 0;)
        {
            Term const& term = terms_[index];
            std::uint32_t const own = region_[index];
            // Choices before and after a policy stay apart: the later ones may read it.
            if (term.kind == TermKind::Policy) regions_[0].next = None;
            if (own == None || term.kind != TermKind::Operation) continue;
            std::uint32_t const next = std::exchange(regions_[own].next, static_cast<std::uint32_t>(index));
            if (term.operation == Operation::Choose)
            {
                Read(term.arguments[0], own);
                bool const together = next != None && terms_[next].operation == Operation::Choose && terms_[next].arguments[0] == term.arguments[0];
                if (together) follows_[next] = true;
                for (std::size_t side = 0; side < 2; ++side)
                {
                    sides_[index][side] = together ? sides_[next][side] : static_cast<std::uint32_t>(regions_.size());
                    if (!together) regions_.push_back({own, regions_[own].depth + 1, None, {}});
                    // Its value is written there: what comes before and after stays apart.
                    regions_[sides_[index][side]].next = None;
                    Read(term.arguments[side + 1], sides_[index][side]);
                }
                continue;
            }
            for (std::size_t argument = 0; argument < ArgumentCount(term.operation); ++argument) Read(term.arguments[argument], own);
        }
        for (std::uint32_t index = 0; index < terms_.size(); ++index)
        {
            // A policy advances on the game clock, even when a choice hides its output. Once for all its components.
            if (terms_[index].kind == TermKind::Policy && terms_[index].component == 0) regions_[0].terms.push_back(index);
            if (region_[index] == None || terms_[index].kind != TermKind::Operation) continue;
            std::vector<std::uint32_t>& own = regions_[region_[index]].terms;
            if (terms_[index].operation != Operation::Choose)
            {
                own.push_back(index);
                continue;
            }
            // Once for the choices together; each side then says when the value of each is ready.
            if (!follows_[index]) own.push_back(index);
            for (std::uint32_t const side : sides_[index]) regions_[side].terms.push_back(index);
        }
        Write(0);
    }
    std::vector<Instruction> Take() { return std::move(code_); }

private:
    void Read(std::uint32_t term, std::uint32_t from)
    {
        std::uint32_t other = region_[term];
        if (other == None)
        {
            region_[term] = from;
            return;
        }
        while (other != from)
        {
            if (regions_[other].depth >= regions_[from].depth)
                other = regions_[other].parent;
            else
                from = regions_[from].parent;
        }
        region_[term] = other;
    }

    /** @brief As deep as the choices nested in each other: at most one per block. */
    void Write(std::uint32_t region)
    {
        for (std::uint32_t const index : regions_[region].terms)
        {
            Term const& term = terms_[index];
            std::uint32_t const out = registers_[index];
            if (term.kind == TermKind::Policy)
            {
                code_.push_back({Instruction::Code::Policy, {}, false, out, term.signal});
                continue;
            }
            if (term.operation != Operation::Choose)
            {
                code_.push_back({Instruction::Code::Compute, term.operation, term.single, out, registers_[term.arguments[0]],
                    registers_[term.arguments[1]], registers_[term.arguments[2]]});
                continue;
            }
            if (region_[index] != region)
            {
                std::size_t const side = sides_[index][0] == region ? 1 : 2;
                code_.push_back({Instruction::Code::Copy, term.operation, false, out, registers_[term.arguments[side]], 0, 0});
                continue;
            }
            std::size_t const start = code_.size();
            code_.push_back({Instruction::Code::JumpIfZero, term.operation, false, 0, registers_[term.arguments[0]], 0, 0});
            Write(sides_[index][0]);
            std::size_t const middle = code_.size();
            code_.push_back({Instruction::Code::Jump, term.operation, false, 0, 0, 0, 0});
            code_[start].out = static_cast<std::uint32_t>(code_.size() - start - 1);
            Write(sides_[index][1]);
            code_[middle].out = static_cast<std::uint32_t>(code_.size() - middle - 1);
        }
    }

    std::vector<Term> const& terms_;
    std::vector<std::uint32_t> const& registers_;
    std::vector<std::uint32_t> region_;
    std::vector<std::array<std::uint32_t, 2>> sides_;
    std::vector<bool> follows_; ///< The choices that share the sides of the one before.
    std::vector<Region> regions_;
    std::vector<Instruction> code_;
};

std::string Text(double value)
{
    char text[40];
    std::snprintf(text, sizeof text, "%.9g", value);
    return text;
}

} // namespace

std::shared_ptr<Plan const> Plan::Compile(Recipe recipe, std::filesystem::path const& project)
{
    std::shared_ptr<Plan> const plan(new Plan());
    std::vector<std::uint32_t> firstOfSignal;
    for (schema::SignalSpec const& signal : recipe.signals)
    {
        firstOfSignal.push_back(static_cast<std::uint32_t>(plan->signalSize_));
        plan->signalSize_ += signal.size;
    }
    Simplifier const simple(recipe);
    std::vector<Term> const& terms = simple.Terms();
    std::vector<std::uint32_t> registers(terms.size(), 0);
    plan->registers_.assign(plan->signalSize_, 0.0);
    for (std::size_t index = 0; index < terms.size(); ++index)
    {
        if (terms[index].kind == TermKind::Signal)
        {
            registers[index] = firstOfSignal[terms[index].signal] + terms[index].component;
            continue;
        }
        registers[index] = static_cast<std::uint32_t>(plan->registers_.size());
        plan->registers_.push_back(terms[index].kind == TermKind::Constant ? terms[index].constant : 0.0);
    }
    std::vector<std::uint32_t> outputs;
    for (Output const& output : recipe.outputs)
    {
        outputs.push_back(simple.Of(output.term));
        plan->outputs_.push_back(registers[outputs.back()]);
    }
    for (std::uint32_t const term : recipe.kept)
    {
        outputs.push_back(simple.Of(term));
        plan->kept_.push_back(registers[outputs.back()]);
    }
    for (PolicyCall const& call : recipe.policies)
    {
        Policy policy;
        policy.initial = LoadFrozenPolicy(project, call.spec);
        for (std::uint32_t const input : call.inputs)
        {
            // Like an observation field, each input has to be ready in the outer region.
            outputs.push_back(simple.Of(input));
            policy.inputs.push_back(registers[simple.Of(input)]);
        }
        plan->policies_.push_back(std::move(policy));
    }
    plan->code_ = Emitter(terms, registers, outputs).Take();
    plan->recipe_ = std::move(recipe);
    return plan;
}

std::vector<std::string> Plan::SignalNames() const
{
    std::vector<std::string> names;
    for (schema::SignalSpec const& signal : recipe_.signals) names.push_back(signal.name);
    return names;
}

std::string Plan::Explain(double const* signals, Output const& wanted, Runner const& runner) const
{
    // The recipe again, as it was written: the plan no longer knows which block asked for a value.
    std::vector<Term> const& terms = recipe_.terms;
    std::vector<std::size_t> first;
    std::size_t size = 0;
    for (schema::SignalSpec const& signal : recipe_.signals)
    {
        first.push_back(size);
        size += signal.size;
    }
    std::vector<double> const values = Evaluate(recipe_, signals, runner.PolicyValues());
    std::string message = recipe_.purpose + " '" + wanted.name + "'" + (wanted.entity ? " of entity " + std::to_string(*wanted.entity) : "")
        + " is not finite: ";
    std::uint32_t origin = wanted.term;
    if (std::isfinite(values[origin]))
        return message + "block '" + recipe_.blocks[wanted.block] + "' gives " + Text(values[origin]) + ", beyond the largest float";
    // Up to the first value that is not finite though all it reads is.
    for (bool moved = true; moved && terms[origin].kind == TermKind::Operation;)
    {
        moved = false;
        Term const& term = terms[origin];
        for (std::size_t argument = 0; argument < ArgumentCount(term.operation) && !moved; ++argument)
        {
            bool const skipped = term.operation == Operation::Choose && argument != (values[term.arguments[0]] != 0.0 ? 1U : 2U);
            if (skipped || std::isfinite(values[term.arguments[argument]])) continue;
            origin = term.arguments[argument];
            moved = true;
        }
    }
    auto const signalText = [&](Term const& term) {
        schema::SignalSpec const& signal = recipe_.signals[term.signal];
        return "'" + signal.name + signal.PartName(term.component) + "'";
    };
    std::string const block = "block '" + recipe_.blocks[terms[origin].block] + "'";
    if (terms[origin].kind == TermKind::Signal) return message + "signal " + signalText(terms[origin]) + " is " + Text(values[origin]) + ", read by " + block;
    message += block + " (" + OperationName(terms[origin].operation) + ") gives " + Text(values[origin]) + " from ";
    // Every signal this value depends on, a few of them by name.
    std::vector<bool> read(origin + 1, false);
    read[origin] = true;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> named;
    for (std::size_t index = origin + 1; index-- > 0;)
    {
        if (!read[index]) continue;
        Term const& term = terms[index];
        // Who is there explains nothing.
        bool const presence = term.kind == TermKind::Signal && recipe_.signals[term.signal].kind == schema::SignalKind::Set
            && term.component >= recipe_.signals[term.signal].capacity * recipe_.signals[term.signal].names.size();
        if (term.kind == TermKind::Signal && !presence) named.emplace_back(term.signal, term.component);
        if (term.kind == TermKind::Policy)
            for (auto const input : recipe_.policies[term.signal].inputs) read[input] = true;
        if (term.kind != TermKind::Operation) continue;
        for (std::size_t argument = 0; argument < ArgumentCount(term.operation); ++argument) read[term.arguments[argument]] = true;
    }
    std::sort(named.begin(), named.end());
    named.erase(std::unique(named.begin(), named.end()), named.end());
    if (named.empty()) return message + "constants alone";
    constexpr std::size_t Shown = 4;
    for (std::size_t index = 0; index < std::min(named.size(), Shown); ++index)
    {
        Term term;
        term.signal = named[index].first;
        term.component = named[index].second;
        message += (index == 0 ? "signal " : ", ") + signalText(term) + " = " + Text(signals[first[term.signal] + term.component]);
    }
    return named.size() > Shown ? message + " and " + std::to_string(named.size() - Shown) + " others" : message;
}

Runner::Runner(std::shared_ptr<Plan const> plan) : plan_(std::move(plan)), registers_(plan_->registers_)
{
    for (auto const& policy : plan_->policies_)
    {
        State state;
        state.actor = std::make_unique<PolicyActor>(*policy.initial);
        state.input.resize(policy.inputs.size());
        state.output.resize(policy.initial->Task().actionSize);
        policies_.push_back(std::move(state));
    }
}

void Runner::Reset()
{
    for (auto& state : policies_)
    {
        state.actor->Reset();
        state.remaining = 0;
    }
}

void Runner::Decide(std::uint32_t call, std::uint32_t out)
{
    State& state = policies_[call];
    state.evaluated = state.remaining == 0;
    if (!state.evaluated) return;
    auto const& inputs = plan_->policies_[call].inputs;
    for (std::size_t i = 0; i < inputs.size(); ++i)
    {
        state.input[i] = static_cast<float>(registers_[inputs[i]]);
        if (!std::isfinite(state.input[i]))
        {
            auto const& recipe = plan_->recipe_;
            auto const term = recipe.policies[call].inputs[i];
            Output const input{"policy " + recipe.policies[call].spec.model + " input " + std::to_string(i),
                term, recipe.terms[term].block, std::nullopt};
            throw std::runtime_error(plan_->Explain(registers_.data(), input, *this));
        }
    }
    state.actor->Decide(state.input.data(), state.output.data());
    std::copy(state.output.begin(), state.output.end(), registers_.begin() + out);
}

std::vector<double> Runner::PolicyValues() const
{
    std::vector<double> values;
    for (State const& state : policies_) values.insert(values.end(), state.output.begin(), state.output.end());
    return values;
}

void Runner::Run(double const* signals, float* out, double* kept, bool advance) { RunAs(signals, out, kept, advance); }

void Runner::Run(double const* signals, double* out, double* kept) { RunAs(signals, out, kept, true); }

template<typename Real>
void Runner::RunAs(double const* signals, Real* out, double* kept, bool advance)
{
    Plan const& plan = *plan_;
    double* const r = registers_.data();
    std::copy(signals, signals + plan.signalSize_, r);
    Instruction const* const code = plan.code_.data();
    std::size_t const count = plan.code_.size();
    for (std::size_t at = 0; at < count; ++at)
    {
        Instruction const& step = code[at];
        switch (step.code)
        {
        case Instruction::Code::Policy:
            Decide(step.a, step.out);
            break;
        case Instruction::Code::Compute:
            r[step.out] = Apply(step.operation, step.single, r[step.a], r[step.b], r[step.c]);
            break;
        case Instruction::Code::Copy:
            r[step.out] = r[step.a];
            break;
        case Instruction::Code::Jump:
            at += step.out;
            break;
        case Instruction::Code::JumpIfZero:
            if (r[step.a] == 0.0) at += step.out;
            break;
        }
    }
    std::size_t const outputs = plan.outputs_.size();
    for (std::size_t output = 0; output < outputs; ++output)
        if (!std::isfinite(static_cast<Real>(r[plan.outputs_[output]])))
            throw std::runtime_error(plan.Explain(signals, plan.recipe_.outputs[output], *this));
    // A refused row and a preview must leave every actor and every clock at the same tick.
    if (advance)
    {
        for (std::size_t call = 0; call < policies_.size(); ++call)
        {
            State& state = policies_[call];
            if (state.evaluated)
            {
                state.actor->Advance();
                state.remaining = plan.recipe_.policies[call].spec.every - 1;
            }
            else
                --state.remaining;
        }
    }
    for (std::size_t output = 0; output < outputs; ++output) out[output] = static_cast<Real>(r[plan.outputs_[output]]);
    if (kept == nullptr) return;
    for (std::uint32_t const from : plan.kept_) *kept++ = r[from];
}

} // namespace ppokit::compute
