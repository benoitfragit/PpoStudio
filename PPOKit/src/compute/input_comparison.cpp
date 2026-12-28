// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/compute/input_comparison.cpp
 * @brief Follows the recipe as it was written, not the plan: every choice still has its block.
 */
#include "ppokit/compute/input_comparison.hpp"

#include "ppokit/compute/plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <set>
#include <stdexcept>

namespace ppokit::compute {
namespace {

/** @brief The sides of a choice, then those of a bound. */
constexpr std::uint8_t Then = 1;
constexpr std::uint8_t Else = 2;
constexpr std::uint8_t Below = 1;
constexpr std::uint8_t Within = 2;
constexpr std::uint8_t Above = 4;

bool IsComparison(Operation operation) noexcept
{
    return operation == Operation::Less || operation == Operation::LessEqual || operation == Operation::Greater;
}

/** @brief It gives one of the two values it reads. */
bool IsPick(Operation operation) noexcept
{
    return operation == Operation::Minimum || operation == Operation::Maximum;
}

std::string Text(float value)
{
    char text[40];
    std::snprintf(text, sizeof text, "%.9g", static_cast<double>(value));
    return text;
}

} // namespace

InputComparison::InputComparison(ProjectTask const& task) : InputComparison(task, true) {}

InputComparison InputComparison::SidesOnly(ProjectTask const& task) { return InputComparison(task, false); }

InputComparison::InputComparison(ProjectTask const& task, bool compares)
{
    if (!task.compute) throw std::runtime_error("nothing is computed in this project");
    recipe_ = Expand(*task.compute);
    for (schema::ComputeGroup const& group : task.compute->groups)
    {
        if (group.native || !compares) continue;
        if (!group.replaces)
            throw std::runtime_error("the group '" + group.name + "' is not one of the game: a model that never saw it cannot be kept");
        auto const& written = task.native.observation.groups;
        auto const found = std::find_if(written.begin(), written.end(),
            [&group](schema::ObservationGroup const& candidate) { return candidate.name == group.name; });
        for (std::size_t value = 0; value < group.Size(); ++value) places_.push_back(found->offset + value);
    }
    std::size_t size = 0;
    for (schema::SignalSpec const& signal : recipe_.signals)
    {
        firstOfSignal_.push_back(size);
        size += signal.size;
    }
    values_.resize(recipe_.terms.size());
    reached_.resize(recipe_.terms.size());
    sides_.resize(recipe_.terms.size());
}

void InputComparison::Add(double const* signals, float const* written, std::vector<float> const& computed, Runner const& runner)
{
    ++states_;
    for (std::size_t output = 0; output < places_.size(); ++output)
    {
        float const expected = written[places_[output]];
        if (std::memcmp(&expected, &computed[output], sizeof expected) == 0) continue;
        Output const& wrong = recipe_.outputs[output];
        throw std::runtime_error("'" + wrong.name + "'" + (wrong.entity ? " of entity " + std::to_string(*wrong.entity) : "")
            + " differs at state " + std::to_string(states_) + ": the game writes " + Text(expected) + ", the computation gives "
            + Text(computed[output]));
    }
    std::vector<Term> const& terms = recipe_.terms;
    for (std::size_t index = 0; index < terms.size(); ++index)
    {
        Term const& term = terms[index];
        auto const& a = term.arguments;
        values_[index] = term.kind == TermKind::Policy ? runner.PolicyValue(term)
            : term.kind == TermKind::Constant ? term.constant
            : term.kind == TermKind::Signal
            ? signals[firstOfSignal_[term.signal] + term.component]
            : Apply(term.operation, term.single, values_[a[0]], values_[a[1]], values_[a[2]]);
    }
    // From the outputs back: a side that was not taken plays nothing of what it reads.
    std::fill(reached_.begin(), reached_.end(), std::uint8_t{0});
    for (Output const& output : recipe_.outputs) reached_[output.term] = 1;
    for (std::size_t index = terms.size(); index-- > 0;)
    {
        Term const& term = terms[index];
        if (reached_[index] == 0) continue;
        if (term.kind == TermKind::Policy && runner.Evaluated(term.signal))
            for (auto const input : recipe_.policies[term.signal].inputs) reached_[input] = 1;
        if (term.kind != TermKind::Operation) continue;
        auto const& a = term.arguments;
        // Every entity goes through the same operations: a side played by one of them was compared.
        std::uint8_t& sides = sides_[term.first];
        if (term.operation == Operation::Choose)
        {
            bool const first = values_[a[0]] != 0.0;
            sides |= first ? Then : Else;
            reached_[a[0]] = 1;
            reached_[a[first ? 1 : 2]] = 1;
            continue;
        }
        bool const alone = term.watch == Watch::Best && std::isinf(values_[a[term.operation == Operation::Less ? 1 : 0]]);
        if (IsComparison(term.operation) && !alone) sides |= values_[index] != 0.0 ? Then : Else;
        // An angle within half a turn is left as it is: the turn taken off is the other side.
        if (term.operation == Operation::Remainder) sides |= values_[index] != values_[a[0]] ? Then : Else;
        // Two equal values do not tell which one is taken.
        if (IsPick(term.operation) && !alone && values_[a[0]] != values_[a[1]]) sides |= values_[index] == values_[a[0]] ? Then : Else;
        if (term.operation == Operation::Clamp)
            sides |= values_[a[0]] < values_[a[1]] ? Below : values_[a[2]] < values_[a[0]] ? Above : Within;
        for (std::size_t argument = 0; argument < ArgumentCount(term.operation); ++argument) reached_[a[argument]] = 1;
    }
}

void InputComparison::Say(Output const& output, Term const& term, std::vector<char const*> const& missing, std::set<std::string>& said,
    std::vector<std::string>& unseen) const
{
    for (char const* what : missing)
    {
        std::string line = output.name + ": '" + recipe_.blocks[term.block] + "' never " + what;
        if (said.insert(line).second) unseen.push_back(std::move(line));
    }
}

std::vector<std::string> InputComparison::Unseen() const
{
    std::vector<Term> const& terms = recipe_.terms;
    std::set<std::string> said;
    std::vector<std::string> unseen;
    for (Output const& output : recipe_.outputs)
    {
        // The first entity answers for the others.
        if (output.entity.value_or(0) != 0) continue;
        std::vector<bool> read(output.term + 1, false);
        read[output.term] = true;
        for (std::size_t index = output.term + 1; index-- > 0;)
        {
            Term const& term = terms[index];
            if (!read[index]) continue;
            if (term.kind == TermKind::Policy)
                for (auto const input : recipe_.policies[term.signal].inputs) read[input] = true;
            if (term.kind != TermKind::Operation) continue;
            for (std::size_t argument = 0; argument < ArgumentCount(term.operation); ++argument) read[term.arguments[argument]] = true;
            std::vector<char const*> missing;
            if (term.watch != Watch::Sides)
            {
                std::uint8_t const played = sides_[term.first];
                char const* const none = term.watch == Watch::Filled ? "had an empty set" : term.watch == Watch::Place ? "had an empty place" : nullptr;
                if (none != nullptr && (played & Then) == 0) missing.push_back("had an entity");
                if (none != nullptr && (played & Else) == 0) missing.push_back(none);
                if (term.watch == Watch::Best && played != (Then | Else)) missing.push_back("had to choose between two entities, each way");
                Say(output, term, missing, said, unseen);
                continue;
            }
            bool const chooses = term.operation == Operation::Choose;
            if (chooses || IsComparison(term.operation))
            {
                std::uint8_t played = sides_[term.first];
                // What the comparison never did is said there. What it did for another choice, and not for this one,
                // is said here: a choice inside another is reached in some of the states alone.
                Term const& condition = terms[term.arguments[0]];
                if (chooses && condition.kind == TermKind::Operation && IsComparison(condition.operation))
                    played |= static_cast<std::uint8_t>(~sides_[condition.first]);
                if ((played & Then) == 0) missing.push_back("met its condition");
                if ((played & Else) == 0) missing.push_back("missed its condition");
            }
            if (IsPick(term.operation))
            {
                if ((sides_[term.first] & Then) == 0) missing.push_back("took its first value");
                if ((sides_[term.first] & Else) == 0) missing.push_back("took its second value");
            }
            if (term.operation == Operation::Remainder)
            {
                if ((sides_[term.first] & Then) == 0) missing.push_back("took a turn off");
                if ((sides_[term.first] & Else) == 0) missing.push_back("left an angle as it is");
            }
            if (term.operation == Operation::Clamp)
            {
                if ((sides_[term.first] & Below) == 0) missing.push_back("went under its minimum");
                if ((sides_[term.first] & Within) == 0) missing.push_back("stayed between its bounds");
                if ((sides_[term.first] & Above) == 0) missing.push_back("went over its maximum");
            }
            Say(output, term, missing, said, unseen);
        }
    }
    return unseen;
}

} // namespace ppokit::compute
