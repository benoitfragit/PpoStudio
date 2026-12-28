// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/policy_export_computation.cpp
 * @brief Writes a computation in C99, and the rows of its test (policy_export_computation.hpp).
 */
#include "policy_export_computation.hpp"

#include "ppokit/compute/plan.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <optional>
#include <random>
#include <stdexcept>
#include <utility>

namespace ppokit::tools::detail {
namespace {

using compute::Operation;
using compute::Recipe;
using compute::Term;
using compute::TermKind;

/** @brief Of four entities, about three are there; of four agents, one starts its episode. */
constexpr double Presence = 0.75;
constexpr double Starting = 0.25;
constexpr std::size_t TestRows = 16;
constexpr std::size_t RowAttempts = 64;
/** @brief Numbers are drawn on several scales: a computation may expect thousandths or thousands. */
constexpr double SmallestPower = -2.0;
constexpr double LargestPower = 3.0;
/** @brief A row stays when this relative change of its numbers moves no value by more than SteadyDifference. */
constexpr double Nudge = 1e-9;
constexpr float SteadyDifference = 1e-5F;

/** @brief The terms the outputs depend on: the others are not written. */
std::vector<bool> UsedTerms(Recipe const& recipe)
{
    std::vector<bool> used(recipe.terms.size(), false);
    for (compute::Output const& output : recipe.outputs) used[output.term] = true;
    for (std::uint32_t const kept : recipe.kept) used[kept] = true;
    for (std::size_t index = recipe.terms.size(); index-- > 0;)
    {
        Term const& term = recipe.terms[index];
        if (!used[index] || term.kind != TermKind::Operation) continue;
        for (std::size_t argument = 0; argument < ArgumentCount(term.operation); ++argument) used[term.arguments[argument]] = true;
    }
    return used;
}

/** @brief The line of C of one operation, with the bits compute::Apply gives. */
class OperationWriter final
{
public:
    OperationWriter(PolicyExportOperations& cost, std::string prefix) : cost_(cost), single_(std::move(prefix) + "_priv_single") {}

    std::string const& Single() const noexcept { return single_; }

    std::string Write(Term const& term, std::string const& a, std::string const& b, std::string const& c) const
    {
        switch (term.operation)
        {
        case Operation::Negate:
            return "-" + a;
        case Operation::Absolute:
            return Call(false, "fabs", a);
        case Operation::SquareRoot:
            return Rounded(term, Call(false, "sqrt", a));
        case Operation::Sine:
            return Call(term.single, "sin", a);
        case Operation::Cosine:
            return Call(term.single, "cos", a);
        case Operation::ArcSine:
            return Call(term.single, "asin", a);
        case Operation::HyperbolicTangent:
            return Call(term.single, "tanh", a);
        case Operation::ArcTangent:
            return Call(term.single, "atan2", a, b);
        case Operation::Add:
            ++cost_.additions;
            return Rounded(term, a + " + " + b);
        case Operation::Subtract:
            ++cost_.additions;
            return Rounded(term, a + " - " + b);
        case Operation::Multiply:
            ++cost_.multiplications;
            return Rounded(term, a + " * " + b);
        case Operation::Divide:
            ++cost_.divisions;
            return Rounded(term, a + " / " + b);
        case Operation::Remainder:
            return Call(false, "remainder", a, b);
        case Operation::CopySign:
            return Call(false, "copysign", a, b);
        case Operation::Less:
            return Choice(a + " < " + b, "1.0", "0.0");
        case Operation::LessEqual:
            return Choice(a + " <= " + b, "1.0", "0.0");
        case Operation::Greater:
            return Choice(a + " > " + b, "1.0", "0.0");
        case Operation::Clamp:
            return Choice(a + " < " + b, b, "(" + Choice(c + " < " + a, c, a) + ")");
        case Operation::Choose:
            // Not a number is not 0: it takes the first side, as in the library.
            return Choice("!(fabs(" + a + ") <= 0.0)", b, c);
        case Operation::ToSingle:
            return single_ + "(" + a + ")";
        case Operation::Minimum:
            return Choice(b + " < " + a, b, a);
        case Operation::Maximum:
            return Choice(a + " < " + b, b, a);
        case Operation::Exponential:
            return Call(term.single, "exp", a);
        case Operation::Logarithm:
            return Call(term.single, "log", a);
        }
        throw PolicyExportError("export: an operation of compute.json is not supported");
    }

private:
    static std::string Choice(std::string const& condition, std::string const& yes, std::string const& no)
    {
        return "(" + condition + ") ? " + yes + " : " + no;
    }
    std::string Rounded(Term const& term, std::string const& expression) const
    {
        return term.single ? single_ + "(" + expression + ")" : expression;
    }
    std::string Call(bool single, std::string const& name, std::string const& a, std::string const& b = {}) const
    {
        std::string const function = single ? name + "f" : name;
        ++cost_.functions[function];
        auto const given = [single](std::string const& value) { return single ? "(float)" + value : value; };
        std::string const call = function + "(" + given(a) + (b.empty() ? "" : ", " + given(b)) + ")";
        return single ? "(double)" + call : call;
    }

    PolicyExportOperations& cost_;
    std::string single_;
};

/** @brief The bounds of a component the game would keep within them, or null. */
schema::ActionGroup const* BoundsOf(schema::TaskSchema const& task, std::size_t axis)
{
    schema::ActionGroup const* const clipped = ClippedGroup(task, axis);
    return clipped != nullptr ? clipped : TanhGroup(task, axis);
}

float Within(schema::ActionGroup const* bounds, float value)
{
    return bounds == nullptr ? value : std::clamp(value, ClipBound(bounds->lowerBound), ClipBound(bounds->upperBound));
}

/** @brief For a value that is a whole number (a flag, a category, a presence), the largest it can be. */
std::optional<std::size_t> LargestWhole(schema::SignalSpec const& signal, std::size_t component)
{
    if (signal.kind == schema::SignalKind::Flag) return 1;
    if (signal.kind == schema::SignalKind::Category) return signal.names.size() - 1;
    if (signal.kind == schema::SignalKind::Set && component >= signal.capacity * signal.names.size()) return 1;
    return std::nullopt;
}

/** @brief The rows of a test, drawn for the whole header: a computation then takes what it reads. */
class RowDrawer final
{
public:
    RowDrawer(ExportedInputs const& inputs, schema::TaskSchema const& task) : inputs_(inputs), task_(task) {}

    /** @param keeps Values the blocks keep. */
    void Draw(std::size_t keeps)
    {
        // One scale for the row: numbers that are subtracted or compared are of the same order.
        double const scale = std::pow(10.0, SmallestPower + (LargestPower - SmallestPower) * Uniform());
        signals.clear();
        for (schema::SignalSpec const& signal : inputs_.signals)
        {
            for (std::size_t component = 0; component < signal.size; ++component)
            {
                std::optional<std::size_t> const largest = LargestWhole(signal, component);
                double const drawn = Uniform();
                if (signal.kind == schema::SignalKind::Set && largest)
                    signals.push_back(drawn < Presence ? 1.0 : 0.0);
                else
                    signals.push_back(largest ? std::floor(drawn * static_cast<double>(*largest + 1)) : scale * (2.0 * drawn - 1.0));
            }
        }
        started = Uniform() >= Starting;
        kept.assign(keeps, 0.0);
        for (std::size_t value = 0; started && value < keeps; ++value) kept[value] = value == 0 ? 1.0 : scale * (2.0 * Uniform() - 1.0);
        action.clear();
        previous.clear();
        for (std::size_t axis = 0; axis < task_.actionSize; ++axis)
        {
            action.push_back(Action(axis));
            float const before = Action(axis);
            previous.push_back(started ? before : Within(BoundsOf(task_, axis), 0.F));
        }
    }

    /** @brief The values a recipe reads, one input after the other. */
    std::vector<double> Gather(compute::Recipe const& recipe, std::vector<ExportedInput> const& places) const
    {
        std::vector<double> row;
        for (std::size_t input = 0; input < places.size(); ++input)
        {
            std::size_t const from = places[input].from;
            if (places[input].moment == schema::InputMoment::Now)
                row.insert(row.end(), signals.begin() + static_cast<std::ptrdiff_t>(from),
                    signals.begin() + static_cast<std::ptrdiff_t>(from + recipe.signals[input].size));
            else if (places[input].moment == schema::InputMoment::Memory)
                row.insert(row.end(), kept.begin(), kept.end());
            else if (places[input].moment == schema::InputMoment::Start)
                row.push_back(started ? 0.0 : 1.0);
            else
                row.push_back(static_cast<double>((places[input].moment == schema::InputMoment::Action ? action : previous)[from]));
        }
        return row;
    }

    std::vector<double> signals;
    std::vector<float> action;
    std::vector<float> previous;
    std::vector<double> kept;
    bool started = false;

private:
    double Uniform() { return static_cast<double>(engine_()) / 4294967296.0; }
    float Action(std::size_t axis)
    {
        double const drawn = Uniform();
        schema::ActionGroup const* const bounds = BoundsOf(task_, axis);
        if (bounds == nullptr) return drawn < 0.5 ? 0.F : 1.F;
        return Within(bounds, static_cast<float>(bounds->lowerBound + drawn * (bounds->upperBound - bounds->lowerBound)));
    }

    ExportedInputs const& inputs_;
    schema::TaskSchema const& task_;
    std::mt19937 engine_{1};
};

/** @brief The values of a row, or none when one of them is not finite. */
std::vector<float> Compute(compute::Runner& runner, std::vector<double> const& row, std::size_t size)
{
    std::vector<float> values(size);
    try
    {
        runner.Run(row.data(), values.data());
    }
    catch (std::runtime_error const&)
    {
        values.clear();
    }
    return values;
}

/** @brief Whether the values move little when the numbers read do: another C library then gives the same choices. */
bool IsSteady(compute::Runner& runner, Recipe const& recipe, std::vector<double> const& row, std::vector<float> const& values)
{
    for (double const nudge : {Nudge, -Nudge})
    {
        std::vector<double> moved = row;
        std::size_t place = 0;
        for (schema::SignalSpec const& signal : recipe.signals)
            for (std::size_t component = 0; component < signal.size; ++component, ++place)
                if (!LargestWhole(signal, component)) moved[place] *= 1.0 + (place % 2 == 0 ? nudge : -nudge);
        std::vector<float> const others = Compute(runner, moved, values.size());
        if (others.empty()) return false;
        for (std::size_t value = 0; value < values.size(); ++value)
            if (std::fabs(others[value] - values[value]) > SteadyDifference * std::max(1.F, std::fabs(values[value]))) return false;
    }
    return true;
}

/** @brief Draws the rows of one computation; `finish` makes what the function writes from what is computed. */
template<typename Finish>
ComputationTestSequence DrawSequence(Recipe const& recipe, std::vector<ExportedInput> const& places, ExportedInputs const& inputs,
    schema::TaskSchema const& task, Finish const& finish)
{
    compute::Runner runner(compute::Plan::Compile(recipe));
    RowDrawer drawer(inputs, task);
    ComputationTestSequence sequence;
    for (std::size_t attempt = 0; attempt < RowAttempts * TestRows && sequence.steps < TestRows; ++attempt)
    {
        drawer.Draw(recipe.kept.size());
        std::vector<double> const row = drawer.Gather(recipe, places);
        std::vector<float> const values = Compute(runner, row, recipe.outputs.size());
        if (values.empty() || !IsSteady(runner, recipe, row, values)) continue;
        std::vector<float> const written = finish(drawer, values);
        sequence.signals.insert(sequence.signals.end(), drawer.signals.begin(), drawer.signals.end());
        sequence.actions.insert(sequence.actions.end(), drawer.action.begin(), drawer.action.end());
        sequence.previous.insert(sequence.previous.end(), drawer.previous.begin(), drawer.previous.end());
        sequence.started.push_back(drawer.started);
        sequence.kept.insert(sequence.kept.end(), drawer.kept.begin(), drawer.kept.end());
        sequence.values.insert(sequence.values.end(), written.begin(), written.end());
        ++sequence.steps;
    }
    return sequence;
}

bool ReadsCommandOf(std::vector<ExportedInput> const& places) noexcept
{
    return std::any_of(places.begin(), places.end(), [](ExportedInput const& input) {
        return input.moment == schema::InputMoment::Previous || input.moment == schema::InputMoment::Start;
    });
}

} // namespace

bool ExportedInputs::ObservationReadsCommand() const noexcept { return ReadsCommandOf(observation); }

bool ExportedInputs::ReadsCommand() const noexcept { return ObservationReadsCommand() || ReadsCommandOf(actions); }

ExportedInputs PlaceInputs(PolicyExportComputation const& computation)
{
    ExportedInputs inputs;
    std::map<std::string, std::size_t> first;
    auto const place = [&](Recipe const& recipe, std::vector<schema::ZoneInput> const& reads) {
        std::vector<ExportedInput> places;
        for (std::size_t input = 0; input < recipe.signals.size(); ++input)
        {
            schema::SignalSpec signal = recipe.signals[input];
            schema::ZoneInput const read = input < reads.size() ? reads[input] : schema::ZoneInput{schema::InputMoment::Now, signal.name, 0};
            if (read.moment != schema::InputMoment::Now)
            {
                places.push_back({read.moment, read.component});
                continue;
            }
            auto const [found, added] = first.try_emplace(read.name, inputs.signalSize);
            places.push_back({read.moment, found->second});
            if (!added) continue;
            signal.name = read.name;
            inputs.signalSize += signal.size;
            inputs.signals.push_back(std::move(signal));
        }
        return places;
    };
    inputs.observation = place(computation.observation, computation.observationInputs);
    inputs.actions = place(computation.actions, computation.actionInputs);
    inputs.observationKept = computation.observation.kept.size();
    inputs.actionsKept = computation.actions.kept.size();
    return inputs;
}

std::string DescribeSignals(ExportedInputs const& inputs)
{
    std::string text;
    std::size_t place = 0;
    for (schema::SignalSpec const& signal : inputs.signals)
    {
        std::string names;
        for (std::size_t value = 0; signal.kind == schema::SignalKind::Category && value < signal.names.size(); ++value)
            names += (value == 0 ? "" : ", ") + std::to_string(value) + " " + InComment(signal.names[value]);
        for (std::size_t component = 0; component < signal.size; ++component)
        {
            std::string const notes = !names.empty() ? names : LargestWhole(signal, component) ? "0 or 1" : InComment(signal.unit);
            text += " *   [" + std::to_string(place++) + "] " + InComment(signal.name + signal.PartName(component))
                + (notes.empty() ? "" : "  (" + notes + ")") + "\n";
        }
    }
    return text;
}

std::vector<std::size_t> ComputedPlaces(Recipe const& observation, schema::TaskSchema const& task)
{
    std::vector<std::size_t> places;
    for (compute::OutputGroup const& group : observation.groups)
    {
        auto const& groups = task.observation.groups;
        auto const found = std::find_if(groups.begin(), groups.end(),
            [&group](schema::ObservationGroup const& candidate) { return candidate.name == group.name; });
        if (found == groups.end() || (!group.native && found->Size() != group.outputs))
            throw std::invalid_argument("export: the computation is not the one of this observation");
        for (std::size_t value = 0; !group.native && value < group.outputs; ++value) places.push_back(found->offset + value);
    }
    return places;
}

ComputationSource WriteComputation(Recipe const& recipe, std::vector<ExportedInput> const& places, std::string const& memory,
    std::string const& prefix)
{
    ComputationSource source;
    source.outputs = recipe.outputs.size();
    std::vector<bool> const used = UsedTerms(recipe);
    OperationWriter const writer(source.operations, prefix);
    // What each term is called; the same line twice is written once.
    std::vector<std::string> names(recipe.terms.size());
    std::map<std::string, std::string> written;
    std::string block;
    for (std::size_t index = 0; index < recipe.terms.size(); ++index)
    {
        Term const& term = recipe.terms[index];
        if (!used[index]) continue;
        PolicyExportOperations const before = source.operations;
        std::string line;
        if (term.kind == TermKind::Constant)
        {
            if (std::isinf(term.constant))
            {
                // What the smallest and the largest of a set start from: the double that math.h calls so.
                names[index] = term.constant < 0.0 ? "(-HUGE_VAL)" : "HUGE_VAL";
                continue;
            }
            std::string const literal = PolicyDoubleLiteral(term.constant, "a constant of compute.json");
            names[index] = literal.front() == '-' ? "(" + literal + ")" : literal;
            continue;
        }
        if (term.kind == TermKind::Signal)
        {
            ExportedInput const& input = places[term.signal];
            std::string const at = "[" + std::to_string(input.from + term.component) + "U]";
            if (input.moment != schema::InputMoment::Start)
            {
                names[index] = input.moment == schema::InputMoment::Now ? "signals" + at
                    : input.moment == schema::InputMoment::Action ? "(double)action" + at
                    : input.moment == schema::InputMoment::Memory ? "state->" + memory + at : "(double)state->command" + at;
                source.readsSignals = source.readsSignals || input.moment == schema::InputMoment::Now;
                continue;
            }
            line = "(state->started == 0) ? 1.0 : 0.0";
        }
        else
            line = writer.Write(term, names[term.arguments[0]], names[term.arguments[1]], names[term.arguments[2]]);
        auto const [known, added] = written.try_emplace(line, "v" + std::to_string(written.size()));
        names[index] = known->second;
        if (!added)
        {
            source.operations = before;
            continue;
        }
        if (block != recipe.blocks[term.block])
        {
            block = recipe.blocks[term.block];
            source.statements += "    /* '" + InComment(block) + "' */\n";
        }
        source.statements += "    const double " + known->second + " = " + line + ";\n";
    }
    source.rounds = source.statements.find(writer.Single()) != std::string::npos;
    for (std::size_t input = 0; input < recipe.signals.size(); ++input)
    {
        if (places[input].moment != schema::InputMoment::Now) continue;
        for (std::size_t component = 0; component < recipe.signals[input].size; ++component)
        {
            std::optional<std::size_t> const largest = LargestWhole(recipe.signals[input], component);
            if (!largest) continue;
            source.checks += prefix + "_priv_whole(signals[" + std::to_string(places[input].from + component) + "U], " + std::to_string(*largest)
                + ".0) && ";
            source.readsSignals = true;
            ++source.operations.functions["floor"];
        }
    }
    for (std::size_t kept = 0; kept < recipe.kept.size(); ++kept)
        source.keeps += "        state->" + memory + "[" + std::to_string(kept) + "U] = " + names[recipe.kept[kept]] + ";\n";
    source.statements += "    const float computed[" + std::to_string(recipe.outputs.size()) + "] = {";
    for (std::size_t output = 0; output < recipe.outputs.size(); ++output)
        source.statements += std::string(output == 0 ? "" : ",") + "\n        (float)" + names[recipe.outputs[output].term];
    source.statements += "\n    };\n";
    return source;
}

std::string ComputationHelpers(ComputationSource const& observation, ComputationSource const& actions, std::string const& prefix)
{
    std::string helpers;
    if (observation.rounds || actions.rounds)
        helpers = "/* A value rounded to float, which single precision needs after each operation. */\nstatic double " + prefix + "_priv_single"
            + "(double value)\n{\n    const float rounded = (float)value;\n    return (double)rounded;\n}\n\n";
    if (!observation.checks.empty() || !actions.checks.empty())
        helpers += "/* Whether a flag, a category or a presence is a whole number from 0 to `last` (NaN fails the comparisons). */\nstatic bool "
            + prefix + "_priv_whole(double value, double last)\n{\n    return (value >= 0.0) && (value <= last) && (floor(value) >= value);\n}\n\n";
    return helpers;
}

ComputationTestSequence DrawObservationSequence(PolicyExportComputation const& computation, schema::TaskSchema const& task)
{
    ExportedInputs const inputs = PlaceInputs(computation);
    return DrawSequence(computation.observation, inputs.observation, inputs, task,
        [](RowDrawer const&, std::vector<float> const& values) { return values; });
}

ComputationTestSequence DrawCommandSequence(PolicyExportComputation const& computation, schema::TaskSchema const& task)
{
    ExportedInputs const inputs = PlaceInputs(computation);
    return DrawSequence(computation.actions, inputs.actions, inputs, task, [&](RowDrawer const& drawer, std::vector<float> const& values) {
        std::vector<float> command = drawer.action;
        for (std::size_t value = 0; value < values.size(); ++value)
        {
            std::size_t const axis = computation.commands[value];
            command[axis] = Within(BoundsOf(task, axis), values[value]);
        }
        return command;
    });
}

} // namespace ppokit::tools::detail
