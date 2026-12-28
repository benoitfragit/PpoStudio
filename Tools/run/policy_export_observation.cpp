// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/policy_export_observation.cpp
 * @brief Writes a computation in C99, and the rows of its test (policy_export_observation.hpp).
 */
#include "policy_export_observation.hpp"

#include "ppokit/compute/plan.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <random>
#include <stdexcept>
#include <utility>

namespace ppokit::tools::detail {
namespace {

using compute::Operation;
using compute::Recipe;
using compute::Term;
using compute::TermKind;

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
        }
        throw PolicyExportError("export: an operation of the computed observation is not supported");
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

std::string DescribeSignals(Recipe const& recipe)
{
    std::string text;
    std::size_t place = 0;
    for (schema::SignalSpec const& signal : recipe.signals)
    {
        std::string notes = InComment(signal.unit);
        if (signal.kind == schema::SignalKind::Flag) notes = "0 or 1";
        if (signal.kind == schema::SignalKind::Category)
            for (std::size_t value = 0; value < signal.names.size(); ++value)
                notes += (value == 0 ? "" : ", ") + std::to_string(value) + " " + InComment(signal.names[value]);
        for (std::size_t component = 0; component < signal.size; ++component)
        {
            std::string const part = signal.kind != schema::SignalKind::Vector ? ""
                : component < signal.names.size() ? "." + signal.names[component] : "[" + std::to_string(component) + "]";
            text += " *   [" + std::to_string(place++) + "] " + InComment(signal.name + part) + (notes.empty() ? "" : "  (" + notes + ")") + "\n";
        }
    }
    return text;
}

std::vector<std::size_t> PlacesOf(Recipe const& recipe, schema::TaskSchema const& task)
{
    std::vector<std::size_t> places;
    for (compute::OutputGroup const& group : recipe.groups)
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

std::vector<double> DrawSignals(Recipe const& recipe, std::mt19937& engine)
{
    auto const uniform = [&engine] { return static_cast<double>(engine()) / 4294967296.0; };
    // One scale for the row: numbers that are subtracted or compared are of the same order.
    double const scale = std::pow(10.0, SmallestPower + (LargestPower - SmallestPower) * uniform());
    std::vector<double> row;
    for (schema::SignalSpec const& signal : recipe.signals)
    {
        for (std::size_t component = 0; component < signal.size; ++component)
        {
            double const drawn = uniform();
            if (signal.kind == schema::SignalKind::Flag)
                row.push_back(drawn < 0.5 ? 0.0 : 1.0);
            else if (signal.kind == schema::SignalKind::Category)
                row.push_back(std::floor(drawn * static_cast<double>(signal.names.size())));
            else
                row.push_back(scale * (2.0 * drawn - 1.0));
        }
    }
    return row;
}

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

} // namespace

ObservationSource WriteObservationSource(Recipe const& recipe, schema::TaskSchema const& task, std::string const& prefix)
{
    for (schema::SignalSpec const& signal : recipe.signals)
        if (signal.kind == schema::SignalKind::Set)
            throw PolicyExportError("export: signal '" + signal.name + "' is a set of entities: a header computes none in this version");
    ObservationSource source;
    source.signalNames = DescribeSignals(recipe);
    source.places = PlacesOf(recipe, task);
    std::vector<std::size_t> firstOfSignal;
    for (schema::SignalSpec const& signal : recipe.signals)
    {
        firstOfSignal.push_back(source.signals);
        source.signals += signal.size;
    }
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
        if (term.kind == TermKind::Signal)
        {
            names[index] = "signals[" + std::to_string(firstOfSignal[term.signal] + term.component) + "U]";
            continue;
        }
        if (term.kind == TermKind::Constant)
        {
            std::string const literal = PolicyDoubleLiteral(term.constant, "a constant of the computed observation");
            names[index] = literal.front() == '-' ? "(" + literal + ")" : literal;
            continue;
        }
        PolicyExportOperations const before = source.operations;
        std::string const line = writer.Write(term, names[term.arguments[0]], names[term.arguments[1]], names[term.arguments[2]]);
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
    if (source.statements.find(writer.Single()) != std::string::npos)
        source.helper = "/* A value rounded to float, which single precision needs after each operation. */\nstatic double " + writer.Single()
            + "(double value)\n{\n    const float rounded = (float)value;\n    return (double)rounded;\n}\n\n";
    for (std::size_t signal = 0; signal < recipe.signals.size(); ++signal)
    {
        schema::SignalSpec const& read = recipe.signals[signal];
        if (read.kind != schema::SignalKind::Flag && read.kind != schema::SignalKind::Category) continue;
        std::size_t const last = read.kind == schema::SignalKind::Flag ? 1 : read.names.size() - 1;
        source.checks += prefix + "_priv_whole(signals[" + std::to_string(firstOfSignal[signal]) + "U], " + std::to_string(last) + ".0) && ";
        ++source.operations.functions["floor"];
    }
    if (!source.checks.empty())
        source.helper += "/* Whether a flag or a category is a whole number from 0 to `last` (NaN fails the comparisons). */\nstatic bool " + prefix
            + "_priv_whole(double value, double last)\n{\n    return (value >= 0.0) && (value <= last) && (floor(value) >= value);\n}\n\n";
    source.statements += "    const float computed[" + std::to_string(recipe.outputs.size()) + "] = {";
    for (std::size_t output = 0; output < recipe.outputs.size(); ++output)
        source.statements += std::string(output == 0 ? "" : ",") + "\n        (float)" + names[recipe.outputs[output].term];
    source.statements += "\n    };\n";
    return source;
}

ObservationTestSequence DrawObservationSequence(Recipe const& recipe)
{
    compute::Runner runner(compute::Plan::Compile(recipe));
    std::size_t const size = recipe.outputs.size();
    std::mt19937 engine(1);
    ObservationTestSequence sequence;
    for (std::size_t attempt = 0; attempt < RowAttempts * TestRows && sequence.steps < TestRows; ++attempt)
    {
        std::vector<double> const row = DrawSignals(recipe, engine);
        std::vector<float> const values = Compute(runner, row, size);
        bool steady = !values.empty();
        for (double const nudge : {Nudge, -Nudge})
        {
            std::vector<double> moved = row;
            std::size_t place = 0;
            for (schema::SignalSpec const& signal : recipe.signals)
                for (std::size_t component = 0; component < signal.size; ++component, ++place)
                    if (signal.kind == schema::SignalKind::Number || signal.kind == schema::SignalKind::Vector) moved[place] *= 1.0 + (place % 2 == 0 ? nudge : -nudge);
            std::vector<float> const others = steady ? Compute(runner, moved, size) : std::vector<float>();
            steady = steady && !others.empty();
            for (std::size_t value = 0; steady && value < size; ++value)
                steady = std::fabs(others[value] - values[value]) <= SteadyDifference * std::max(1.F, std::fabs(values[value]));
        }
        if (!steady) continue;
        sequence.signals.insert(sequence.signals.end(), row.begin(), row.end());
        sequence.values.insert(sequence.values.end(), values.begin(), values.end());
        ++sequence.steps;
    }
    return sequence;
}

} // namespace ppokit::tools::detail
