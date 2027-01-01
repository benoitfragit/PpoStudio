// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The test and the report written beside an exported header (policy_export_companions.hpp).
 */
#include "policy_export_companions.hpp"

#include "ppokit/heads/action_distribution.hpp"
#include "ppokit/schema/action_commands.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <optional>
#include <random>
#include <sstream>
#include <string_view>
#include <utility>

namespace ppokit::tools {

namespace {

using detail::Decide;
using detail::PolicyTestSequence;
using schema::BlockSpec;
using schema::BlockType;

constexpr std::size_t TestSteps = 16;
constexpr std::size_t TestEpisodeSteps = 8;
/** @brief Sequences drawn before settling for one whose actions never change, or for none. */
constexpr std::uint32_t TestAttempts = 16;
/** @brief Usable sequences drawn when the actions never change: a large network must not make an export slow. */
constexpr std::size_t ConstantAttempts = 3;
/** @brief Change of the observations, relative to what the draw spreads, that must leave every choice as it is. */
constexpr float Nudge = 1e-5F;
constexpr float FlagProbability = 0.7F;
constexpr std::size_t ValuesPerLine = 6;

/** @brief How the test draws one value of the observation. */
struct ValueKind final
{
    enum class Type
    {
        Number,
        Flag,
        Category,
    };
    Type type = Type::Number;
    /** @brief Number: drawn within center +/- spread. */
    double center = 0.0;
    double spread = 1.0;
    std::size_t categories = 0;
};

BlockSpec const* FindBlock(schema::BlockNetworkSpec const& actor, std::string const& name)
{
    auto const found = std::find_if(actor.blocks.begin(), actor.blocks.end(),
        [&name](BlockSpec const& block) { return block.name == name; });
    return found == actor.blocks.end() ? nullptr : &*found;
}

/** @brief The observation value that output `index` of a block copies, through concat and select blocks. */
std::optional<std::size_t> ObservationIndex(PolicyExportModel const& model, std::string const& name, std::size_t index)
{
    BlockSpec const* const block = FindBlock(*model.actor, name);
    if (block == nullptr)
    {
        return std::nullopt;
    }
    if (block->type == BlockType::Input)
    {
        auto const place = std::find(model.actor->inputs.begin(), model.actor->inputs.end(), name);
        std::size_t const input = static_cast<std::size_t>(place - model.actor->inputs.begin());
        return input < model.inputs.size() ? std::optional(model.inputs[input].offset + index) : std::nullopt;
    }
    if (block->type == BlockType::Select)
    {
        return ObservationIndex(model, block->sources.at(0), block->indices.at(index));
    }
    if (block->type == BlockType::Concat)
    {
        for (std::string const& source : block->sources)
        {
            BlockSpec const* const part = FindBlock(*model.actor, source);
            std::size_t const width = part == nullptr ? 0 : part->output.width;
            if (index < width)
            {
                return ObservationIndex(model, source, index);
            }
            index -= width;
        }
    }
    return std::nullopt;
}

std::vector<ValueKind> KindsOf(PolicyExportModel const& model)
{
    std::vector<ValueKind> kinds(model.task->observation.size);
    if (model.normalizer != nullptr && model.normalizer->Enabled())
    {
        core::ObservationNormalizationSpec const& spec = model.normalizer->Spec();
        for (std::size_t value = 0; value < kinds.size(); ++value)
        {
            std::size_t const feature = spec.featureOf[value];
            if (feature != core::ObservationNormalizationSpec::Raw && model.normalizer->Known(feature))
            {
                kinds[value].center = model.normalizer->Center(feature);
                kinds[value].spread = 2.0 * model.normalizer->Scale(feature);
            }
        }
    }
    for (std::size_t input = 0; input < model.inputs.size(); ++input)
    {
        graph::InputSlice const& slice = model.inputs[input];
        BlockSpec const* const block = FindBlock(*model.actor, model.actor->inputs.at(input));
        for (std::size_t entity = 0; slice.maskFeature && block != nullptr && entity < block->output.capacity; ++entity)
        {
            kinds.at(slice.offset + entity * block->output.width + *slice.maskFeature).type = ValueKind::Type::Flag;
        }
    }
    for (heads::CategoricalComponent const& component : model.heads.categorical)
    {
        for (std::size_t category = 0; component.maskOffset && category < component.categories; ++category)
        {
            kinds.at(*component.maskOffset + category).type = ValueKind::Type::Flag;
        }
    }
    for (BlockSpec const& block : model.actor->blocks)
    {
        BlockSpec const* const source =
            block.type == BlockType::Embedding ? FindBlock(*model.actor, block.sources.at(0)) : nullptr;
        for (std::size_t feature = 0; source != nullptr && feature < source->output.width; ++feature)
        {
            if (std::optional<std::size_t> const value = ObservationIndex(model, source->name, feature))
            {
                ValueKind& kind = kinds.at(*value);
                bool const shared = kind.type == ValueKind::Type::Category;
                kind.categories = shared ? std::min(kind.categories, block.categories) : block.categories;
                kind.type = ValueKind::Type::Category;
            }
        }
        if (block.type == BlockType::DynamicRange && block.rangeMode == graph::DynamicRangeMode::Margins)
        {
            // Margins drawn within the scale: otherwise the decisions of the test would not depend on them.
            for (std::string const& port : block.sources)
            {
                if (std::optional<std::size_t> const value = ObservationIndex(model, port, 0))
                {
                    kinds.at(*value).spread = std::max(kinds.at(*value).spread, static_cast<double>(block.scale));
                }
            }
        }
    }
    return kinds;
}

/** @brief The observation values that hold the minimum and the maximum of each dynamic range. */
std::vector<std::pair<std::size_t, std::size_t>> LimitsOf(PolicyExportModel const& model, std::vector<ValueKind> const& kinds)
{
    std::vector<std::pair<std::size_t, std::size_t>> limits;
    for (BlockSpec const& block : model.actor->blocks)
    {
        if (block.type != BlockType::DynamicRange)
        {
            continue;
        }
        std::optional<std::size_t> const minimum = ObservationIndex(model, block.sources.at(1), 0);
        std::optional<std::size_t> const maximum = ObservationIndex(model, block.sources.at(2), 0);
        // A flag or a category keeps its own draw.
        if (minimum && maximum && kinds.at(*minimum).type == ValueKind::Type::Number
            && kinds.at(*maximum).type == ValueKind::Type::Number)
        {
            limits.emplace_back(*minimum, *maximum);
        }
    }
    return limits;
}

/** @brief Exchanges the limits drawn in the wrong order: a dynamic range refuses them. */
void OrderLimits(std::vector<std::pair<std::size_t, std::size_t>> const& limits, float* observation)
{
    // A limit shared by several ranges may need several passes; ranges that contradict each other never settle.
    bool ordered = false;
    for (std::size_t pass = 0; !ordered && pass <= limits.size() * limits.size(); ++pass)
    {
        ordered = true;
        for (auto const& [minimum, maximum] : limits)
        {
            if (observation[minimum] > observation[maximum])
            {
                std::swap(observation[minimum], observation[maximum]);
                ordered = false;
            }
        }
    }
}

std::vector<float> DrawObservations(PolicyExportModel const& model, std::vector<ValueKind> const& kinds,
    std::uint32_t seed)
{
    std::vector<std::pair<std::size_t, std::size_t>> const limits = LimitsOf(model, kinds);
    std::mt19937 engine(seed);
    std::vector<float> observations;
    for (std::size_t step = 0; step < TestSteps; ++step)
    {
        std::size_t const first = observations.size();
        for (ValueKind const& kind : kinds)
        {
            float const uniform = heads::UnitUniform<float>(engine);
            switch (kind.type)
            {
            case ValueKind::Type::Number:
                observations.push_back(
                    static_cast<float>(kind.center + kind.spread * (2.0 * static_cast<double>(uniform) - 1.0)));
                break;
            case ValueKind::Type::Flag:
                observations.push_back(uniform < FlagProbability ? 1.F : 0.F);
                break;
            case ValueKind::Type::Category:
                observations.push_back(std::min(std::floor(uniform * static_cast<float>(kind.categories)),
                    static_cast<float>(kind.categories - 1)));
                break;
            }
        }
        OrderLimits(limits, &observations[first]);
        for (heads::CategoricalComponent const& component : model.heads.categorical)
        {
            if (component.maskOffset)
            {
                // Something must be allowed.
                observations[first + *component.maskOffset + step % component.categories] = 1.F;
            }
        }
    }
    return observations;
}

/** @brief The actions of the training library, clipped or mapped as task.json says, or nothing when it refuses an observation. */
std::optional<std::vector<float>> Play(PolicyExportModel const& model, Decide const& decide,
    std::vector<float> const& observations)
{
    std::size_t const size = model.task->actionSize;
    std::vector<float> actions(TestSteps * size);
    try
    {
        for (std::size_t step = 0; step < TestSteps; ++step)
        {
            float* const action = actions.data() + step * size;
            decide(observations.data() + step * model.task->observation.size, action, step % TestEpisodeSteps == 0);
            for (std::size_t axis = 0; axis < size; ++axis)
            {
                if (!std::isfinite(action[axis]))
                {
                    return std::nullopt;
                }
                if (schema::ActionGroup const* const group = detail::ClippedGroup(*model.task, axis))
                {
                    action[axis] = std::clamp(action[axis], detail::ClipBound(group->lowerBound),
                        detail::ClipBound(group->upperBound));
                }
                else if (schema::ActionGroup const* const mapped = detail::TanhGroup(*model.task, axis))
                {
                    action[axis] = schema::TanhCommand(action[axis], static_cast<float>(mapped->lowerBound),
                        static_cast<float>(mapped->upperBound));
                }
            }
        }
    }
    catch (std::exception const&)
    {
        return std::nullopt;
    }
    return actions;
}

bool IsContinuous(PolicyExportModel const& model, std::size_t axis)
{
    std::vector<std::size_t> const& axes = model.heads.gaussianAxes;
    return std::find(axes.begin(), axes.end(), axis) != axes.end();
}

/** @brief Whether every choice and every activity stays the same when the numbers of the observations move a little. */
bool IsSteady(PolicyExportModel const& model, Decide const& decide, std::vector<ValueKind> const& kinds,
    PolicyTestSequence const& sequence)
{
    for (float const nudge : {Nudge, -Nudge})
    {
        std::vector<float> observations = sequence.observations;
        for (std::size_t index = 0; index < observations.size(); ++index)
        {
            ValueKind const& kind = kinds[index % kinds.size()];
            if (kind.type == ValueKind::Type::Number)
            {
                double const value = static_cast<double>(observations[index]);
                observations[index] = static_cast<float>(value + static_cast<double>(nudge) * (value - kind.center));
            }
        }
        std::optional<std::vector<float>> const actions = Play(model, decide, observations);
        if (!actions)
        {
            return false;
        }
        for (std::size_t index = 0; index < actions->size(); ++index)
        {
            float const allowed = IsContinuous(model, index % model.task->actionSize)
                ? 0.01F * std::max(1.F, std::fabs(sequence.actions[index])) : 0.F;
            if (std::fabs((*actions)[index] - sequence.actions[index]) > allowed)
            {
                return false;
            }
        }
    }
    return true;
}

bool Varies(std::vector<float> const& actions, std::size_t size)
{
    for (std::size_t index = size; index < actions.size(); ++index)
    {
        if (actions[index] < actions[index - size] || actions[index] > actions[index - size])
        {
            return true;
        }
    }
    return false;
}

void WriteTable(std::ostream& out, std::string const& name, std::string const& rowSize, std::size_t columns,
    std::vector<float> const& values)
{
    out << "static const float " << name << "[" << TestSteps << "][" << rowSize << "] = {";
    for (std::size_t index = 0; index < values.size(); ++index)
    {
        std::size_t const column = index % columns;
        out << (column == 0 ? "\n    {" : "") << (column != 0 && column % ValuesPerLine == 0 ? "\n     " : "")
            << (column == 0 ? "" : " ") << detail::PolicyFloatLiteral(values[index], "the test")
            << (column + 1 < columns ? "," : index + 1 < values.size() ? "}," : "}");
    }
    out << "\n};\n";
}

constexpr char TestIntroduction[] = R"(/*
 * Checks @h on the machine that will run it. Generated by PPOStudio (ppokit-run export);
 * do not edit: it is written again with the header.
 *
 * It replays decisions recorded with the training library, then checks that an observation that is not a
 * finite number is refused.
 *
 * On a computer, or a board with a console:
 *     cc -std=c99 @t.c -o @t -lm && ./@t
 * In a firmware, one source file of which defines @P_IMPLEMENTATION, add this file, compile it with
 * -D@P_TEST_NO_MAIN and call, after including the header:
 *     float difference;
 *     int failures = @p_self_test(&difference);       0: every check passed
 */
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#ifndef @P_TEST_NO_MAIN
#include <stdio.h>
#define @P_IMPLEMENTATION
#endif
#include "@h"

/* The largest difference accepted on a continuous action, relative above 1. Choices must be equal. */
#define @P_TEST_TOLERANCE 1.0e-4f

)";

constexpr char TestReplay[] = R"(
/* The decisions of the training library, replayed: how many are refused or different. */
static int @p_test_decisions(float* largest_difference)
{
    int failures = 0;
    float largest = 0.0f;
    @p_state state;
    float action[@P_ACTION_SIZE];
    for (size_t step = 0U; step < @sU; ++step) {
        bool same = true;
        if ((step % @eU) == 0U) {
            @p_reset(&state);
        }
        if (@p_act(&state, @p_test_observations[step], action) != @P_OK) {
            same = false;
        }
        for (size_t axis = 0U; axis < (size_t)@P_ACTION_SIZE; ++axis) {
            const float expected = @p_test_actions[step][axis];
            const float difference = fabsf(action[axis] - expected);
            const float size = fabsf(expected);
            const float allowed = @p_test_continuous[axis]
                ? (@P_TEST_TOLERANCE * ((size > 1.0f) ? size : 1.0f)) : 0.0f;
            if (!(difference <= allowed)) {
                same = false;
            }
            if (difference > largest) {
                largest = difference;
            }
        }
        if (!same) {
            ++failures;
        }
    }
    *largest_difference = largest;
    return failures;
}
)";

constexpr char TestRefusal[] = R"(
/* An infinite value and a value that is not a number: how many are not refused, or change the memory. */
static int @p_test_refusals(void)
{
    const float wrong[2] = {INFINITY, NAN};
    int failures = 0;
    for (size_t index = 0U; index < 2U; ++index) {
        @p_state state;
        float observation[@P_OBSERVATION_SIZE];
        float action[@P_ACTION_SIZE];
        bool refused;
        @p_reset(&state);
        for (size_t value = 0U; value < (size_t)@P_OBSERVATION_SIZE; ++value) {
            observation[value] = wrong[index];
        }
        refused = @p_act(&state, observation, action) == @P_BAD_INPUT;
        for (size_t value = 0U; value < (sizeof(state.memory) / sizeof(state.memory[0])); ++value) {
            if (!(fabsf(state.memory[value]) <= 0.0f)) {
                refused = false;
            }
        }
        if (!refused) {
            ++failures;
        }
    }
    return failures;
}

int @p_self_test(float* largest_difference)
{
    int failures;
    *largest_difference = 0.0f;
    failures = @p_test_refusals();
@call    return failures;
}

#ifndef @P_TEST_NO_MAIN
int main(void)
{
    float difference = 0.0f;
    const int failures = @p_self_test(&difference);
    (void)printf("%s: @s decisions and 2 refusals, %d failed, largest difference %g\n",
        (failures == 0) ? "OK" : "FAILED", failures, (double)difference);
    return (failures == 0) ? 0 : 1;
}
#endif
)";

std::string Grouped(std::uint64_t value)
{
    std::string text = std::to_string(value);
    for (std::size_t place = text.size(); place > 3; place -= 3)
    {
        text.insert(place - 3, ",");
    }
    return text;
}

/** @brief The name of a file without its extension. */
std::string StemOf(std::string const& fileName)
{
    return fileName.substr(0, fileName.rfind('.'));
}

std::string FunctionsOf(PolicyExportOperations const& operations)
{
    std::string text;
    for (auto const& [name, count] : operations.functions)
    {
        text += (text.empty() ? "" : ", ") + Grouped(count) + " `" + name + "`";
    }
    return text.empty() ? "none" : text;
}

/** @brief What computes in double. */
char const* DoubleUsers(PolicyExportCost const& cost) noexcept
{
    if (cost.rangeDoubleOperations == 0)
    {
        return "the observation normalization";
    }
    return cost.rangeDoubleOperations == cost.doubleOperations ? "the dynamic ranges"
                                                               : "the observation normalization and the dynamic ranges";
}

/** @brief A name of the project inside a cell of a Markdown table. */
std::string InCell(std::string const& text)
{
    return detail::Replaced(detail::InComment(text), "|", "\\|");
}

} // namespace

PolicyExportOperations PolicyExportCost::Total() const
{
    PolicyExportOperations total;
    for (Block const& block : blocks)
    {
        total.additions += block.operations.additions;
        total.multiplications += block.operations.multiplications;
        total.divisions += block.operations.divisions;
        for (auto const& [name, count] : block.operations.functions)
        {
            total.functions[name] += count;
        }
    }
    return total;
}

PolicyTestSequence detail::DrawTestSequence(PolicyExportModel const& model, Decide const& decide)
{
    std::vector<ValueKind> const kinds = KindsOf(model);
    PolicyTestSequence kept;
    std::size_t constant = 0;
    for (std::uint32_t seed = 1; seed <= TestAttempts; ++seed)
    {
        PolicyTestSequence sequence;
        sequence.observations = DrawObservations(model, kinds, seed);
        std::optional<std::vector<float>> actions = Play(model, decide, sequence.observations);
        if (!actions)
        {
            continue;
        }
        sequence.actions = std::move(*actions);
        sequence.steps = TestSteps;
        sequence.episodeSteps = TestEpisodeSteps;
        if (!IsSteady(model, decide, kinds, sequence))
        {
            continue;
        }
        bool const varies = Varies(sequence.actions, model.task->actionSize);
        if (varies || kept.steps == 0)
        {
            kept = std::move(sequence);
        }
        if (varies || ++constant == ConstantAttempts)
        {
            break;
        }
    }
    return kept;
}

std::string detail::PolicyTestSource(PolicyExportModel const& model, std::string const& headerName,
    PolicyTestSequence const& sequence)
{
    std::string const upper = UpperCase(model.prefix);
    // One pass: what is put in, such as a file name, is not looked at again.
    std::map<std::string, std::string> const marks = {
        {"@call", sequence.steps == 0 ? "" : "    failures += " + model.prefix + "_test_decisions(largest_difference);\n"},
        {"@h", headerName}, {"@t", StemOf(headerName) + "_test"}, {"@s", std::to_string(sequence.steps)},
        {"@e", std::to_string(sequence.episodeSteps)}, {"@p", model.prefix}, {"@P", upper}};
    auto const expand = [&marks](std::string_view text) {
        std::string expanded;
        while (!text.empty())
        {
            auto const mark = std::find_if(marks.begin(), marks.end(),
                [text](auto const& item) { return text.substr(0, item.first.size()) == item.first; });
            expanded += mark == marks.end() ? std::string(text.substr(0, 1)) : mark->second;
            text.remove_prefix(mark == marks.end() ? 1 : mark->first.size());
        }
        return expanded;
    };
    std::ostringstream out;
    out << expand(TestIntroduction);
    if (sequence.steps != 0)
    {
        WriteTable(out, model.prefix + "_test_observations", upper + "_OBSERVATION_SIZE", model.task->observation.size,
            sequence.observations);
        WriteTable(out, model.prefix + "_test_actions", upper + "_ACTION_SIZE", model.task->actionSize, sequence.actions);
        out << "static const bool " << model.prefix << "_test_continuous[" << upper << "_ACTION_SIZE] = {";
        for (std::size_t axis = 0; axis < model.task->actionSize; ++axis)
        {
            out << (axis == 0 ? "" : ", ") << (IsContinuous(model, axis) ? "true" : "false");
        }
        out << "};\n" << expand(TestReplay);
    }
    out << expand(TestRefusal);
    return out.str();
}

std::vector<MisraDeviation> const& PolicyExportDeviations()
{
    static std::vector<MisraDeviation> const deviations = {
        {"2.5", "the header offers constants that your program may not use, such as the update of the training"},
        {"8.9", "the weights are declared together at the top of the file, not inside the function that reads them"},
        {"21.6", "only the console part of the test prints; `@P_TEST_NO_MAIN` leaves it out of a firmware"},
    };
    return deviations;
}

std::string detail::PolicyReport(PolicyExportModel const& model, std::string const& headerName,
    PolicyExportCost const& cost, PolicyTestSequence const& sequence)
{
    PolicyExportOperations const total = cost.Total();
    std::string const test = StemOf(headerName) + "_test.c";
    std::ostringstream out;
    out << "# " << headerName << ": what it costs and what was checked\n\n"
        << "Generated by PPOStudio (ppokit-run export) with the header. Task `" << InComment(model.task->name)
        << "`, update " << model.update << ", policy sha256 `" << model.policySha256 << "`.\n\n"
        << "## Memory\n\nCounted for a 32-bit processor.\n\n| What | Bytes |\n|---|---:|\n"
        << "| Constants: weights and tables, which can stay in flash | " << Grouped(cost.constantBytes) << " |\n"
        << "| `" << model.prefix << "_state`, one per agent | " << Grouped(cost.stateBytes) << " |\n"
        << "| Arrays on the stack during `" << model.prefix << "_act` | " << Grouped(cost.stackBytes) << " |\n\n"
        << "Nothing is allocated. The compiler adds the code itself to the flash, and about a hundred bytes or more to the\n"
        << "stack (scalars, return addresses, the C library): measure them before you size a task, for instance with the\n"
        << "option `-fstack-usage` of GCC and the program `arm-none-eabi-size` of its version for Arm.\n\n"
        << "## One decision\n\n"
        << "The most that one decision can need, whatever the observation. Comparisons and copies are not counted.\n\n"
        << "| Block | Parameters | Additions | Multiplications | Divisions | Library calls |\n|---|---:|---:|---:|---:|---|\n";
    std::uint64_t parameters = 0;
    for (PolicyExportCost::Block const& block : cost.blocks)
    {
        parameters += block.parameters;
        out << "| " << InCell(block.name) << " | " << Grouped(block.parameters) << " | "
            << Grouped(block.operations.additions) << " | " << Grouped(block.operations.multiplications) << " | "
            << Grouped(block.operations.divisions) << " | " << FunctionsOf(block.operations) << " |\n";
    }
    out << "| **Total** | " << Grouped(parameters) << " | " << Grouped(total.additions) << " | "
        << Grouped(total.multiplications) << " | " << Grouped(total.divisions) << " | " << FunctionsOf(total) << " |\n\n"
        << "Every operation is in `float`";
    if (cost.doubleOperations != 0)
    {
        out << ", except " << Grouped(cost.doubleOperations)
            << " in `double` for " << DoubleUsers(cost) << ": slower on a processor without\ndouble precision (a Cortex-M4, for instance)";
    }
    out << ".\n\n## Check it on your board\n\n`" << test << "` ";
    if (sequence.steps != 0)
    {
        out << "replays " << sequence.steps << " decisions of the training library, then checks that wrong observations are refused.\n";
    }
    else
    {
        out << "checks that wrong observations are refused. It replays **no decision**: for every\nobservation drawn, the training library refused the output of the network, or the choice was not clear enough to\ncompare between two machines. Its OK says nothing of the decisions.\n";
    }
    out << "Its first comment says how to run it. Do not compile with `-ffast-math`: it can remove the checks of the inputs,\nand this test does not always see it.\n\n"
        << "## MISRA C:2012\n\n"
        << "The code is written to follow MISRA C:2012. The tests of PPOStudio run the MISRA addon of cppcheck on exports that\n"
        << "use every block, and accept only the deviations below. That addon does not cover every rule, and this file was not\n"
        << "checked one by one: for a project that needs compliance, run your own tool on it.\n\n"
        << "| Rule | Why the code departs from it |\n|---|---|\n";
    for (MisraDeviation const& deviation : PolicyExportDeviations())
    {
        out << "| " << deviation.rule << " | "
            << Replaced(deviation.reason, "@P", UpperCase(model.prefix)) << " |\n";
    }
    out << "\n## What this is not\n\n"
        << "**This code is not certified.** A certification (DO-178C, ISO 26262...) covers a whole product and its\n"
        << "process. Nothing here proves that the network decides well on every observation: keep a simple safety rule, written\n"
        << "by hand, around what it decides, and choose what to do when `" << model.prefix << "_act` refuses.\n";
    return out.str();
}

} // namespace ppokit::tools
