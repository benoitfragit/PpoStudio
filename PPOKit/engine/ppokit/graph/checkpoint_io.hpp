// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/graph/checkpoint_io.hpp
 * @brief Text sections of a graph checkpoint: parameter tensors, Adam moments, a counter,
 *        and the statistics and schedule state of the optional stabilizations.
 * @details Floats are written with 9 significant digits, enough to read back the same
 * float bit for bit on every IEEE platform; the file stays readable and diffable. A
 * section starts with its label, so a damaged or foreign file is reported with the
 * section that does not fit. Reading fills staging vectors: nothing is applied to a
 * network until the whole file has been read. The caller's stream uses the classic locale:
 * WriteFileAtomically gives such a stream, a reader imbues its own.
 */
#pragma once

#include "ppokit/artifacts/random_state.hpp"
#include "ppokit/core/running_moments.hpp"
#include "ppokit/graph/adam.hpp"
#include "ppokit/graph/blocks.hpp"

#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <istream>
#include <limits>
#include <optional>
#include <ostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace ppokit::graph::checkpoint {

/** @brief Values of each tensor of a section, in order. */
using Tensors = std::vector<std::vector<float>>;

/**
 * @brief Writes the line of a tensor: the number of its values, then each of them.
 * @details The same bytes as `out << value` with 9 digits, for less than half of the work: a stream asks its locale about each number.
 */
inline void WriteValues(std::ostream& out, std::vector<float> const& values)
{
    // The longest one has a sign, nine digits, a point and an exponent.
    std::array<char, 32> number;
    std::string line = std::to_string(values.size());
    for (float const value : values)
    {
        char const* const end = std::to_chars(number.data(), number.data() + number.size(), static_cast<double>(value),
            std::chars_format::general, std::numeric_limits<float>::max_digits10).ptr;
        line += ' ';
        line.append(static_cast<char const*>(number.data()), end);
    }
    out << line << '\n';
}

inline void WriteTensors(std::ostream& out, char const* label, std::vector<Parameter*> const& parameters)
{
    out << label << ' ' << parameters.size() << '\n';
    for (Parameter const* parameter : parameters) WriteValues(out, parameter->value);
}

inline void WriteMoments(std::ostream& out, char const* label, Tensors const& moments)
{
    out << label << ' ' << moments.size() << '\n';
    for (std::vector<float> const& tensor : moments) WriteValues(out, tensor);
}

/** @brief The section after the actor in a training checkpoint of DQN; PPO and MAPPO write "critic" there. */
inline constexpr char const* DqnTargetLabel = "dqn_target";

/** @brief The section after the actor in a training checkpoint of SAC. */
inline constexpr char const* SacCriticLabel = "sac_critic1";

/** @brief The section after the policy in a training checkpoint of the learning by imitation. */
inline constexpr char const* ImitationAdamLabel = "imitation_adam";

/** @brief Whether `label` is what follows the actor in the training checkpoint of some algorithm. */
inline bool StartsLearner(std::string const& label)
{
    return label == "critic" || label == DqnTargetLabel || label == SacCriticLabel || label == ImitationAdamLabel;
}

/** @brief Reads the label of the next section and checks it. */
inline void RequireLabel(std::istream& in, char const* label, std::string const& source)
{
    std::string found;
    if (!(in >> found) || found != label)
    {
        std::string const expected = label;
        if (StartsLearner(found) && StartsLearner(expected))
        {
            throw std::runtime_error(source + ": another algorithm (\"algorithm\" in training.json) trained this "
                + "checkpoint, and cannot be continued by this one: start again with --fresh, or put the former one back");
        }
        throw std::runtime_error(source + ": damaged checkpoint: expected the section '" + label + "', found '"
            + found + "'");
    }
}

/**
 * @brief Reads a section of tensors whose sizes must match `expected`.
 * @throws std::runtime_error naming the section and the tensor that does not fit.
 */
inline Tensors ReadTensors(std::istream& in, char const* label, std::vector<std::size_t> const& expected,
    std::string const& source)
{
    RequireLabel(in, label, source);
    std::size_t count = 0;
    in >> count;
    if (!in || count != expected.size())
    {
        throw std::runtime_error(source + ": damaged checkpoint: '" + label + "' holds " + std::to_string(count)
            + " tensors, the network has " + std::to_string(expected.size()));
    }
    Tensors tensors(count);
    for (std::size_t tensor = 0; tensor < count; ++tensor)
    {
        std::size_t size = 0;
        in >> size;
        if (!in || size != expected[tensor])
        {
            throw std::runtime_error(source + ": damaged checkpoint: tensor " + std::to_string(tensor) + " of '"
                + label + "' holds " + std::to_string(size) + " values, the network expects "
                + std::to_string(expected[tensor]));
        }
        tensors[tensor].resize(size);
        for (float& value : tensors[tensor])
        {
            if (!(in >> value) || !std::isfinite(value))
            {
                throw std::runtime_error(source + ": damaged checkpoint: invalid value in '" + label + "'");
            }
        }

    }
    return tensors;
}

/** @brief Sizes of the tensors, for ReadTensors. */
inline std::vector<std::size_t> SizesOf(std::vector<Parameter*> const& parameters)
{
    std::vector<std::size_t> sizes;
    for (Parameter const* parameter : parameters)
    {
        sizes.push_back(parameter->value.size());
    }
    return sizes;
}

/** @brief Copies staged values into the parameters (sizes already checked). */
inline void Apply(Tensors const& tensors, std::vector<Parameter*> const& parameters) noexcept
{
    for (std::size_t tensor = 0; tensor < parameters.size(); ++tensor)
    {
        parameters[tensor]->value = tensors[tensor];
    }
}

/** @brief The section "rng" and the engine's state in the portable (standard) form. */
inline void WriteRandomState(std::ostream& out, std::mt19937 const& engine)
{
    out << "rng\n" << artifacts::StandardRandomText(engine) << '\n';
}

/**
 * @brief Reads the section "rng" (standard or libstdc++ form, from any platform).
 * @throws std::runtime_error naming `source` for a missing or damaged state.
 */
inline std::mt19937 ReadRandomState(std::istream& in, std::string const& source)
{
    RequireLabel(in, "rng", source);
    std::string line;
    in >> std::ws;
    std::getline(in, line);
    return artifacts::ParseRandomText(line, source);
}

/** @brief The section "environment_rng": the generators of the environments, one per line (environment_random.hpp). */
inline void WriteEnvironmentRandom(std::ostream& out, std::vector<std::mt19937> const& engines)
{
    out << "environment_rng " << engines.size() << '\n';
    for (std::mt19937 const& engine : engines)
    {
        out << artifacts::StandardRandomText(engine) << '\n';
    }
}

/**
 * @brief Reads the generators of a section whose label was already read (ReadOptionalLabel).
 * @throws std::runtime_error naming `source` for a missing or damaged state.
 */
inline std::vector<std::mt19937> ReadEnvironmentRandomAfterLabel(std::istream& in, std::string const& source)
{
    std::size_t count = 0;
    if (!(in >> count) || count == 0)
    {
        throw std::runtime_error(source + ": damaged checkpoint: 'environment_rng' holds no generator");
    }
    // One after the other: a damaged count meets the end of the file, not an allocation.
    std::vector<std::mt19937> engines;
    for (std::size_t environment = 0; environment < count; ++environment)
    {
        std::string line;
        in >> std::ws;
        std::getline(in, line);
        engines.push_back(artifacts::ParseRandomText(line, source));
    }
    return engines;
}

/** @brief Refuses to go on without the generators a checkpoint holds: the same training would play other actions. */
inline void RefuseEnvironmentRandom(std::string const& source)
{
    throw std::runtime_error(source + ": in this training each environment draws its actions from a generator of its own, "
        "and training.json no longer asks for it: put \"random\": \"per_environment\" back, or start again (--fresh)");
}

/** @brief Writes an optimizer's state as section `label`: its step count, then both moments. */
inline void WriteAdam(std::ostream& out, char const* label, Adam::State const& state)
{
    out << label << ' ' << state.steps << '\n';
    WriteMoments(out, "first", state.first);
    WriteMoments(out, "second", state.second);
}

/**
 * @brief Reads section `label` written by WriteAdam, for an optimizer of `parameters`.
 * @throws std::runtime_error naming `source` for a missing or damaged section.
 */
inline Adam::State ReadAdam(std::istream& in, char const* label, std::vector<Parameter*> const& parameters,
    std::string const& source)
{
    RequireLabel(in, label, source);
    Adam::State state;
    std::string count;
    in >> count;
    auto const parsed = std::from_chars(count.data(), count.data() + count.size(), state.steps);
    if (parsed.ec != std::errc{} || parsed.ptr != count.data() + count.size())
    {
        throw std::runtime_error(source + ": invalid Adam step count");
    }
    std::vector<std::size_t> const sizes = SizesOf(parameters);
    state.first = ReadTensors(in, "first", sizes, source);
    state.second = ReadTensors(in, "second", sizes, source);
    return state;
}

/**
 * @brief Writes running statistics as section `label`: their number, then count, mean and
 *        m2 of each, with every digit of a double.
 */
inline void WriteStatistics(std::ostream& out, char const* label, std::vector<core::RunningMoments> const& statistics)
{
    out << label << ' ' << statistics.size() << '\n' << std::setprecision(std::numeric_limits<double>::max_digits10);
    for (core::RunningMoments const& moments : statistics)
    {
        out << moments.count << ' ' << moments.mean << ' ' << moments.m2 << '\n';
    }
}

/** @brief ReadStatistics of a section whose label was already read (ReadOptionalLabel). */
inline std::vector<core::RunningMoments> ReadStatisticsAfterLabel(std::istream& in, char const* label,
    std::size_t expected, std::string const& source)
{
    std::size_t count = 0;
    in >> count;
    if (!in || count != expected)
    {
        throw std::runtime_error(source + ": damaged checkpoint: '" + label + "' holds " + std::to_string(count)
            + " statistics, " + std::to_string(expected) + " expected");
    }
    std::vector<core::RunningMoments> statistics(count);
    for (core::RunningMoments& moments : statistics)
    {
        if (!(in >> moments.count >> moments.mean >> moments.m2) || !moments.Valid())
        {
            throw std::runtime_error(source + ": damaged checkpoint: invalid statistics in '" + label + "'");
        }
    }
    return statistics;
}

/**
 * @brief Reads section `label` written by WriteStatistics, holding `expected` statistics.
 * @throws std::runtime_error naming `source` for a missing, damaged or impossible section.
 */
inline std::vector<core::RunningMoments> ReadStatistics(std::istream& in, char const* label, std::size_t expected,
    std::string const& source)
{
    RequireLabel(in, label, source);
    return ReadStatisticsAfterLabel(in, label, expected, source);
}

/** @brief Writes one number as section `label`, with every digit of a double. */
inline void WriteNumber(std::ostream& out, char const* label, double value)
{
    out << label << ' ' << std::setprecision(std::numeric_limits<double>::max_digits10) << value << '\n';
}

/** @brief Reads the finite number of a section whose label was already read. */
inline double ReadNumber(std::istream& in, char const* label, std::string const& source)
{
    double value = 0.0;
    if (!(in >> value) || !std::isfinite(value))
    {
        throw std::runtime_error(source + ": damaged checkpoint: invalid number in '" + label + "'");
    }
    return value;
}

/**
 * @brief Label of the next optional section at the end of a payload, or nothing at its end.
 * @details A checkpoint written without the optional stabilizations ends where it always
 * ended: reading it finds no label, and artifacts::RequirePayloadEnd still holds.
 */
inline std::optional<std::string> ReadOptionalLabel(std::istream& in)
{
    std::string label;
    if (in >> label)
    {
        return label;
    }
    return std::nullopt;
}

} // namespace ppokit::graph::checkpoint
