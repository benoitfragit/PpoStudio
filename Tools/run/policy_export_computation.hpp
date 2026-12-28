// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/policy_export_computation.hpp
 * @brief What an exported header adds for compute.json: `<prefix>_observe` computes the observation, `<prefix>_command` the commands.
 */
#pragma once

#include "policy_export_companions.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace ppokit::tools::detail {

/** @brief Where the values of one input of a computation are: in the signals to give, in the action, or in the state of the agent. */
struct ExportedInput final
{
    schema::InputMoment moment = schema::InputMoment::Now;
    /** @brief The first of its values. */
    std::size_t from = 0;
};

/** @brief The signals both functions read, each once, and where every input is. */
struct ExportedInputs final
{
    std::vector<schema::SignalSpec> signals;
    std::size_t signalSize = 0;
    std::vector<ExportedInput> observation;
    std::vector<ExportedInput> actions;
    /** @brief Values that the blocks of each computation keep from one step to the next. */
    std::size_t observationKept = 0;
    std::size_t actionsKept = 0;

    /** @brief Whether the observation, or any of the two, reads the command of the step before or the start of the episode. */
    bool ObservationReadsCommand() const noexcept;
    bool ReadsCommand() const noexcept;
    /** @brief Whether `<prefix>_observe` takes the state of the agent. */
    bool ObservationTakesState() const noexcept { return observationKept != 0 || ObservationReadsCommand(); }
};

ExportedInputs PlaceInputs(PolicyExportComputation const& computation);

/** @brief The signals to give, one line of comment for each value. */
std::string DescribeSignals(ExportedInputs const& inputs);

/** @brief One computation written in C99: the operations of compute::Runner, in their order. */
struct ComputationSource final
{
    /** @brief The body of the function, up to the array `computed`. */
    std::string statements;
    /** @brief Conditions on the flags, the categories and the presences read, each followed by `&&`: compute::SignalRow refuses the same values. */
    std::string checks;
    /** @brief It calls `<prefix>_priv_single`. */
    bool rounds = false;
    bool readsSignals = false;
    std::size_t outputs = 0;
    /** @brief The body once the values are accepted: what the blocks keep for the next step. */
    std::string keeps;
    /** @brief Operations, in double but for the functions whose name ends with `f`. */
    PolicyExportOperations operations;
};

/** @param memory The array of the state where the blocks keep their values. */
ComputationSource WriteComputation(compute::Recipe const& recipe, std::vector<ExportedInput> const& places, std::string const& memory,
    std::string const& prefix);

/** @brief The C99 functions the statements and the checks call. */
std::string ComputationHelpers(ComputationSource const& observation, ComputationSource const& actions, std::string const& prefix);

/** @brief Position in the observation of each computed value. */
std::vector<std::size_t> ComputedPlaces(compute::Recipe const& observation, schema::TaskSchema const& task);

/** @brief Inputs drawn, and what the training library computes from them. Every row has all the columns. */
struct ComputationTestSequence final
{
    /** @brief 0 when no inputs drawn gave finite values away from the edges of the computation. */
    std::size_t steps = 0;
    std::vector<double> signals;
    std::vector<float> actions;
    /** @brief The commands of the step before, and whether there was one. */
    std::vector<float> previous;
    std::vector<bool> started;
    /** @brief What the blocks kept: as many values as the recipe keeps, all zeros at the first step. */
    std::vector<double> kept;
    /** @brief The computed values of the observation, or the whole command. */
    std::vector<float> values;
};

struct ComputationTests final
{
    ComputationTestSequence observation;
    ComputationTestSequence commands;
};

/** @brief The same computation gives the same sequences. A row is kept only if a tiny change of it changes little. */
ComputationTestSequence DrawObservationSequence(PolicyExportComputation const& computation, schema::TaskSchema const& task);
ComputationTestSequence DrawCommandSequence(PolicyExportComputation const& computation, schema::TaskSchema const& task);

} // namespace ppokit::tools::detail
