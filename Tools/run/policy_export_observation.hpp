// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/policy_export_observation.hpp
 * @brief What an exported header adds when the project computes its observation (compute.json): `<prefix>_observe`.
 */
#pragma once

#include "policy_export_companions.hpp"

#include "ppokit/compute/recipe.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace ppokit::tools::detail {

/** @brief The computation of an observation written in C99: the operations of compute::Runner, in their order. */
struct ObservationSource final
{
    /** @brief The signals to give, one line of comment each. */
    std::string signalNames;
    /** @brief The helpers of the function, `<prefix>_priv_single` and `<prefix>_priv_whole`; empty when it calls none. */
    std::string helper;
    /** @brief The body of the function, up to the array `computed`. */
    std::string statements;
    /** @brief Conditions on the flags and the categories read, each followed by `&&`: compute::SignalRow refuses the same values. */
    std::string checks;
    std::size_t signals = 0;
    /** @brief Position in the observation of each computed value. */
    std::vector<std::size_t> places;
    /** @brief Operations, in double but for the functions whose name ends with `f`. */
    PolicyExportOperations operations;
};

ObservationSource WriteObservationSource(compute::Recipe const& computation, schema::TaskSchema const& task, std::string const& prefix);

/** @brief Signals drawn, and what the training library computes from them. */
struct ObservationTestSequence final
{
    /** @brief 0 when no signals drawn gave finite values away from the edges of the computation. */
    std::size_t steps = 0;
    std::vector<double> signals;
    std::vector<float> values;
};

/** @brief The same computation gives the same sequence. A row is kept only if a tiny change of it changes little. */
ObservationTestSequence DrawObservationSequence(compute::Recipe const& computation);

} // namespace ppokit::tools::detail
