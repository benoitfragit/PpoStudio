// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/editor/algorithm_catalog.hpp
 * @brief The algorithms the Training page offers beside PPO and MAPPO, each with its settings (no GUI).
 * @details Adding one here is enough for the page and its document: its line in the list of algorithms, its
 * settings with their help, and its section of training.json.
 */
#pragma once

#include "ppokit/core/ppo_parameter_specs.hpp"
#include "ppokit/editor/ppo_help.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace ppokit::editor {

/** @brief An algorithm of training.json with a section of its own. */
struct AlgorithmEntry final
{
    /** @brief Its name in "algorithm", and the name of its section. */
    char const* name;
    /** @brief Its name on the page. */
    char const* label;
    /** @brief When to choose it, for the help of the list. */
    char const* purpose;
    core::PpoParameterSpec const* specs;
    std::size_t count;
    /** @brief One help entry per parameter, in the order of `specs`. */
    std::vector<HelpEntry> const& (*help)();
    /** @brief The settings shown first, in reading order: positions in `specs`. The others are advanced. */
    std::vector<std::size_t> main;
    /** @brief What is wrong with the values together, in plain language; empty when they work together. */
    std::string (*check)(std::vector<double> const& values);
    /** @brief Why this algorithm cannot learn `task`, in one short sentence; empty when it can. */
    std::string (*refusal)(schema::TaskSchema const& task);
};

/** @brief The algorithms, in the order of the list. PPO is not one of them: its settings are core::PpoParameterValues. */
std::vector<AlgorithmEntry> const& AlgorithmCatalog();

/** @brief Why environments cannot share the steps of an update equally, with the numbers that can; empty when they do. */
std::string UnequalShare(double rolloutSteps, double environments);

/** @brief Whether the entry is imitation: it learns from demonstrations, not by playing. False for PPO (null). */
bool CopiesATeacher(AlgorithmEntry const* algorithm);

} // namespace ppokit::editor
