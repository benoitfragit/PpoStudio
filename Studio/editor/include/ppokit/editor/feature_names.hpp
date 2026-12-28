// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/editor/feature_names.hpp
 * @brief The names task.json gives to the values a block receives, for a choice by name.
 */
#pragma once

#include "ppokit/editor/graph_document.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace ppokit::editor {

/** @brief One value of a vector, or one column of a set of entities. */
struct FeatureName final
{
    /**
     * @brief "airspeed", or "flight.airspeed" when the values come from several groups; a value
     *        its group does not name is "lidar[12]". A column of stacked sets that name it differently
     *        is "north / x". The same name twice gets its input block, "flight_2.airspeed", or a
     *        number, "airspeed (2)".
     */
    std::string name;
    /** @brief The column of a set that says whether the entity is present; of stacked sets, in each of them. */
    bool presence = false;
};

/**
 * @brief The values that reach the input of a block, in order, with their names.
 * @details The names are followed from the input blocks through select, concat and concat_sets,
 * which copy values. The drawing may be unfinished.
 * @return Empty when task.json names none of them, or when another block computes them.
 */
std::vector<FeatureName> InputFeatureNames(GraphDocument const& document, schema::TaskSchema const& task,
    Network network, std::string const& node);

/** @brief The "indices" of a select block; nothing when they are not a list of whole numbers from 0. */
std::optional<std::vector<std::size_t>> SelectedIndices(EditorNode const& node);

/** @brief `indices` without `feature`, or with it at the end when it was absent. */
std::vector<std::size_t> ToggledFeature(std::vector<std::size_t> indices, std::size_t feature);

/** @brief `indices` with the one at place `from` moved to place `to`; the others keep their order. */
std::vector<std::size_t> MovedFeature(std::vector<std::size_t> indices, std::size_t from, std::size_t to);

} // namespace ppokit::editor
