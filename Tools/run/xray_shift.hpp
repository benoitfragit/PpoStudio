// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/** @file xray_shift.hpp
 * @brief A local, single-coordinate sensitivity check on a recorded categorical decision.
 */
#pragma once

#include "xray_probe.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace ppokit::schema {
struct Project;
}

namespace ppokit::tools {
/** @brief The task or its networks are of a kind the analysis does not replay: recording again changes nothing. */
struct XrayUnsupported final : std::invalid_argument
{
    using std::invalid_argument::invalid_argument;
};

struct XrayAudit final
{
    std::string policySha256;
    std::string xraySha256;
    std::string taskContract;
    std::uint64_t update = 0;
    std::size_t records = 0;
    std::size_t episodes = 0;
    std::size_t decisions = 0;
    bool criticValuesChecked = false;
    std::vector<std::size_t> agentDecisions;
    std::vector<std::size_t> actionCounts;
};

/** @brief Replay single-agent categorical or team decisions, rejecting incomplete episodes and inconsistent labels. */
XrayAudit AuditProjectDecisions(schema::Project const& project, std::filesystem::path const& policy,
    std::filesystem::path const& recording);

/** @brief Reject unsupported recordings before allocating a record or evaluating a snapshot. */
void RequireShiftHeader(view::XrayHeader const& header);

struct XrayShiftResult final
{
    std::uint32_t episode = 0;
    std::uint32_t step = 0;
    float before = 0.F;
    float after = 0.F;
    std::size_t originalAction = 0;
    std::size_t shiftedAction = 0;
    std::vector<double> originalProbabilities;
    std::vector<double> shiftedProbabilities;
    std::string policySha256;
};

/**
 * @brief Verify a recorded decision and vary one continuous input inside caller-supplied bounds.
 * @param record Zero-based index including terminal rows.
 * @param coordinate Zero-based position in the flattened observation.
 * @throws std::exception On unsupported policies, mismatched inputs or invalid shifts.
 */
XrayShiftResult MeasureXrayShift(XrayProbeSetup const& setup, std::filesystem::path const& file,
    std::size_t record, std::size_t coordinate, float delta, float lower, float upper);

/** @brief Inspect a snapshot already read by the viewer. A relative policy path starts at the project root. */
XrayShiftResult MeasureProjectShift(std::filesystem::path const& projectFolder, std::filesystem::path const& policy,
    view::XrayHeader const& header, view::XrayRecord const& decision, std::size_t coordinate,
    float delta, float lower, float upper);

/** @brief Reuse the manifest the CLI loaded to resolve the X-ray file. */
XrayShiftResult MeasureProjectShift(schema::Project const& project, std::filesystem::path const& policy,
    view::XrayHeader const& header, view::XrayRecord const& decision, std::size_t coordinate,
    float delta, float lower, float upper);

/** @brief An input whose value a shift can change, and the values it took in a recording. */
struct ShiftInput final
{
    /** @brief Name of the feature, with its group when two groups use the same name. */
    std::string name;
    std::size_t coordinate = 0;
    float lowest = 0.F;
    float highest = 0.F;
    /** @brief True when only whole numbers were seen: a flag, a count or a position on a grid. */
    bool whole = true;
};

/** @brief What can be shifted in a recording, or why nothing can. */
struct ShiftInputs final
{
    /** @brief The inputs that took at least two values, in observation order. */
    std::vector<ShiftInput> inputs;
    /** @brief One sentence for the user; empty when `inputs` is not. */
    std::string problem;
};

/**
 * @brief Lists the inputs of a recording that a shift can change. Never throws for a file it
 *        cannot use: `problem` says why.
 * @details The first decision is played again, so that a task, a network or a policy that changed since the
 *          recording is said here rather than at the first shift.
 * @param policy Policy the recording was made with. Relative paths start at the project root.
 * @param recording X-ray file.
 */
ShiftInputs ReadShiftInputs(schema::Project const& project, std::filesystem::path const& policy,
    std::filesystem::path const& recording);
} // namespace ppokit::tools
