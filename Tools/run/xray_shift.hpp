/** @file xray_shift.hpp
 * @brief A local, single-coordinate sensitivity check on a recorded categorical decision.
 */
#pragma once

#include "xray_probe.hpp"

namespace ppokit::schema {
struct Project;
}

namespace ppokit::tools {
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
} // namespace ppokit::tools
