// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/policy_export_companions.hpp
 * @brief What accompanies an exported header (policy_export.hpp): its test and its report.
 */
#pragma once

#include "ppokit/tools/policy_export.hpp"

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace ppokit::tools::detail {

/** @brief One deterministic decision of the training library; `newEpisode` clears its memory first. */
using Decide = std::function<void(float const* observation, float* action, bool newEpisode)>;

/** @brief Load once through the native learner for either export. All references expire on return. */
using VisitPolicy = std::function<void(PolicyExportModel const&, Decide const&)>;
void WithLoadedPolicy(PolicyExportSetup const& setup, VisitPolicy const& visit);

/** @brief Decisions of the training library that the test of the header replays. */
struct PolicyTestSequence final
{
    /** @brief Decisions; 0 when no valid observation was found (an input the draw does not understand). */
    std::size_t steps = 0;
    /** @brief Decisions between two resets of the memory. */
    std::size_t episodeSteps = 0;
    std::vector<float> observations;
    std::vector<float> actions;
};

/**
 * @brief Draws observations the policy accepts and records what it decides.
 * @details The same model gives the same sequence. A sequence is kept only if a very small change of
 * its observations leaves every choice as it is: the C library of a board may round the last bit
 * of a logit differently.
 */
PolicyTestSequence DrawTestSequence(PolicyExportModel const& model, Decide const& decide);

/** @brief The C99 source of the test; `headerName` is what it includes. */
std::string PolicyTestSource(PolicyExportModel const& model, std::string const& headerName,
    PolicyTestSequence const& sequence);

/** @brief The Markdown report of an export. */
std::string PolicyReport(PolicyExportModel const& model, std::string const& headerName, PolicyExportCost const& cost,
    PolicyTestSequence const& sequence);

// Shared with the writer of the header (policy_export.cpp).
std::string AsFloating(std::string text);
std::string PolicyFloatLiteral(float value, std::string const& what);
std::string Replaced(std::string text, std::string const& mark, std::string const& by);
std::string UpperCase(std::string text);
std::string InComment(std::string text);
/** @brief A bound of task.json as a finite float. */
float ClipBound(double bound) noexcept;
/** @brief The group of the component `axis` when the environment clips it to its bounds, else null. */
schema::ActionGroup const* ClippedGroup(schema::TaskSchema const& task, std::size_t axis) noexcept;
/** @brief The group of the component `axis` when its command is a tanh between its bounds; null otherwise. */
schema::ActionGroup const* TanhGroup(schema::TaskSchema const& task, std::size_t axis) noexcept;

} // namespace ppokit::tools::detail
