// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ppokit::schema {
struct Project;
}

namespace ppokit::tools {

/** @brief What the audit of the last evaluation X-ray found, or why none could be audited. */
struct XrayCheck final
{
    /** @brief One line for the reader, without a command. */
    std::string text;
    /**
     * @brief The suite to record for the audit to have something to read. Empty when nothing is
     *        missing, and when recording would change nothing (a task the audit cannot replay).
     */
    std::string suiteToRecord{};
    /** @brief What the audit does not prove, for the report; empty without an audit. */
    std::string limits{};
};

/**
 * @brief Audits the evaluation X-ray of the project that matches its last update.
 * @param requiredSuite The suite whose recording is wanted. Empty for any; the one to record is then the
 *        first suite of eval/ that runs during training, else the first one.
 */
XrayCheck CheckLatestXray(schema::Project const& project, std::uint64_t lastUpdate, std::string const& requiredSuite);

/** @brief The arguments of the ppokit-run that records the X-ray of `suite` with the LATEST agent of the project in `folder`. */
std::vector<std::string> XrayRecordArguments(std::string const& folder, std::string const& suite);

/**
 * @brief The same for the HTML report: a missing recording comes with the command that makes it, to
 *        run in the project folder, since a shared page names no folder of this machine.
 */
std::string AssistantXray(schema::Project const& project, std::uint64_t lastUpdate, std::string const& requiredSuite);

} // namespace ppokit::tools
