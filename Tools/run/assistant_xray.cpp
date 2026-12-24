// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "assistant_xray.hpp"

#include "ppokit/eval/evaluation.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "xray_shift.hpp"

#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string_view>
#include <system_error>

namespace ppokit::tools {

namespace {

namespace fs = std::filesystem;

/** @brief The words every reason of XrayUnsupported starts with: the answer says "this check" instead. */
constexpr std::string_view UnsupportedSubject = "X-ray analysis ";

/** @brief The name of the first suite of eval/ that runs during training, else of the first one; empty without any. */
std::string SuiteToRecord(schema::Project const& project)
{
    std::set<fs::path> files;
    std::error_code error;
    for (fs::directory_iterator entry(project.Evaluations(), error), end; !error && entry != end; entry.increment(error))
    {
        if (entry->path().extension() == ".json") files.insert(entry->path());
    }
    std::string first;
    for (fs::path const& file : files)
    {
        std::ifstream stream(file);
        nlohmann::json const suite = nlohmann::json::parse(stream, nullptr, false);
        if (!suite.is_object() || !suite.contains("suite") || !suite.at("suite").is_string()) continue;
        std::string const name = suite.at("suite").get<std::string>();
        if (suite.contains("during_training")) return name;
        if (first.empty()) first = name;
    }
    return first;
}

} // namespace

XrayCheck CheckLatestXray(schema::Project const& project, std::uint64_t lastUpdate, std::string const& requiredSuite)
{
    try
    {
        // A replay records the world of the task: without one, nothing can be recorded.
        if (fs::is_regular_file(project.Task()) && !schema::LoadTaskSchema(project.Task()).world)
            return {"X-ray unavailable. task.json declares no \"world\" to replay.", {}};
        std::string const suiteToRecord = requiredSuite.empty() ? SuiteToRecord(project) : requiredSuite;
        if (suiteToRecord.empty()) return {"X-ray unavailable. The project has no evaluation suite to play.", {}};
        XrayCheck const missing{"No evaluation X-ray to check.", suiteToRecord};
        auto const folder = project.Checkpoints();
        if (!fs::exists(folder)) return missing;
        std::set<fs::path> traces;
        for (auto const& entry : fs::directory_iterator(folder))
        {
            auto const& file = entry.path();
            if (file.extension() == ".xray" && file.stem().u8string().rfind("evaluation_", 0) == 0)
                traces.insert(file);
        }
        if (traces.empty()) return missing;

        // Use only the project's LATEST, never a path supplied by a report.
        if (!fs::is_regular_file(project.Task()) || !fs::is_regular_file(project.Network())
            || (fs::exists(project.Training()) && !fs::is_regular_file(project.Training())))
            return {"X-ray unavailable. Missing or irregular project input.", {}};
        auto const policy = fs::absolute(project.TrainingPolicy());
        if (!fs::is_regular_file(fs::symlink_status(policy))) return {"X-ray unavailable. Missing LATEST policy.", {}};
        std::string unsupported;
        for (auto const& trace : traces)
        {
            try
            {
                auto const suite = trace.stem().u8string().substr(11);
                if (!requiredSuite.empty() && suite != requiredSuite) continue;
                auto const file = eval::EvaluationReportPath(folder, suite);
                if (file.empty() || !fs::is_regular_file(fs::symlink_status(file))
                    || !fs::is_regular_file(fs::symlink_status(trace))) continue;
                auto const saved = eval::ReadSavedEvaluation(file);
                if (saved.report.suite != suite || saved.update != lastUpdate) continue;
                auto const audit = AuditProjectDecisions(project, policy, fs::absolute(trace));
                if (audit.update != lastUpdate || audit.policySha256 != saved.report.policySha256
                    || audit.episodes != saved.episodeCount) continue;

                return {"X-ray of '" + suite + "' checked: over " + std::to_string(audit.episodes) + " episodes, the agent of update "
                        + std::to_string(lastUpdate) + " makes the same " + std::to_string(audit.decisions) + " decisions again.",
                    {}, std::string("Critic values ") + (audit.criticValuesChecked ? "checked." : "not checked.")
                        + " Capture origin unverified."};
            }
            catch (XrayUnsupported const& error)
            {
                unsupported = error.what();
            }
            catch (std::exception const&)
            {
                // A stale or unsupported recording must not hide a matching one.
            }
        }
        // Recording again would give the same answer: say why.
        if (!unsupported.empty())
        {
            if (unsupported.rfind(UnsupportedSubject, 0) == 0) unsupported.erase(0, UnsupportedSubject.size());
            return {"X-ray unavailable: this check " + unsupported + '.', {}};
        }
        return {"No evaluation X-ray of the latest agent: training went on since.", suiteToRecord};
    }
    catch (std::exception const&)
    {
        return {"X-ray unavailable. Cannot inspect project files.", {}};
    }
}

std::vector<std::string> XrayRecordArguments(std::string const& folder, std::string const& suite)
{
    return {"eval", "--project", folder, "--suite", suite, "--model", "LATEST", "--replay", "--xray"};
}

std::string AssistantXray(schema::Project const& project, std::uint64_t lastUpdate, std::string const& requiredSuite)
{
    XrayCheck const check = CheckLatestXray(project, lastUpdate, requiredSuite);
    if (check.suiteToRecord.empty()) return check.text + (check.limits.empty() ? "" : " " + check.limits);
    // The name of a suite is an identifier: nothing in the command needs quotes.
    std::string command = "ppokit-run";
    for (std::string const& argument : XrayRecordArguments(".", check.suiteToRecord)) command += ' ' + argument;
    return check.text + " To record one, in the project folder: " + command;
}

} // namespace ppokit::tools
