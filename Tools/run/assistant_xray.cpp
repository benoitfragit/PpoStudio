#include "assistant_xray.hpp"

#include "ppokit/eval/evaluation.hpp"
#include "ppokit/schema/project.hpp"
#include "xray_shift.hpp"

#include <filesystem>
#include <set>
#include <stdexcept>

namespace ppokit::tools {

std::string AssistantXray(schema::Project const& project, std::uint64_t lastUpdate,
    std::string const& requiredSuite)
{
    namespace fs = std::filesystem;
    // Printed as is in the report and in Studio: it says how to get what is missing.
    std::string const command = "ppokit-run eval --project DIR --suite " + (requiredSuite.empty() ? "NAME" : requiredSuite)
        + " --model LATEST --replay --xray";
    std::string const missing = "No evaluation X-ray to check. To record one: " + command;
    try
    {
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
            return "X-ray unavailable. Missing or irregular project input.";
        auto const policy = fs::absolute(project.TrainingPolicy());
        if (!fs::is_regular_file(fs::symlink_status(policy))) return "X-ray unavailable. Missing LATEST policy.";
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

                return "X-ray " + suite + " at update " + std::to_string(lastUpdate) + ". Replayed "
                    + std::to_string(audit.decisions) + " decisions over " + std::to_string(audit.episodes)
                    + " episodes. Critic values " + (audit.criticValuesChecked ? "checked." : "not checked.")
                    + " Capture origin unverified.";
            }
            catch (std::exception const&)
            {
                // A stale or unsupported recording must not hide a matching one.
            }
        }
        return "X-ray unavailable. No recording matches the latest policy, for example because training went on after it. "
               "To record a new one: " + command;
    }
    catch (std::exception const&)
    {
        return "X-ray unavailable. Cannot inspect project files.";
    }
}

} // namespace ppokit::tools
