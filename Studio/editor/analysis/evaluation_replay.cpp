// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "ppokit/editor/evaluation_replay.hpp"

#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/artifacts/sha256.hpp"

#include "ppokit/editor/evaluation_document.hpp"
#include "ppokit/eval/evaluation_report.hpp"

#include <nlohmann/json.hpp>

#include <fstream>
#include <stdexcept>

namespace ppokit::editor {
namespace fs = std::filesystem;

void SaveEvaluationReplaySource(fs::path const& report, std::string const& policyDigest)
{
    auto const replay = fs::path(report).replace_extension(".ppkr");
    nlohmann::json const source{{"schema", "ppokit.evaluation-replay/1"}, {"policy_sha256", policyDigest},
        {"report_sha256", artifacts::Sha256OfFile(report)}, {"replay_sha256", artifacts::Sha256OfFile(replay)}};
    artifacts::WriteFileAtomically(fs::path(report).replace_extension(".ppkr.json"), [&](std::ostream& out) { out << source << '\n'; },
        artifacts::AtomicWriteOptions{}, "evaluation replay source");
}

std::string EvaluationReplayProblem(fs::path const& report, std::string const& displayedDigest,
    std::string const& policyDigest)
{
    try
    {
        auto const replay = fs::path(report).replace_extension(".ppkr");
        if (!fs::is_regular_file(replay)) return "This evaluation has no replay.";
        nlohmann::json source;
        std::ifstream(fs::path(report).replace_extension(".ppkr.json")) >> source;
        if (source.at("schema") != "ppokit.evaluation-replay/1" || policyDigest.empty())
            return "The replay's model is unknown.";
        if (source.at("policy_sha256") != policyDigest) return "This replay is from another model.";
        if (source.at("report_sha256") != displayedDigest || artifacts::Sha256OfFile(report) != displayedDigest)
            return "This replay is from a different evaluation.";
        if (artifacts::Sha256OfFile(replay) != source.at("replay_sha256"))
            return "The replay file has changed.";
        return {};
    }
    catch (std::exception const&)
    {
        return "This replay could not be verified.";
    }
}

std::vector<std::string> EvaluationRecordingArguments(schema::Project const& project, std::string const& suite,
    std::string const& displayedDigest)
{
    nlohmann::ordered_json source;
    std::string digest;
    auto const path = eval::EvaluationReportPath(project.Checkpoints(), suite);
    auto const saved = eval::detail::ReadSavedEvaluation(path, source, &digest);
    if (digest != displayedDigest || saved.report.suite != suite)
        throw std::runtime_error("The report changed. Read the results again.");
    EvaluationDocument const suites(project.Evaluations(), schema::LoadTaskSchema(project.Task()).metrics);
    std::size_t index = 0;
    while (index < suites.Suites().size() && suites.Suites()[index].name != suite) ++index;
    if (index == suites.Suites().size() || source.value("evaluation_suite_sha256", "") != suites.Sha256(index))
        throw std::runtime_error("The suite or its seeds changed. Evaluate again.");
    if (source.value("context_source", "") == "explicit")
        throw std::runtime_error("Evaluate again with the same environment state and --replay.");

    fs::path const policy(source.value("policy_file", ""));
    if (!fs::is_regular_file(policy) || artifacts::Sha256OfFile(policy) != saved.report.policySha256)
        throw std::runtime_error("The evaluated model is no longer available. Evaluate again.");
    auto const projectPath = project.manifestName.empty() ? project.root : project.Manifest();
    std::vector<std::string> args{"eval", "--project", projectPath.u8string(), "--suite", suite, "--replay"};
    // BEST owns a saved environment context. A LATEST report can name either the
    // policy or the training checkpoint, so keep its exact file.
    if (saved.policyRole == "BEST") args.push_back("--best");
    else args.insert(args.end(), {"--policy", policy.u8string()});
    if (saved.report.curriculum)
        args.insert(args.end(), {"--curriculum-stage", saved.report.curriculum->name});
    return args;
}

} // namespace ppokit::editor
