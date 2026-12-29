// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "ppokit/editor/stage_check.hpp"
#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/eval/evaluation.hpp"
#include "ppokit/runtime/curriculum.hpp"
#include "ppokit/runtime/publication.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <nlohmann/json.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <thread>

namespace {
using namespace ppokit;
using Json = nlohmann::json;
namespace fs = std::filesystem;

void Require(bool ok, std::string const& message)
{
    if (!ok) throw std::runtime_error(message);
}

// This executable stands in for ppokit-run. The normal evaluation, model and BEST are sentinels.
int Evaluate(int argc, char** argv)
{
    auto argument = [&](std::string const& key) {
        for (int i = 2; i + 1 < argc; ++i)
            if (argv[i] == key) return std::string(argv[i + 1]);
        throw std::runtime_error("Missing " + key);
    };
    fs::path const root = fs::u8path(argument("--project"));
    Require(argument("--model") == "LATEST" && argument("--suite") == "validation", "wrong evaluation");
    auto const task = schema::LoadTaskSchema(root / "task.json");
    auto const suite = eval::LoadEvaluationSuite(root / "eval" / "v.json", task.metrics);
    auto const stage = argument("--curriculum-stage");
    std::size_t successes = 0;
    std::ifstream(root / "successes") >> successes;
    eval::EvaluationReport report;
    report.suite = suite.name;
    report.policySha256 = artifacts::Sha256OfFile(root / "checkpoints" / "policy.ppokit");
    report.curriculum = eval::CurriculumStage{stage == "easy" ? 0U : 1U, stage};
    for (auto seed : suite.seeds)
        report.episodes.push_back({seed, 1., 1, true, {stage == "easy" || report.episodes.size() < successes ? 1. : 0., 0.}});
    if (successes == 21) report.episodes.front().metrics[0] = std::numeric_limits<double>::quiet_NaN();
    eval::Summarize(suite, report);
    auto result = Json::parse(report.ToJson());
    result["evaluation_suite_sha256"] = eval::SuiteSha256(suite);
    result["seeds"] = suite.seeds;
    result["episodes_per_seed"] = 1;
    std::ofstream(fs::u8path(argument("--report-file"))) << result;
    return report.Passed() ? 0 : 3;
}

void Run(fs::path const& runner, fs::path const& folder)
{
    schema::Project project;
    project.root = folder;
    project.externalCurriculum = "curriculum.json";
    fs::create_directories(project.Evaluations());
    std::ofstream(project.Task()) << R"({"schema":"ppokit.task/1","name":"game","namespace":"game",
        "observation":{"ball":{"fields":["x"]}},"actions":{"move":{"head":"bernoulli","names":["go"]}},
        "rewards":{"Hit":{}},"metrics":{"caught":{"kind":"flag"},"crash":{"kind":"flag"}}})";
    auto suite = [&](int first, double threshold, int count = 20) {
        std::ofstream(project.Evaluations() / "v.json") << Json{
            {"schema", "ppokit.eval/1"}, {"suite", "validation"}, {"seeds", {{"first", first}, {"count", count}}},
            {"episodes", 1}, {"gates", {{"caught.rate", ">= " + std::to_string(threshold)}, {"crash.rate", "<= 0.1"}}},
            {"during_training", {{"every_updates", 2}}}};
    };
    suite(101, .9);
    auto const curriculum = folder / project.externalCurriculum;
    std::ofstream(curriculum) << R"({"schema":"ppokit.curriculum/1","id":"game","stages":[
        {"name":"easy","payload":{},"promotion":{"source":"updates","updates":1}},
        {"name":"medium","payload":{},"promotion":{"source":"updates","updates":1}},
        {"name":"hard","payload":{},"promotion":{"source":"updates","updates":1}}]})";
    runtime::CurriculumEngine engine(runtime::LoadOrchestrationPlan(curriculum));
    engine.RecordUpdate(1);
    engine.RecordUpdate(2);
    Json const state{{"schema","ppokit.run-training-state/1"},{"environment",""},{"curriculum",engine.StateJson()}};
    runtime::PublishGeneration(project, 2, state.dump(), {1.}, [](fs::path const& learner, fs::path const& policy) {
        std::ofstream(learner) << "training";
        std::ofstream(policy) << "policy";
    });
    auto const normal = project.Checkpoints() / "evaluation_validation.json";
    auto const best = project.Checkpoints() / "best" / "policy.ppokit";
    fs::create_directories(best.parent_path());
    std::ofstream(normal, std::ios::binary) << "normal";
    std::ofstream(best, std::ios::binary) << "best";
    editor::StageCheck check(project);
    auto play = [&](int successes, bool cancel = false) {
        std::ofstream(folder / "successes") << successes;
        check.Start(runner);
        Require(check.Running() && check.Total() == 2, "only passed stages: " + check.Error());
        for (int i = 0; i < 2000 && check.Running(); ++i)
        {
            check.Poll();
            if (cancel && check.Completed() == 1) check.Stop();
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        Require(!check.Running() && check.Error().empty(), "check failed: " + check.Error());
    };
    play(19);
    play(12);
    auto const& history = check.History();
    Require(history.size() == 2 && history.back().size() == 2 && !history.back()[0].dropFrom
        && history.back()[1].dropFrom == 95 && history.back()[1].Percent() == 60, "forgetting vs stable");
    play(11);
    Require(history.back()[1].dropFrom == 95, "the previous drop must not lower the reference");
    auto const saved = check.HistoryPath();
    auto const digest = artifacts::Sha256OfFile(saved);
    play(0, true);
    Require(history.size() == 3 && artifacts::Sha256OfFile(saved) == digest, "Stop kept every old column");
    suite(101, .7);
    play(0);
    Require(history.size() == 1 && !history.back()[1].dropFrom, "different suite");
    play(12);
    play(11);
    Require(!history.back()[1].dropFrom, "one episode is noise");
    play(21);
    Require(!history.back()[1].dropFrom, "a partial check cannot trigger a warning");
    play(0);
    Require(history.back()[1].dropFrom == 60, "a partial check must preserve the best complete result");
    suite(301, .9);
    play(0);
    Require(history.size() == 1 && !history.back()[1].dropFrom, "different seeds");
    play(21);
    Require(history.back()[1].assessed == 0, "a missing flag leaves no comparable percentage");
    play(0);
    Require(!history.back()[1].dropFrom, "a partial result cannot be evidence of forgetting");
    suite(401, .9, 64);
    play(61);
    play(38);
    play(38);
    Require(history[1][1].dropFrom == 95 && history.back()[1].dropFrom == 95
        && history.back()[1].Percent() == 59, "95/59/59 must keep the warning");
    suite(501, .9, 64);
    play(61);
    play(50);
    play(40);
    Require(!history[1][1].dropFrom && history.back()[1].dropFrom == 95
        && history.back()[1].Percent() == 63, "95/78/63 must warn only at the last check");
    suite(601, .9, 64);
    play(61);
    play(61);
    play(61);
    Require(!history[0][1].dropFrom && !history[1][1].dropFrom && !history.back()[1].dropFrom,
        "a stable agent must not trigger a warning");
    suite(101, .9);
    check.Reload();
    Require(history.size() == 3, "original suite kept its own history");
    std::ofstream(project.Evaluations() / "v.json") << R"({"schema":"ppokit.eval/1","suite":"validation",
        "seeds":[101],"episodes":1,"gates":{"success_rate":">= 0.9"}})";
    check.Start(runner);
    Require(!check.Running() && check.Error().find("yes/no") != std::string::npos, "termination is not success");
    suite(101, .9);
    auto plan = Json::parse(std::ifstream(curriculum));
    plan["stages"][0]["payload"]["speed"] = 2;
    std::ofstream(curriculum) << plan;
    check.Start(runner);
    Require(!check.Running() && history.empty(), "changed plan cannot inherit a score");
    Require(artifacts::Sha256OfFile(normal) == artifacts::Sha256Hex("normal")
        && artifacts::Sha256OfFile(best) == artifacts::Sha256Hex("best"), "normal report and BEST preserved");
}
} // namespace

int main(int argc, char** argv)
{
    try
    {
        if (argc > 1 && std::string(argv[1]) == "eval") return Evaluate(argc, argv);
        auto const folder = artifacts::detail::UniqueTemporaryPath(fs::temp_directory_path() / "stage-check", ".test");
        Run(fs::absolute(argv[0]), folder);
        fs::remove_all(folder);
    }
    catch (std::exception const& error) { std::cerr << error.what() << '\n'; return 1; }
    return 0;
}
