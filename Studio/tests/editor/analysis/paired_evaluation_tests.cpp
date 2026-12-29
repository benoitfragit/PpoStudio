// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "ppokit/editor/paired_evaluation.hpp"
#include "ppokit/editor/evaluation_episodes.hpp"
#include "ppokit/artifacts/sha256.hpp"

#include <nlohmann/json.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;

struct Reports final
{
    fs::path root = fs::temp_directory_path()
        / ("ppokit compare " + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));

    Reports()
    {
        if (!fs::create_directory(root)) throw std::runtime_error("test folder exists");
    }

    ~Reports()
    {
        std::error_code ignored;
        fs::remove_all(root, ignored);
    }

    void Write(char const* name, Json const& report) const
    {
        fs::create_directory(root / name);
        std::ofstream file(root / name / "evaluation_holdout.json", std::ios::binary);
        file << report.dump(2) << "\r\n";
        file.close();
        if (!file) throw std::runtime_error("writing test report");
    }
};

void EpisodeList(Reports const& files)
{
    using namespace ppokit;
    std::vector<schema::EpisodeMetric> const metrics{
        {"landed", "", "", schema::MetricKind::Flag}, {"crash", "", "", schema::MetricKind::Flag}};
    eval::EvaluationReport report;
    report.suite = "holdout";
    report.gates = {{{"landed.rate", eval::Comparison::GreaterOrEqual, 0.9}, 0.5, false},
        {{"crash.rate", eval::Comparison::LessOrEqual, 0.1}, 0.4, false}};
    report.aggregates = {{"landed.rate", 0.5}, {"crash.rate", 0.4}};
    report.episodes = {{11, 3., 5, true, {0, 0}}, {11, 1., 5, true, {1, 1}}, {22, 2., 4, true, {0, 1}},
        {22, 5., 5, true, {1, 0}}, {33, 1., 6, true, {1, 1}}, {33, 4., 4, true, {1, 0}}};
    Json snapshot = Json::parse(report.ToJson());
    snapshot["seeds"] = {11, 22, 33};
    snapshot["episodes_per_seed"] = 2;
    snapshot["episodes"][4]["metrics"] = {nullptr, nullptr};
    snapshot["episodes"][5]["metrics"] = {nullptr, 0};
    auto const path = files.root / "episodes" / "evaluation_holdout.json";
    files.Write("episodes", snapshot);
    auto const list = editor::ReadEvaluationEpisodes(path, metrics);
    if (!list.hasFlags || list.completeFlags || list.assessed != 5 || list.failed != 3 || list.rows.size() != 3
        || list.rows[0].reason != "landed = no" || list.rows[1].reason != "crash = yes"
        || list.rows[2].index != 2 || list.rows[2].reason != "landed = no, crash = yes"
        || list.digest != artifacts::Sha256OfFile(path)) throw std::runtime_error("incorrect missed conditions");
    auto refused = [&](std::vector<schema::EpisodeMetric> const& taskMetrics) {
        try { editor::ReadEvaluationEpisodes(path, taskMetrics); }
        catch (std::runtime_error const&) { return true; }
        return false;
    };
    if (!refused({metrics[1], metrics[0]})) throw std::runtime_error("a changed metric order produced false failures");
    auto missing = snapshot;
    for (auto& episode : missing["episodes"]) episode["metrics"][0] = nullptr;
    missing["gates"][0]["value"] = nullptr;
    missing["aggregates"]["landed.rate"] = nullptr;
    files.Write("episodes", missing);
    if (editor::ReadEvaluationEpisodes(path, metrics).failed != 2)
        throw std::runtime_error("a missing metric cannot mark a failure");
    missing["aggregates"]["landed.rate"] = 0;
    files.Write("episodes", missing);
    if (!refused(metrics)) throw std::runtime_error("a missing rate cannot be interpreted as zero");
    snapshot["gates"][0]["metric"] = "success_rate";
    snapshot["gates"][1]["metric"] = "mean_return";
    files.Write("episodes", snapshot);
    auto const scores = editor::ReadEvaluationEpisodes(path, metrics);
    if (scores.hasFlags || scores.failed != 0 || scores.rows.size() != 6 || scores.rows[0].index != 1
        || scores.rows[1].index != 4) throw std::runtime_error("only task flags can mark a failure, retain replay order on ties");
}
} // namespace

int main()
{
    Reports files;
    EpisodeList(files);
    ppokit::runtime::RunLog log;
    log.header.channels = {{"score", "Score", 1.0}};
    log.updates.resize(1);
    log.updates.back().update = 30;
    auto const original = Json::parse(R"({
        "suite":"holdout","policy_role":"LATEST","context_source":"checkpoint","update":30,"reward_weights":[1],"task_contract":"",
        "effective_environment_state":"","environment_scope":"seed",
        "seeds":[4,8],"episodes_per_seed":1,
        "episodes":[{"seed":4,"return":1,"length":4,"terminated":true,"metrics":[1]},
                    {"seed":8,"return":3,"length":8,"terminated":false,"metrics":[0]}],
        "metrics":{"mean_return":2,"success_rate":0.5,"truncation_rate":0.5,"mean_length":6},
        "aggregates":{"win.rate":0.5}
    })");
    Json valid = original;
    valid["evaluation_suite_sha256"] = std::string(64, 'a');
    valid["policy_sha256"] = std::string(64, 'b');
    files.Write("A", valid);
    int failures = 0;
    auto check = [&](bool expected, char const* name, std::string const& suite = "holdout") {
        std::vector<std::string> observations;
        auto const reason = ppokit::editor::CheckEvaluations(files.root / "A", files.root / "B", suite,
            log, log, observations);
        if (reason.empty() != expected || observations.empty() == expected)
        {
            std::cerr << name << " unexpected result " << reason << '\n';
            ++failures;
        }
    };
    check(false, "missing");
    files.Write("B", valid);
    check(true, "same");
    check(false, "unsafe", "../holdout");
    auto otherSeeds = valid;
    otherSeeds["seeds"][1] = 9;
    otherSeeds["episodes"][1]["seed"] = 9;
    files.Write("B", otherSeeds);
    check(false, "different valid seed schedules");
    auto noisy = valid;
    noisy["episodes"][1]["return"] = 4;
    noisy["metrics"]["mean_return"] = 2.5;
    noisy["policy_sha256"] = std::string(64, 'c');
    files.Write("B", noisy);
    check(true, "different observations on same schedule");
    auto paired = [&](Json const& a, Json const& b, std::string const& expected) {
        files.Write("A", a);
        files.Write("B", b);
        std::vector<std::string> lines;
        auto const reason = ppokit::editor::CheckEvaluations(files.root / "A", files.root / "B", "holdout", log, log, lines);
        if (!reason.empty() || lines.size() < 2 || lines[1].find(expected) == std::string::npos)
        {
            std::cerr << "expected '" << expected << "', got " << reason << (lines.size() < 2 ? "" : lines[1]) << '\n';
            ++failures;
        }
        files.Write("A", valid);
    };
    paired(valid, valid, "B higher on 0 of 2 evaluation seeds, A higher on 0, equal on 2. Median difference B - A 0.");
    paired(valid, noisy, "B higher on 1 of 2 evaluation seeds, A higher on 0, equal on 1. Median difference B - A 0.5.");
    // Three seeds, `repeats` episodes each, in campaign order.
    auto repeated = [&](std::size_t repeats, std::vector<double> const& returns) {
        auto report = valid;
        report["seeds"] = {4, 8, 2};
        report["episodes_per_seed"] = repeats;
        report["episodes"] = Json::array();
        double total = 0;
        for (std::size_t i = 0; i < returns.size(); ++i)
        {
            report["episodes"].push_back({{"seed", report["seeds"][i / repeats]}, {"return", returns[i]}, {"length", 4},
                {"terminated", true}, {"metrics", {1}}});
            total += returns[i];
        }
        report["metrics"] = {{"mean_return", total / static_cast<double>(returns.size())}, {"success_rate", 1.0},
            {"truncation_rate", 0.0}, {"mean_length", 4.0}};
        return report;
    };
    // Seed means 1, 3, 5 become 9, 2, 6: differences 8, -1, 1.
    paired(repeated(2, {0, 2, 3, 3, 1, 9}), repeated(2, {9, 9, 0, 4, 6, 6}),
        "B higher on 2 of 3 evaluation seeds, A higher on 1, equal on 0. Median difference B - A 1.");
    // The same episodes in another order are equal, whatever the rounding.
    paired(repeated(3, {.1, .2, .3, 1, 1, -1, 0, 0, 1}), repeated(3, {.3, .2, .1, -1, 1, 1, 1, 0, 0}),
        "B higher on 0 of 3 evaluation seeds, A higher on 0, equal on 3. Median difference B - A 0.");
    paired(repeated(3, {.1, .2, -.3, 0, 0, 1, 0, 0, 1}), repeated(3, {.1, -.3, .2, 0, 0, 1, 0, 0, 1}),
        "equal on 3. Median difference B - A 0.");
    paired(repeated(2, {-1e308, 0, 1e308, 1e308, 0, 0}), repeated(2, {-1e308, 0, 1, 1, 0, 0}), "out of range");
    auto change = [&](char const* path, Json value) {
        auto other = valid;
        other[Json::json_pointer(path)] = value;
        files.Write("B", other);
        check(false, path);
    };
    change("/policy_role", "CUSTOM");
    change("/context_source", "project defaults");
    change("/suite", "another");
    change("/evaluation_suite_sha256", std::string(64, 'c'));
    change("/seeds/1", 4);
    change("/episodes/1/seed", 7);
    change("/episodes_per_seed", 2);
    change("/update", 29);
    change("/update", 30.0);
    change("/reward_weights/0", -1);
    change("/effective_environment_state", "different");
    change("/metrics/mean_return", nullptr);
    change("/episodes/0/return", 1000);
    change("/episodes/1/metrics/0", nullptr);
    change("/episodes/1/metrics", Json::array());
    files.Write("B", original);
    check(false, "legacy without digest");
    files.Write("B", valid);
    log.updates.back().stage = "hard";
    check(false, "unknown evaluation stage");
    return failures == 0 ? 0 : 1;
}
