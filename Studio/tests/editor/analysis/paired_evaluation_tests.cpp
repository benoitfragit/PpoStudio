#include "ppokit/editor/paired_evaluation.hpp"

#include <nlohmann/json.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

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
} // namespace

int main()
{
    Reports files;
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
