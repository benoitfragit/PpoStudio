// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/** @brief `ppokit-run rewards --probe` on a game that refuses to be played wrongly (strict_game_environment.cpp). */
#include "ppokit/editor/process.hpp"
#include "ppokit/editor/reward_estimate.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using namespace ppokit;

namespace {

int failures = 0;

void Check(bool condition, std::string const& what)
{
    if (condition) return;
    std::cerr << "FAILED: " << what << '\n';
    ++failures;
}

/** @brief The lines `ppokit-run rewards --probe` prints. */
std::vector<std::string> Probe(fs::path const& project)
{
    editor::Process process;
    process.Start(PPOKIT_RUN, {"rewards", "--project", project.u8string(), "--probe"}, fs::current_path());
    auto const end = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    std::vector<std::string> lines;
    bool running = true;
    while (running && std::chrono::steady_clock::now() < end)
    {
        running = process.Running();
        for (std::string& line : process.TakeLines()) lines.push_back(std::move(line));
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return lines;
}

} // namespace

int main()
{
    fs::path const project = fs::temp_directory_path() / fs::u8path("ppokit_reward_probe_tests \xC3\xA9");
    fs::remove_all(project);
    fs::create_directories(project);
    fs::copy_file(PPOKIT_STRICT_GAME_TASK, project / "task.json");
    fs::copy_file(PPOKIT_STRICT_GAME_ENVIRONMENT, project / fs::path(PPOKIT_STRICT_GAME_ENVIRONMENT).filename());
    std::ofstream(project / "project.json") << R"({"schema": "ppokit.project/1", "name": "strict_game",
        "libraries": {"environment": "strict_game_environment", "network": "none"}, "externalCurriculum": "curriculum.json"})";
    std::ofstream(project / "curriculum.json") << R"({"schema": "ppokit.curriculum/1", "id": "strict", "stages": [
        {"name": "first", "payload": {}, "promotion": {"source": "updates", "updates": 1}},
        {"name": "second", "payload": {}, "promotion": {"source": "updates", "updates": 1}}]})";

    std::vector<std::string> const lines = Probe(project);
    std::optional<editor::RewardProbe> const probe = editor::FindRewardProbe(lines);
    Check(probe.has_value(), "the game is played by its rules, and found behind the dots it prints: "
        + (lines.empty() ? std::string("no line") : lines.back().substr(0, 300)));
    if (probe && probe->channels.size() == 6)
    {
        Check(probe->episodes > 100 && probe->longestEpisode == 40 && probe->reachedTimeLimit, "the time limit is seen");
        auto const estimate = [&](std::size_t channel) { return editor::EstimateReward(probe->channels[channel], 1.0, 1.0, 40); };
        // The rows of the absent agent hold 1000: none of them counts. The first agent ends on -10 or, one episode in
        // two, on -0.5; the second always on -5, when it is lost.
        Check(std::abs(estimate(0).sum - (39 * -0.5 + (-10.0 - 0.5 - 2 * 5.0) / 4.0)) < 0.05,
            "a cost at each step and one at the end, without its weight of 3: " + std::to_string(estimate(0).sum));
        Check(estimate(1).timing == editor::RewardTiming::AtTheEnd && estimate(1).sum == -1.0,
            "an agent lost before the others ends its own episode");
        Check(estimate(2).timing == editor::RewardTiming::AtTheEnd && estimate(2).sum == 2.0, "a win ends the episode");
        Check(std::abs(static_cast<double>(probe->channels[2].episodes) / static_cast<double>(probe->episodes) - 0.5) < 0.01,
            "and comes in one episode of two");
        Check(estimate(3).timing == editor::RewardTiming::NeverSeen, "a reward never given is not invented");
        Check(probe->channels[4].notFinite == probe->channels[4].steps && probe->channels[4].given == 0,
            "a value that is no number is counted apart");
        Check(estimate(5).timing == editor::RewardTiming::Sometimes && probe->channels[5].mostTimes == 2
                && probe->channels[5].givenAtTheEnd == 0, "an agent that comes back has not ended its episode");
    }
    Check(probe && probe->channels.size() == 6, "every reward is measured");
    std::size_t entries = 0;
    for (auto const& entry : fs::directory_iterator(project)) { (void)entry; ++entries; }
    Check(entries == 4, "nothing is written in the project");
    fs::remove(project / "task.json");
    Check(!editor::FindRewardProbe(Probe(project)), "without a task there is no measure");
    fs::remove_all(project);
    return failures == 0 ? 0 : 1;
}
