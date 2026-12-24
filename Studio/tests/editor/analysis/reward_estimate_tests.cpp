// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/** @brief The estimate of a reward over one episode, against sums written out step by step. */
#include "ppokit/editor/reward_estimate.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace ppokit::editor;

namespace {

int failures = 0;

void Check(bool condition, std::string const& what)
{
    if (condition) return;
    std::cerr << "FAILED: " << what << '\n';
    ++failures;
}

bool Near(double left, double right) { return std::abs(left - right) < 1e-9; }

RewardSample Sample(char const* name, std::size_t steps, std::size_t ends, std::size_t given, std::size_t givenAtTheEnd,
    std::size_t mostTimes, double points, double pointsAtTheEnd, double least, double most)
{
    RewardSample sample;
    sample.name = name;
    sample.steps = steps;
    sample.endSteps = ends;
    sample.given = given;
    sample.givenAtTheEnd = givenAtTheEnd;
    sample.mostTimes = mostTimes;
    sample.points = points;
    sample.pointsAtTheEnd = pointsAtTheEnd;
    sample.least = least;
    sample.most = most;
    return sample;
}

} // namespace

int main()
{
    constexpr std::size_t Steps = 100;
    constexpr double Gamma = 0.99;
    double everyStep = 0.0;
    double lastStep = 1.0;
    for (std::size_t step = 0; step < Steps; ++step)
    {
        everyStep += -0.005 * std::pow(Gamma, static_cast<double>(step));
        if (step != 0) lastStep *= Gamma;
    }

    RewardSample const time = Sample("Time", 1000, 10, 1000, 10, 100, -5.0, -0.05, -0.005, -0.005);
    RewardEstimate estimate = EstimateReward(time, 1.0, Gamma, Steps);
    Check(estimate.timing == RewardTiming::EveryStep, "a cost at each step is seen as such");
    Check(Near(estimate.sum, -0.5) && Near(estimate.fromStart, everyStep), "a cost at each step");
    Check(Near(EstimateReward(time, 2.0, Gamma, Steps).fromStart, 2.0 * everyStep), "the weight multiplies");
    Check(Near(EstimateReward(time, 1.0, 1.0, Steps).fromStart, -0.5), "gamma 1 forgets nothing");
    Check(Near(EstimateReward(time, 1.0, 0.0, Steps).fromStart, -0.005), "gamma 0 sees one step");

    RewardSample const star = Sample("Star", 1000, 10, 4, 4, 1, 4.0, 4.0, 1.0, 1.0);
    estimate = EstimateReward(star, 1.0, Gamma, Steps);
    Check(estimate.timing == RewardTiming::AtTheEnd, "a prize that ends the episode");
    Check(Near(estimate.sum, 1.0) && Near(estimate.fromStart, lastStep), "a prize counts at the last step");
    Check(Near(EstimateReward(star, 1.0, Gamma, 1).fromStart, 1.0), "an episode of one step");

    RewardSample const hit = Sample("Hit", 1010, 10, 20, 0, 3, 20.0, 0.0, 1.0, 1.0);
    estimate = EstimateReward(hit, 1.0, 1.0, Steps);
    Check(estimate.timing == RewardTiming::Sometimes && Near(estimate.sum, 99 * 0.02) && Near(estimate.each, 1.0),
        "a reward given now and then keeps its frequency");

    Check(EstimateReward(Sample("Never", 1000, 10, 0, 0, 0, 0.0, 0.0, 0.0, 0.0), 1.0, Gamma, Steps).timing == RewardTiming::NeverSeen,
        "a reward never given has no estimate");

    // -0.001 at each step and -10 when the ship crashes, in one channel: never more than one crash per episode.
    RewardSample const mixed = Sample("Cost", 1000, 10, 1000, 10, 100, -101.0, -100.01, -10.001, -0.001);
    Check(Near(EstimateReward(mixed, 1.0, 1.0, 200).sum, -10.001 - 199 * 0.001), "a crash among costs counts once");
    // An agent of a team is lost once, before the end or at the end: at most one loss per episode.
    RewardSample const lost = Sample("Lost", 1000, 10, 20, 5, 1, -20.0, -5.0, -1.0, -1.0);
    estimate = EstimateReward(lost, 1.0, Gamma, Steps);
    Check(estimate.timing == RewardTiming::Once && Near(estimate.sum, -1.0) && Near(estimate.fromStart, -lastStep),
        "what happens once counts once");

    RewardProbe const probe{{time, star}, 12, 100, true};
    RewardProbe const read = ParseRewardProbe(RewardProbeJson(probe));
    Check(read.channels.size() == 2 && read.channels[1].name == "Star" && read.channels[1].givenAtTheEnd == 4
            && read.channels[0].points == -5.0 && read.episodes == 12 && read.longestEpisode == 100 && read.reachedTimeLimit,
        "the probe survives its JSON");
    bool refused = false;
    try { (void)ParseRewardProbe("{}"); }
    catch (std::runtime_error const&) { refused = true; }
    Check(refused, "another JSON is refused");
    Check(EstimateReward(time, -2.0, Gamma, Steps).least == 0.01, "a negative weight turns the range over");
    Check(FindRewardProbe({"the game says hello", "loading... " + RewardProbeJson(probe), "bye"}).has_value(),
        "the probe is found among the lines of a game that prints");
    Check(!FindRewardProbe({"ppokit-run: the project is not built"}) && !FindRewardProbe({}), "no probe in an error");

    namespace fs = std::filesystem;
    ppokit::schema::Project project;
    project.root = fs::temp_directory_path() / "ppokit_reward_estimate_tests";
    fs::remove_all(project.root);
    Check(!SavedLongestEpisode(project), "nothing is kept at first");
    SaveLongestEpisode(project, 400);
    Check(SavedLongestEpisode(project) == std::size_t{400}, "the typed length is kept");
    fs::path const kept = project.Checkpoints() / "reward_estimate.json";
    for (char const* broken : {"", "[]", R"({"longest_episode": -4})", R"({"longest_episode": 0})", R"({"longest_episode": "x"})"})
    {
        std::ofstream(kept) << broken;
        Check(!SavedLongestEpisode(project), std::string("a file that does not read is as good as absent: ") + broken);
    }
    SaveLongestEpisode(project, std::nullopt);
    Check(!fs::exists(kept), "and forgotten");
    fs::remove_all(project.root);
    return failures == 0 ? 0 : 1;
}
