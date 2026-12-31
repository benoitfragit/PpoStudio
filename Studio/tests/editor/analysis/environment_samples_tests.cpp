// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief What the check of an environment says of the observations it saw.
 */
#include "ppokit/editor/environment_samples.hpp"

#include <algorithm>
#include <iostream>
#include <string>

using namespace ppokit;

namespace {

int failures = 0;

void Check(bool condition, std::string const& what)
{
    if (condition) return;
    std::cerr << "FAILED: " << what << '\n';
    ++failures;
}

constexpr char Task[] = R"({
    "schema": "ppokit.task/1", "name": "convoy", "agents": { "min": 1, "max": 1 },
    "observation": {
        "own": { "fields": ["speed", "gear"] },
        "trucks": { "set": { "capacity": 2, "fields": ["distance", "kind", "present"], "mask": "present" } }
    },
    "actions": { "drive": { "head": "gaussian", "names": ["throttle"], "bounds": [-1, 1], "map": "clip" } },
    "rewards": { "Arrival": { "label": "The convoy arrives", "weight": 1.0 } }
})";

} // namespace

int main()
{
    schema::TaskSchema const task = schema::ParseTaskSchema(Task, "task.json");
    editor::EnvironmentSamples samples(task);
    editor::RewardProbe probe;
    probe.episodes = 4;
    for (std::size_t episode = 0; episode < probe.episodes; ++episode)
    {
        samples.BeginEpisode(episode);
        for (std::size_t step = 0; step < 3; ++step)
        {
            float const moving = static_cast<float>(step);
            editor::PlayRows rows(task, 0);
            rows.available[0] = 1;
            // The first truck is there in every game, the second in none. The gear is stuck.
            rows.observation = {moving, 1.F, moving, 1.F, 1.F, 0.F, 0.F, 0.F};
            samples.Observe(rows, nullptr);
        }
        samples.FinishEpisode();
    }
    auto const report = samples.Result(probe);
    auto const neverChanged = [&report](std::string const& signal) {
        return std::any_of(report.findings.begin(), report.findings.end(), [&signal](editor::EnvironmentFinding const& finding) {
            return finding.signal == signal && finding.advice.rfind("Never changed.", 0) == 0;
        });
    };
    Check(!neverChanged("trucks[0].present"), "a member of a set that is always there is no fault of the game");
    Check(neverChanged("trucks[1].present"), "one that is never there may be a slot that the game forgets to fill");
    Check(neverChanged("gear") && neverChanged("trucks[0].kind"), "any other value that never changes is still said");
    Check(!neverChanged("speed") && !neverChanged("trucks[0].distance"), "a value that changes is not");

    if (failures != 0) std::cerr << failures << " check(s) failed\n";
    return failures == 0 ? 0 : 1;
}
