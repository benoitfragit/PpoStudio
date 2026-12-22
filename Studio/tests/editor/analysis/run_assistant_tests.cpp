#include "ppokit/editor/run_assistant.hpp"
#include "ppokit/editor/run_report.hpp"

#include <iostream>
#include <limits>

using namespace ppokit;

int main()
{
    runtime::RunLog healthy;
    healthy.header.task = "test";
    healthy.header.settings = {{"target_kl", .02}};
    healthy.header.channels = {{"score", "Score", 1}};
    for (unsigned i = 1; i <= 15; ++i)
    {
        runtime::UpdateRecord row;
        row.update = i;
        row.stage = "first";
        row.rewards.episodes = 5;
        row.rewards.steps = 100;
        row.rewards.episodeReturnMean = 10;
        row.rewards.channels.resize(1);
        row.rewards.channels.front().activeShare = .5;
        row.ppo = {{"entropy", 1}, {"approx_kl", .01}, {"clip_fraction", .05}, {"explained_variance", .8},
            {"effective_actor_learning_rate", .001}};
        healthy.updates.push_back(row);
    }
    int failures = 0;
    auto expect = [&](auto const& log, std::string const& hypothesis = "") {
        auto const findings = editor::LearningAssistant(log, editor::RunHealth(log), editor::LearningQuestions(log));
        auto const html = editor::RunReportHtml(log);
        if (hypothesis.empty() ? !findings.empty() || html.find("Undetermined") == std::string::npos
            : findings.size() != 1 || findings.front().find(hypothesis) == std::string::npos
                || findings.front().find("Test:") == std::string::npos
                || html.find(editor::EscapeHtml(findings.front())) == std::string::npos)
        {
            std::cerr << "Expected '" << hypothesis << "', got " << (findings.empty() ? "none" : findings.front()) << '\n';
            ++failures;
        }
    };
    expect(healthy);
    auto drop = healthy;
    for (auto& row : drop.updates)
        if (row.update > 10) row.rewards.episodeReturnMean = 1;
    expect(drop);
    auto log = drop;
    for (auto& row : log.updates)
        if (row.update > 10) row.ppo[3].second = -.5;
    expect(log);
    runtime::BlockProbe block;
    block.block = "<hidden>";
    block.type = "dense tanh";
    block.samples = 100;
    block.hasGradient = true;
    block.gradientNorm = 1;
    block.minimum = -1;
    block.maximum = 1;
    block.deviation = .9;
    block.saturatedShare = .8;
    log.probes.push_back({12, "critic", {block}});
    expect(log, "Critic saturation");
    auto ambiguous = log;
    auto contradictory = log.probes.front();
    contradictory.blocks.front().saturatedShare = 0;
    ambiguous.probes.insert(ambiguous.probes.begin(), contradictory);
    expect(ambiguous);
    ambiguous.probes.front().update = 15;
    expect(ambiguous);
    ambiguous = log;
    ambiguous.probes.front().blocks.push_back(contradictory.blocks.front());
    expect(ambiguous);
    log.probes.back().update = 10;
    expect(log);
    log = drop;
    for (auto& row : log.updates)
        if (row.update > 10) row.ppo[0].second = .001;
    expect(log, "Entropy collapse");
    auto bad = log;
    for (auto& row : bad.updates) row.ppo.emplace_back("action_std_mean", .2422);
    expect(bad);
    bad = log;
    bad.updates[8].update = 8;
    expect(bad);
    bad = log;
    bad.weightChanges.push_back({6,{1},{2}});
    expect(bad);
    bad = log;
    bad.updates[12].ppo.emplace_back("learnable_rows", 0);
    expect(bad);
    bad = log;
    bad.updates[12].ppo.front().second = std::numeric_limits<double>::quiet_NaN();
    expect(bad);
    for (auto& row : log.updates)
        if (row.update > 10) row.rewards.episodeReturnMean = 20;
    expect(log);
    log = drop;
    for (auto& row : log.updates)
        if (row.update > 10)
        {
            row.ppo[1].second = .09;
            row.ppo[2].second = .5;
        }
    expect(log, "Actor learning rate");
    log.header.settings.clear();
    expect(log);
    log = healthy;
    for (auto& row : log.updates)
    {
        row.rewards.episodeReturnMean = 0;
        row.rewards.channels.front().activeShare = 0;
    }
    expect(log, "Sparse reward");
    auto dense = log;
    dense.header.channels.clear();
    for (unsigned i = 0; i < 100; ++i)
    {
        dense.header.channels.push_back({std::to_string(i), "event", 1});
        for (auto& row : dense.updates)
        {
            row.rewards.channels.resize(100);
            auto& channel = row.rewards.channels[i];
            channel.activeShare = .01;
            channel.weightedStepMean = i % 2 ? -.01 : .01;
        }
    }
    expect(dense);
    log.updates[3].rewards.analyzed = false;
    expect(log);
    log = drop;
    for (auto& row : log.updates)
        if (row.update > 10) row.stage = "second";
    expect(log, "Curriculum");
    log.updates[6].stage = "other";
    expect(log);
    return failures != 0;
}
