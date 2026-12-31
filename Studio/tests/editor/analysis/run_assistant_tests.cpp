// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "ppokit/editor/run_assistant.hpp"
#include "ppokit/editor/run_report.hpp"

#include <algorithm>
#include <array>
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
        if (hypothesis.empty() ? !findings.empty() || (html.find("No known problem pattern") == std::string::npos)
                == (html.find("Cannot judge this run yet.") == std::string::npos)
            : findings.size() != 1 || findings.front().find(hypothesis) == std::string::npos
                || findings.front().find("Test:") == std::string::npos
                || html.find(editor::EscapeHtml(findings.front())) == std::string::npos)
        {
            std::cerr << "Expected '" << hypothesis << "', got " << (findings.empty() ? "none" : findings.front()) << '\n';
            ++failures;
        }
    };
    expect(healthy);
    if (editor::AssistantText(healthy, {}, nullptr, "").back().find("No known problem pattern") != 0)
    {
        std::cerr << "A screened run without findings must say so\n";
        ++failures;
    }
    // Nothing found is not the same as nothing screened.
    auto unjudged = [&](auto const& log, std::string const& why) {
        auto const text = editor::AssistantText(log, {}, nullptr, "");
        if (text.size() == 2 && text[1].find("Cannot judge this run yet.") == 0 && text[1].find(why) != std::string::npos) return;
        std::cerr << "Expected 'cannot judge: " << why << "', got " << text.back() << '\n';
        ++failures;
    };
    auto shorter = healthy;
    shorter.updates.resize(5);
    unjudged(shorter, "this run has 5");
    auto unfinished = healthy;
    unfinished.updates.back().rewards.episodes = 0;
    unjudged(unfinished, "No episode ended");
    auto diverged = healthy;
    diverged.updates.back().rewards.episodeReturnMean = std::numeric_limits<double>::quiet_NaN();
    unjudged(diverged, "may have diverged");
    auto reweighted = healthy;
    reweighted.weightChanges.emplace_back();
    reweighted.weightChanges.back().fromUpdate = healthy.updates.back().update;
    unjudged(reweighted, "reward weights changed");
    auto moved = healthy;
    moved.updates.back().stage = "second";
    unjudged(moved, "stage changed");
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
    expect(log, "Learning rate may be too high");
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

    // A plateau: 40 flat updates in one stage, and a suite that failed the same gate at every fifth one.
    runtime::RunLog plateau = healthy;
    for (unsigned i = 16; i <= 40; ++i)
    {
        plateau.updates.push_back(healthy.updates.back());
        plateau.updates.back().update = i;
    }
    for (unsigned i = 5; i <= 40; i += 5)
    {
        runtime::EvaluationRecord campaign;
        campaign.update = i;
        campaign.suite = "validation";
        campaign.gates = {{"stopped.rate", ">=", .92, i % 10 ? .15 : .1, false}};
        plateau.evaluations.push_back(campaign);
    }
    auto metric = [](runtime::RunLog& run, std::string const& name, double value, unsigned from) {
        for (auto& row : run.updates)
        {
            if (row.update < from) continue;
            auto const found = std::find_if(row.ppo.begin(), row.ppo.end(), [&](auto const& it) { return it.first == name; });
            if (found == row.ppo.end()) row.ppo.emplace_back(name, value);
            else found->second = value;
        }
    };
    expect(plateau);

    // The blocked landing run of 2026-12-21: gate stuck at 0.15, critic fine, Gaussian entropy far below its start.
    auto narrow = plateau;
    metric(narrow, "entropy", -2.4, 1);
    metric(narrow, "entropy", -5.7, 20);
    expect(narrow, "Narrow action distribution");
    auto const lead = editor::LearningAssistant(narrow, editor::RunHealth(narrow), editor::LearningQuestions(narrow));
    for (auto const* proof : {"validation failed stopped.rate >= 0.92 at 7 evaluations in a row, updates 10-40", "-2.4 nats over updates 1-5",
             "-5.7 nats over updates 36-40"})
        if (lead.empty() || lead.front().find(proof) == std::string::npos)
        {
            std::cerr << "Missing proof '" << proof << "' in " << (lead.empty() ? "none" : lead.front()) << '\n';
            ++failures;
        }
    // The same curves prove nothing when the run may simply be finished, improving, or no longer evaluated.
    auto other = narrow;
    other.evaluations.clear();
    expect(other);
    other = narrow;
    other.evaluations.back().gates.front() = {"stopped.rate", ">=", .92, .95, true};
    expect(other);
    other = narrow;
    for (auto& campaign : other.evaluations) campaign.gates.front().value = .01 * static_cast<double>(campaign.update);
    expect(other);
    other = narrow;
    for (auto& campaign : other.evaluations)
        campaign.gates.front() = {"crash.rate", "<=", .01, 1 - .02 * static_cast<double>(campaign.update), false};
    expect(other);
    for (auto& campaign : other.evaluations) campaign.gates.front().value = .3;
    expect(other, "Narrow action distribution");
    // Evaluations every 5 updates stopped at 40: current at update 45, not at 46.
    auto extend = [](runtime::RunLog run, unsigned last) {
        while (run.updates.back().update < last)
        {
            run.updates.push_back(run.updates.back());
            ++run.updates.back().update;
        }
        return run;
    };
    expect(extend(narrow, 45), "Narrow action distribution");
    expect(extend(narrow, 46));
    // An extra evaluation at the end of a run does not shorten the interval.
    other = extend(narrow, 48);
    other.evaluations.clear();
    for (unsigned const update : {1U, 9U, 17U, 25U, 33U, 41U, 42U})
    {
        other.evaluations.push_back(narrow.evaluations.front());
        other.evaluations.back().update = update;
    }
    expect(other, "Narrow action distribution");
    auto gates = [&](std::array<double, 8> const& values) {
        auto run = narrow;
        for (std::size_t i = 0; i < values.size(); ++i) run.evaluations[i].gates.front().value = values[i];
        return run;
    };
    // The window holds the last seven values: three, one left out, three.
    expect(gates({0, .4, .6, .5, 0, .5, .7, .6}), "Narrow action distribution"); // within the noise
    expect(gates({0, .5, .5, .5, 0, .51, .51, .51}), "Narrow action distribution"); // 5% of the distance
    expect(gates({0, .5, .5, .5, 0, .55, .55, .55}));                              // steady gain
    expect(gates({0, 0, 0, 0, 0, 0, .3, .6}));                                    // breaking through
    expect(gates({0, 0, 0, 0, 0, 0, 0, .9}));
    expect(gates({0, .9, .9, .9, .9, .2, .2, .2}));                                // a fall is no plateau
    expect(gates({0, .9, .9, .9, .9, .9, .9, 0}));
    expect(gates({0, .9, .9, .9, .9, .9, .3, 0}));
    expect(gates({0, .8, .85, .9, .85, .8, .85, .91}), "Narrow action distribution"); // noise near the threshold
    // Two gates of one name leave the evidence ambiguous.
    other = narrow;
    other.evaluations[5].gates.push_back(other.evaluations[5].gates.front());
    expect(other);
    other = narrow;
    other.evaluations[4].update = 20;
    expect(other);
    other = narrow;
    other.evaluations[5].gates.front().threshold = .5;
    expect(other);
    other = narrow;
    other.evaluations[5].gates.front().value = std::numeric_limits<double>::quiet_NaN();
    expect(other);
    other = narrow;
    for (auto& row : other.updates)
        if (row.update < 20) row.stage = "earlier";
    expect(other);
    other = narrow;
    other.weightChanges.push_back({20, {2}, {1}});
    other.header.channels.front().weight = 2;
    expect(other);
    other = narrow;
    for (auto& row : other.updates) row.rewards.episodeReturnMean = static_cast<double>(row.update);
    expect(other);
    // Returns that only vary do not hide the plateau, whichever side the last updates fall on.
    for (double const shift : {-.8, .8})
    {
        for (auto& row : other.updates)
            row.rewards.episodeReturnMean = (row.update % 2 ? 2 : 10) + (row.update > 35 ? shift : 0);
        expect(other, "Narrow action distribution");
    }

    // Rehearsals: "wide" is being learned and stuck, "narrow" comes back for `block` updates out of three blocks (two when
    // block is 1). Each stage has its own returns: only those of the stage being learned compare.
    auto rehearsed = [&](unsigned last, unsigned block) {
        auto run = narrow;
        run.updates.clear();
        run.evaluations.clear();
        for (unsigned i = 1; i <= last; ++i)
        {
            auto row = narrow.updates[i <= 5 ? i - 1 : 39];
            row.update = i;
            bool const comesBack = i > 10 && ((i - 11) / block + 1) % (block == 1 ? 2 : 3) == 0;
            row.stage = i <= 10 || comesBack ? "narrow" : "wide";
            row.rewards.episodeReturnMean = row.stage == "wide" ? 2 : 50;
            run.updates.push_back(row);
            if (i % 5) continue;
            run.evaluations.push_back(narrow.evaluations.front());
            run.evaluations.back().update = i;
        }
        return run;
    };
    auto const screened = [](runtime::RunLog const& run) {
        return editor::AssistantText(run, editor::LearningAssistant(run, editor::RunHealth(run), editor::LearningQuestions(run)),
            nullptr, "");
    };
    for (unsigned const block : {1U, 5U})
        for (unsigned last = 80; last < 110; ++last) expect(rehearsed(last, block), "Narrow action distribution");
    auto const quoted = editor::LearningAssistant(rehearsed(80, 1), editor::RunHealth(rehearsed(80, 1)), {});
    if (quoted.empty() || quoted.front().find("Mean update return at stage 'wide' 51-59 = 2, 71-79 = 2.") == std::string::npos)
    {
        std::cerr << "The updates of the stage being learned are the ones quoted: " << (quoted.empty() ? "none" : quoted.front()) << '\n';
        ++failures;
    }
    // Its returns fall while the rehearsed stage pays the same: seen, though half of the updates say nothing.
    other = rehearsed(80, 1);
    other.evaluations.clear();
    for (auto& row : other.updates)
        if (row.stage == "wide" && row.update > 70) row.rewards.episodeReturnMean = 1;
    metric(other, "approx_kl", .09, 1);
    metric(other, "clip_fraction", .5, 1);
    expect(other, "Learning rate may be too high");
    // Its policy stops exploring: the lead of a run without rehearsals, though the rehearsed stage still explores.
    other = rehearsed(80, 1);
    other.evaluations.clear();
    metric(other, "entropy", 1, 1);
    for (auto& row : other.updates)
        if (row.stage == "wide" && row.update > 70) row.ppo[0].second = .001;
    expect(other);
    for (auto& row : other.updates)
        if (row.stage == "wide" && row.update > 70) row.rewards.episodeReturnMean = 1;
    expect(other, "Entropy collapse");
    // Without a lead it was screened all the same, and says on what.
    other = rehearsed(80, 1);
    other.evaluations.clear();
    if (screened(other)[1].find("No known problem pattern in the last 15 updates of stage 'wide'.") != 0)
    {
        std::cerr << "A run with rehearsals is screened: " << screened(other)[1] << '\n';
        ++failures;
    }
    // Too few updates of that stage: the missing ones are counted, and training longer brings them.
    if (screened(rehearsed(30, 1))[1] != "Cannot judge this run yet. It needs 15 updates of stage 'wide' and this run has 10: train longer.")
    {
        std::cerr << "The updates of the stage being learned are counted: " << screened(rehearsed(30, 1))[1] << '\n';
        ++failures;
    }
    // The first time a stage comes back it may as well be a new one: nothing is said that rehearsals make false.
    other = rehearsed(11, 1);
    for (unsigned i = 12; i <= 24; ++i)
    {
        other.updates.push_back(other.updates[10]);
        other.updates.back().update = i;
    }
    other.updates.back().stage = "narrow";
    if (screened(other)[1] != "Cannot judge this run yet. The curriculum stage changed during the last 15 updates: train longer.")
    {
        std::cerr << "A stage that changed: " << screened(other)[1] << '\n';
        ++failures;
    }

    // Teams journal the deviation itself; it decides, whatever the entropy.
    other = narrow;
    metric(other, "action_std_mean", .3, 1);
    expect(other);
    metric(other, "action_std_mean", .16, 30);
    expect(other);
    metric(other, "action_std_mean", .1, 30);
    expect(other, "Narrow action distribution");
    // Less than one nat lower, or a positive entropy that fell, proves nothing.
    other = narrow;
    metric(other, "entropy", -3.3, 20);
    expect(other);
    other = plateau;
    metric(other, "entropy", 3, 1);
    metric(other, "entropy", 1, 20);
    expect(other);
    // Categories: the collapse is older than the 15 updates.
    other = plateau;
    metric(other, "entropy", .002, 20);
    expect(other, "Narrow action distribution");
    metric(other, "entropy", 0, 1);
    expect(other);

    other = plateau;
    metric(other, "explained_variance", -.02, 1);
    expect(other, "Critic explains nothing");
    metric(other, "explained_variance", 0, 1);
    expect(other);
    metric(other, "explained_variance", .02, 1);
    expect(other);
    metric(other, "explained_variance", -.02, 27);
    expect(other);

    other = plateau;
    metric(other, "approx_kl", .0002, 1);
    metric(other, "clip_fraction", 0, 1);
    expect(other, "Actor updates may be too small");
    metric(other, "effective_actor_learning_rate", 0, 1);
    expect(other);
    metric(other, "effective_actor_learning_rate", .001, 1);
    metric(other, "clip_fraction", .02, 1);
    expect(other);
    metric(other, "clip_fraction", 0, 1);
    metric(other, "approx_kl", .002, 1);
    expect(other);
    other = plateau;
    metric(other, "approx_kl", .09, 1);
    metric(other, "clip_fraction", .5, 1);
    expect(other, "Learning rate may be too high");

    // A time penalty at every step does not hide that the other channels never pay.
    other = plateau;
    other.header.channels.push_back({"time", "Time", 1});
    for (auto& row : other.updates)
    {
        row.rewards.episodeReturnMean = -1;
        row.rewards.channels.front().activeShare = .005;
        row.rewards.channels.push_back({});
        row.rewards.channels.back().activeShare = 1;
        row.rewards.channels.back().stepMinimum = row.rewards.channels.back().stepMaximum = -.01;
    }
    expect(other, "Apart from the constant penalty time, weighted channels together active on at most 1%");
    auto finished = other;
    finished.evaluations.clear();
    expect(finished);
    other.updates.back().rewards.channels.back().stepMaximum = .01;
    expect(other);
    // A reward for every step survived is feedback, and so is a penalty nothing else completes.
    for (double const amount : {1., -1.})
    {
        other = plateau;
        for (auto& row : other.updates)
        {
            row.rewards.channels.front().activeShare = 1;
            row.rewards.channels.front().stepMinimum = row.rewards.channels.front().stepMaximum = amount;
        }
        expect(other);
    }
    return failures != 0;
}
