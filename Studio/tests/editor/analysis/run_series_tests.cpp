// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/run_series_tests.cpp
 * @brief Dashboard curves from a journal (gaps for missing values), the journal followed as it grows, and
 *        the help texts.
 */
#include "ppokit/core/dqn_settings.hpp"
#include "ppokit/editor/ppo_help.hpp"
#include "ppokit/editor/run_health.hpp"
#include "ppokit/editor/run_log_follower.hpp"
#include "ppokit/editor/run_series.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <ios>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace ppokit;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

runtime::RunLog MakeLog()
{
    runtime::RunLog log;
    log.header.task = "corridor";
    log.header.channels = {{"progress", "Progress", 1.0}, {"time", "Time penalty", 0.1}};
    for (std::uint64_t update = 1; update <= 3; ++update)
    {
        runtime::UpdateRecord record;
        record.update = update;
        record.rewards.steps = 10;
        record.rewards.episodes = update == 2 ? 0 : 2; // no episode ended during update 2
        record.rewards.episodeReturnMean = static_cast<double>(update);
        record.rewards.channels = {{1.0, 1.0, 5.0, 10.0 * static_cast<double>(update)},
            {-1.0, -0.1, -1.0, -static_cast<double>(update)}};
        record.ppo = {{"policy_loss", -0.1 * static_cast<double>(update)}};
        if (update == 3)
        {
            record.ppo.emplace_back("approx_kl", 0.01);
        }
        log.updates.push_back(record);
    }
    return log;
}

void Series()
{
    runtime::RunLog const log = MakeLog();
    auto const cumulative = editor::RewardSeries(log, editor::RewardView::Cumulative);
    Check(cumulative.size() == 2 && cumulative[0].label == "Progress" && cumulative[0].values[2] == 30.0
            && cumulative[0].updates[2] == 3.0,
        "series: one cumulative curve per channel");
    auto const episodes = editor::RewardSeries(log, editor::RewardView::EpisodeMean);
    Check(episodes[1].values[0] == -1.0 && std::isnan(episodes[1].values[1]),
        "series: no completed episode leaves a gap, not a zero");
    Check(editor::RewardSeries(log, editor::RewardView::StepMean)[1].values[0] == -1.0
            && editor::RewardSeries(log, editor::RewardView::WeightedStepMean)[1].values[0] == -0.1,
        "series: raw and weighted step means");
    auto const returns = editor::ReturnSeries(log);
    Check(returns.values[0] == 1.0 && std::isnan(returns.values[1]), "series: episode return with gaps");
    auto const names = editor::MetricNames(log);
    Check(names.size() == 2 && names[0] == "policy_loss" && names[1] == "approx_kl", "series: metrics in seen order");
    auto const kl = editor::MetricSeries(log, "approx_kl");
    Check(std::isnan(kl.values[0]) && kl.values[2] == 0.01 && kl.label == "Approximate KL",
        "series: a metric missing in early updates is a gap; its label comes from the help");
}

/** @brief Every value of some curves, NaN included. */
std::string Text(std::vector<editor::Series> const& curves)
{
    std::ostringstream text;
    text << std::hexfloat;
    for (editor::Series const& curve : curves)
    {
        text << curve.name << '|' << curve.label;
        for (double const update : curve.updates) text << ' ' << update;
        for (double const value : curve.values) text << ' ' << value;
        text << '\n';
    }
    return text.str();
}

/** @brief Every value of a journal, NaN included. */
std::string Text(runtime::RunLog const& log)
{
    std::ostringstream text;
    text << std::hexfloat << log.header.task;
    auto const named = [&text](runtime::NamedValues const& values) {
        for (auto const& [name, value] : values) text << ' ' << name << '=' << value;
        text << ';';
    };
    auto const gates = [&text](std::vector<runtime::EvaluationGate> const& conditions) {
        for (runtime::EvaluationGate const& gate : conditions)
            text << ' ' << gate.metric << gate.comparison << gate.threshold << ' ' << gate.value << gate.passed;
        text << ';';
    };
    for (runtime::RunChannel const& channel : log.header.channels) text << ' ' << channel.name << channel.label << channel.weight;
    named(log.header.settings);
    for (runtime::UpdateRecord const& update : log.updates)
    {
        text << "\nupdate " << update.update << ' ' << update.elapsedSeconds << ' ' << update.stage << ' ' << update.rewards.steps << ' '
             << update.rewards.episodes << ' ' << update.rewards.episodeReturnMean << ' ' << update.rewards.analyzed;
        named(update.ppo);
        named(update.timing);
        for (runtime::ChannelSummary const& channel : update.rewards.channels)
            text << ' ' << channel.stepMean << ' ' << channel.weightedStepMean << ' ' << channel.episodeMean << ' ' << channel.cumulative
                 << ' ' << channel.stepVariance << ' ' << channel.stepMinimum << ' ' << channel.stepMaximum << ' ' << channel.activeShare
                 << ' ' << channel.absoluteStepMean << ' ' << channel.discountedEpisodeMean << ' ' << channel.returnCorrelation << ' '
                 << channel.nonFinite;
    }
    for (runtime::WeightChange const& change : log.weightChanges)
    {
        text << "\nweights " << change.fromUpdate;
        for (double const weight : change.previous) text << ' ' << weight;
        for (double const weight : change.weights) text << ' ' << weight;
    }
    for (runtime::ProbeRecord const& record : log.probes)
    {
        text << "\nprobes " << record.update << record.network;
        for (runtime::BlockProbe const& block : record.blocks)
            text << ' ' << block.block << block.type << block.samples << ' ' << block.mean << ' ' << block.deviation << ' ' << block.minimum
                 << ' ' << block.maximum << ' ' << block.deadShare << ' ' << block.saturatedShare << ' ' << block.hasGradient << ' '
                 << block.gradientNorm;
    }
    for (runtime::EvaluationRecord const& record : log.evaluations)
    {
        text << "\nevaluation " << record.update << record.suite << record.episodes << record.passed << record.promoted << record.goalReached;
        named(record.metrics);
        gates(record.gates);
        gates(record.goal);
    }
    return text.str();
}

/** @brief The curves of the statistics extended update by update are those built from the whole journal. */
void ExtendedSeries()
{
    runtime::RunLog const log = MakeLog();
    runtime::RunLog grown = log;
    grown.updates.clear();
    std::vector<editor::Series> extended;
    editor::ExtendMetricSeries(grown, extended);
    Check(extended.empty(), "extended series: none before the first update");
    // The last updates leave a statistic out, change the order and bring a new one.
    std::vector<runtime::UpdateRecord> updates = log.updates;
    for (std::uint64_t update = 4; update <= 6; ++update)
    {
        runtime::UpdateRecord record = log.updates.back();
        record.update = update;
        if (update == 4) record.ppo.clear();
        if (update == 5) record.ppo = {{"approx_kl", 0.02}, {"entropy", std::numeric_limits<double>::quiet_NaN()}, {"policy_loss", 1.0}};
        updates.push_back(record);
    }
    for (runtime::UpdateRecord const& update : updates)
    {
        grown.updates.push_back(update);
        editor::ExtendMetricSeries(grown, extended);
        std::vector<editor::Series> whole;
        for (std::string const& name : editor::MetricNames(grown)) whole.push_back(editor::MetricSeries(grown, name));
        Check(Text(extended) == Text(whole), "extended series: as from the whole journal at update " + std::to_string(update.update));
    }
}

/** @brief A journal with every kind of event, as a run writes it, up to update `updates`. */
std::string JournalText(std::filesystem::path const& path, std::uint64_t updates, double shift)
{
    runtime::RunHeader header;
    header.task = "followed";
    header.channels = {{"path", "Path", 1.0}, {"time", "Time", 0.1}};
    header.settings = {{"gamma", 0.99}};
    runtime::RunLogWriter writer(path, header);
    for (std::uint64_t update = 1; update <= updates; ++update)
    {
        runtime::UpdateRecord record;
        record.update = update;
        record.elapsedSeconds = static_cast<double>(update) / 3.0 + shift;
        record.rewards.steps = 10;
        record.rewards.episodes = update % 3;
        record.rewards.episodeReturnMean = update % 3 == 0 ? std::numeric_limits<double>::quiet_NaN() : shift + 0.1 * static_cast<double>(update);
        record.rewards.channels = {{1.0, 1.0 / 7.0, 5.0, 10.0}, {-1.0, -0.1, -1.0, -shift}};
        record.ppo = {{"policy_loss", -0.1 * static_cast<double>(update)}, {"approx_kl", 0.01}};
        if (update > 4) record.stage = "duo";
        writer.WriteUpdate(record);
        if (update % 4 == 0) writer.WriteWeights({update + 1, {1.0, 0.1}, {2.0, 0.1}});
        if (update % 5 == 0) writer.WriteProbes({update, "actor", {{}}});
        if (update % 6 == 0) writer.WriteEvaluation({update, "test", 5, true, false, true, {{"success_rate", 0.5}}, {{"success_rate", ">=", 0.4, 0.5, true}}, {}});
    }
    std::ifstream file(path, std::ios::binary);
    std::stringstream text;
    text << file.rdbuf();
    return text.str();
}

/** @brief A followed journal is the one read from its start, however the file grew, shrank or was replaced. */
void FollowedJournal()
{
    namespace fs = std::filesystem;
    using Change = editor::RunLogFollower::Change;
    fs::path const path = fs::temp_directory_path() / "ppokit_followed.jsonl";
    std::string const first = JournalText(path, 12, 0.0);
    std::string const other = JournalText(path, 12, 1.0);
    std::string const longer = JournalText(path, 30, 1.0);
    fs::remove(path);

    editor::RunLogFollower follower(path);
    std::optional<runtime::RunLog> log;
    auto clock = fs::file_time_type::clock::now();
    auto const write = [&](std::string const& text) {
        std::ofstream(path, std::ios::binary) << text;
        // Each writing has its own time, however coarse the clock of the disk is.
        fs::last_write_time(path, clock += std::chrono::seconds(2));
    };
    // Reads the file both ways; returns what the follower did, or nothing when both refuse it.
    auto const read = [&](std::string const& what) -> std::optional<Change> {
        std::string whole;
        std::string refusal;
        try { whole = Text(runtime::LoadRunLog(path)); } catch (std::exception const& error) { refusal = error.what(); }
        std::string const before = log ? Text(*log) : std::string();
        try
        {
            Change const change = follower.Read(log);
            Check(refusal.empty() && log && Text(*log) == whole, "followed journal, " + what + ": as read from its start");
            return change;
        }
        catch (std::exception const& error)
        {
            Check(error.what() == refusal && (log ? Text(*log) : std::string()) == before,
                "followed journal, " + what + ": refused alike, and what was read is kept: " + error.what() + " / " + refusal);
        }
        return std::nullopt;
    };
    Check(!read("no file"), "followed journal: there is none yet");

    // Grown at random byte positions, most of them inside a line.
    std::mt19937 random(7);
    std::string const blank = longer.substr(0, longer.size() / 3) + "\n";
    for (std::string const& text : {longer, blank.substr(0, blank.rfind('\n', blank.size() - 2) + 1) + "\n" + longer.substr(longer.rfind('\n', longer.size() / 3) + 1)})
    {
        std::size_t added = 0;
        for (std::size_t cut = 1; cut < text.size(); cut += 1 + random() % 700)
        {
            write(text.substr(0, cut));
            added += read("cut at " + std::to_string(cut)) == Change::Added ? 1U : 0U;
        }
        Check(added > 10, "followed journal: the lines added are read alone");
    }
    write(longer);
    read("whole");
    Check(read("untouched") == Change::None, "followed journal: nothing to do while the file is as it was");

    // A line that does not read: refused at its number until the file is mended.
    write(longer + "{broken\n");
    Check(!read("a broken line") && !read("a broken line again"), "followed journal: a broken line is refused");
    write(longer + first.substr(first.find('\n') + 1));
    Check(read("mended") == Change::Added, "followed journal: the mended line is read");

    write(first);
    Check(read("shorter") == Change::Replaced, "followed journal: a shorter file is read whole");
    Check(first.size() != other.size() || first != other, "followed journal: the runs differ");
    std::string sameSize = first;
    sameSize[sameSize.find("0.99")] = '1';
    write(sameSize);
    Check(read("same size") == Change::Replaced, "followed journal: another file of the same size is read whole");
    write(longer);
    Check(read("a longer run") == Change::Replaced, "followed journal: another run is read whole, although it is longer");
    // A resumed run keeps the history up to its checkpoint, then goes past the length it had.
    std::size_t const kept = longer.find("{\"event\":\"update\",\"update\":21,");
    std::string const next = JournalText(fs::temp_directory_path() / "ppokit_followed_next.jsonl", 60, 2.0);
    write(longer.substr(0, kept) + next.substr(next.find("{\"event\":\"update\",\"update\":21,")));
    Check(read("resumed") == Change::Replaced && log && log->updates.size() == 60, "followed journal: a rewritten history is read whole");
    follower.Forget();
    Check(read("asked again") == Change::Replaced, "followed journal: read again from its start when asked");
    fs::remove(path);
    fs::remove(fs::temp_directory_path() / "ppokit_followed_next.jsonl");
}

/** @brief Where the return comes from: rewards per episode of the last updates that ended one, and shares. */
void Breakdown()
{
    runtime::RunLog log = MakeLog();
    auto const shares = editor::ReturnBreakdown(log);
    Check(shares.size() == 2 && shares[0].label == "Progress" && shares[0].reward == 5.0 && shares[1].reward == -1.0,
        "breakdown: one entry per channel, with its reward per episode");
    Check(std::abs(shares[0].share - 5.0 / 6.0) < 1e-12 && std::abs(shares[1].share - 1.0 / 6.0) < 1e-12,
        "breakdown: a penalty takes its share like a bonus of the same size");
    log.updates.back().rewards.episodes = 0;
    log.updates.front().rewards.channels[0].episodeMean = 3.0;
    Check(editor::ReturnBreakdown(log)[0].reward == 3.0, "breakdown: an update that completed no episode says nothing");
    for (runtime::UpdateRecord& record : log.updates)
    {
        record.rewards.episodes = 0;
    }
    Check(editor::ReturnBreakdown(log).empty(), "breakdown: nothing while no episode ended");
    runtime::RunLog flat = MakeLog();
    for (runtime::UpdateRecord& record : flat.updates)
        for (runtime::ChannelSummary& channel : record.rewards.channels) channel.episodeMean = 0.0;
    Check(editor::ReturnBreakdown(flat)[0].share == 0.0, "breakdown: channels that bring nothing share nothing");

    // The page puts the value of the "Return per episode" card above the table: the rewards add up to it.
    runtime::RunLog varied = MakeLog();
    runtime::UpdateRecord const model = varied.updates.front();
    varied.updates.clear();
    for (std::uint64_t update = 1; update <= 8; ++update)
    {
        runtime::UpdateRecord record = model;
        record.update = update;
        record.rewards.episodes = update == 6 ? 0 : 3;
        record.rewards.channels[0].episodeMean = 2.0 * static_cast<double>(update);
        record.rewards.episodeReturnMean = record.rewards.channels[0].episodeMean + record.rewards.channels[1].episodeMean;
        varied.updates.push_back(record);
    }
    auto const agree = [](runtime::RunLog const& run, std::string const& value, std::string const& when) {
        std::string const above = editor::RunHealth(run).front().value;
        double sum = 0.0;
        for (editor::ChannelShare const& channel : editor::ReturnBreakdown(run)) sum += channel.reward;
        Check(above == value && std::abs(sum - std::stod(value)) < 0.005,
            "breakdown: " + when + ", the table adds up to " + std::to_string(sum) + " under a return of " + above);
    };
    agree(varied, "9.8", "with returns that vary");
    for (runtime::UpdateRecord& record : varied.updates) record.stage = record.update == 4 || record.update == 7 ? "open" : "wide";
    varied.updates[0].stage = varied.updates[1].stage = "open";
    agree(varied, "9.67", "with a rehearsal between the updates of a stage");
}

void Help()
{
    bool documented = true;
    for (auto const* list :
        {&editor::PpoParameterHelp(), &editor::DqnParameterHelp(), &editor::PpoMetricHelp(), &editor::RewardViewHelp(),
            &editor::ProbeHelp()})
    {
        for (editor::HelpEntry const& entry : *list)
        {
            documented = documented && std::string(entry.what).size() > 30 && std::string(entry.typical).size() > 5
                && std::string(entry.advice).size() > 20;
        }
    }
    Check(documented, "help: every entry says what, typical values and advice");
    // Every name the journal writes has a help entry.
    runtime::TeamUpdateStatistics const team;
    ppokit::core::PpoSettings const settings;
    bool covered = true;
    for (auto const& [name, value] : runtime::PpoMetrics(team))
    {
        covered = covered && editor::FindHelp(name) != nullptr;
    }
    for (auto const& [name, value] : runtime::PpoSettingsValues(settings))
    {
        covered = covered && editor::FindHelp(name) != nullptr;
    }
    for (auto const& [name, value] : runtime::PpoMetrics(ppokit::core::UpdateStatistics{}))
    {
        covered = covered && editor::FindHelp(name) != nullptr;
    }
    for (auto const& [name, value] : runtime::DqnMetrics(ppokit::core::UpdateStatistics{}))
    {
        covered = covered && editor::FindHelp(name) != nullptr;
    }
    bool dqnOrdered = editor::DqnParameterHelp().size() == ppokit::core::DqnParameterCount;
    for (std::size_t index = 0; dqnOrdered && index < ppokit::core::DqnParameterCount; ++index)
    {
        dqnOrdered = std::string(editor::DqnParameterHelp()[index].name) == ppokit::core::DqnParameterSpecs[index].name;
    }
    Check(dqnOrdered, "help: the parameters of DQN are described in the order of their catalog");
    for (auto const& [name, value] : runtime::OptimizerMetrics(0.0, 0.0, 0.0, 0.0))
    {
        covered = covered && editor::FindHelp(name) != nullptr;
    }
    for (char const* name : {"decide_seconds", "environment_seconds", "record_seconds", "collection_seconds",
             "update_seconds", "environment_steps_per_second"})
    {
        covered = covered && editor::FindHelp(name) != nullptr;
    }
    for (auto const& [name, value] : runtime::PpoSettingsValues(runtime::TeamPpoSettings{}))
    {
        covered = covered && editor::FindHelp(name) != nullptr;
    }
    for (editor::RewardView view : {editor::RewardView::WeightedStepMean, editor::RewardView::EpisodeMean,
             editor::RewardView::Cumulative, editor::RewardView::StepMean})
    {
        covered = covered && editor::FindHelp(editor::RewardViewName(view)) != nullptr;
    }
    Check(covered, "help: every metric, setting and reward view written by PPOKit is documented");
}

} // namespace

int main()
{
    Series();
    ExtendedSeries();
    FollowedJournal();
    Breakdown();
    Help();
    if (failures != 0)
    {
        std::cerr << failures << " run series check(s) failed\n";
        return 1;
    }
    std::cout << "PPOKit run series tests passed\n";
    return 0;
}
