// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "computers_measure.hpp"

#include "ppokit_run_tools.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <vector>

namespace ppokit::tools {
namespace {

using Json = nlohmann::ordered_json;

/** @brief A learning that takes more of an update than this leaves little to share. */
constexpr double HeavyLearning = 0.5;
/** @brief Below this, a gain is within the noise of the measure. */
constexpr double WorthSaying = 1.05;

/** @brief The time and the bytes of one update. */
struct UpdateMeasure final
{
    /** @brief Until the last computer has answered. */
    double collectionSeconds = 0.0;
    /** @brief On this computer alone: the rollouts are merged and read, then learned from. */
    double learningSeconds = 0.0;
    /** @brief Of the other computer that spends most: orders and answers on their way. */
    double networkSeconds = 0.0;
    /** @brief This computer has played its environments and waits for the others. */
    double waitingSeconds = 0.0;
    double sentBytes = 0.0;
    double receivedBytes = 0.0;

    double Seconds() const noexcept { return collectionSeconds + learningSeconds; }
};

UpdateMeasure MeasureUpdate(MeasuredTraining& training, TrainingComputers const& computers)
{
    distributed::TrafficReport const before = computers.Traffic();
    TimedUpdate const update = training.Update();
    distributed::TrafficReport const after = computers.Traffic();
    UpdateWork const& work = training.Work();
    UpdateMeasure measure;
    measure.collectionSeconds = work.collectionSeconds;
    // A collection that was lost and played again counts here: the bench says that it happened.
    measure.learningSeconds = update.Seconds() - work.collectionSeconds;
    for (PlayerWork const& player : work.players)
    {
        if (training.IsHere(player)) measure.waitingSeconds = std::max(work.collectionSeconds - player.answerSeconds, 0.0);
        else measure.networkSeconds = std::max(measure.networkSeconds, player.answerSeconds - player.PlaySeconds());
    }
    // The counters of a computer that went away went with it.
    if (after.sentBytes >= before.sentBytes) measure.sentBytes = static_cast<double>(after.sentBytes - before.sentBytes);
    if (after.receivedBytes >= before.receivedBytes) measure.receivedBytes = static_cast<double>(after.receivedBytes - before.receivedBytes);
    return measure;
}

/** @brief Each figure is the median of the updates: one slow update does not move it. */
UpdateMeasure MedianUpdate(std::vector<UpdateMeasure> const& updates)
{
    auto const of = [&](double UpdateMeasure::* figure) {
        std::vector<double> values;
        for (UpdateMeasure const& update : updates) values.push_back(update.*figure);
        return Median(std::move(values));
    };
    return {of(&UpdateMeasure::collectionSeconds), of(&UpdateMeasure::learningSeconds), of(&UpdateMeasure::networkSeconds),
        of(&UpdateMeasure::waitingSeconds), of(&UpdateMeasure::sentBytes), of(&UpdateMeasure::receivedBytes)};
}

std::string Fixed(double value, int digits)
{
    std::ostringstream text;
    text << std::fixed << std::setprecision(digits) << value;
    return text.str();
}

std::string Percent(double share) { return Fixed(100.0 * share, 0) + " %"; }

/** @brief Why other computers bring little to this project, and what would change it; empty when nothing stands in the way. */
std::string WhatLimits(MeasuredProject const& project, double collectionAlone, double learning)
{
    std::string text;
    if (project.setup.environments <= project.threads)
        text += " This computer already plays each of the " + std::to_string(project.setup.environments) + " environments on a thread of its own: only more \"environments\" in "
            + project.setup.project.Training().filename().string() + " would give work to another one.";
    double const share = learning / (collectionAlone + learning);
    if (share > HeavyLearning)
        text += " Learning takes " + Percent(share) + " of each update and stays on this computer: at best "
            + Fixed(1.0 / share, 1) + "x faster, however many help.";
    return text;
}

Json ComputersJson(std::vector<ComputersForecast::Computer> const& computers)
{
    Json list = Json::array();
    for (ComputersForecast::Computer const& computer : computers)
        list.push_back({{"id", computer.id}, {"name", computer.name}, {"this", computer.here}, {"environments", computer.environments}});
    return list;
}

} // namespace

void BenchComputers(MeasuredProject const& project, std::uint64_t updates, std::filesystem::path const& json,
    distributed::ProgressListener const& listener)
{
    TrainingComputers computers(project.setup, project.threads, {}, listener);
    Json rows = Json::array();
    std::ostringstream table;
    table << "  computers  environments  collection    learning     network     waiting      update   speedup    sent/update  received/update\n";
    double alone = 0.0;
    UpdateMeasure first;
    for (std::size_t used = 1; used == 1 || used <= computers.Ready() + 1; ++used)
    {
        computers.LimitTo(used - 1);
        MeasuredTraining training(project, &computers, listener.stopping);
        // The first one also fills the caches and makes the threads.
        (void)training.Update();
        std::vector<UpdateMeasure> measures;
        while (measures.size() < updates) measures.push_back(MeasureUpdate(training, computers));
        UpdateMeasure const measure = MedianUpdate(measures);
        if (used == 1)
        {
            first = measure;
            alone = measure.Seconds();
        }
        ComputersForecast const& forecast = computers.Forecast();
        std::string shares;
        for (std::size_t index = 0; index < std::min(used, forecast.computers.size()); ++index)
            shares += (index == 0 ? "" : "+") + std::to_string(forecast.computers[index].environments);
        double const speedup = alone / measure.Seconds();
        table << std::fixed << std::setw(11) << used << std::setw(14) << shares << std::setprecision(4);
        for (double const seconds : {measure.collectionSeconds, measure.learningSeconds, measure.networkSeconds, measure.waitingSeconds, measure.Seconds()})
            table << std::setw(10) << seconds << " s";
        table << std::setprecision(2) << std::setw(9) << speedup << 'x' << std::setprecision(1) << std::setw(10) << measure.sentBytes / 1024.0 << " KiB"
              << std::setw(13) << measure.receivedBytes / 1024.0 << " KiB\n";
        rows.push_back({{"computers", ComputersJson(forecast.computers)}, {"collection_seconds", measure.collectionSeconds},
            {"learning_seconds", measure.learningSeconds}, {"network_seconds", measure.networkSeconds}, {"waiting_seconds", measure.waitingSeconds},
            {"update_seconds", measure.Seconds()}, {"speedup", speedup}, {"sent_bytes", measure.sentBytes}, {"received_bytes", measure.receivedBytes}});
    }
    std::string const limits = WhatLimits(project, first.collectionSeconds, first.learningSeconds);
    std::cout << table.str() << "Medians over " << updates << (updates == 1 ? " update" : " updates")
              << ", after one that is not timed. The network and the waiting are part of the collection." << limits << std::endl;
    if (json.empty()) return;
    Json const document{{"schema", "ppokit.bench-computers/1"}, {"task", project.setup.task.name}, {"updates", updates},
        {"environments", project.setup.environments}, {"threads", project.threads}, {"measures", std::move(rows)}};
    WriteText(json, document.dump(2) + "\n", "bench measures");
    std::cout << "Measures written to " << json.string() << "." << std::endl;
}

ComputersEstimate EstimateComputers(MeasuredProject const& project, distributed::ProgressListener const& listener)
{
    ComputersEstimate estimate;
    TrainingComputers computers(project.setup, project.threads, {}, listener);
    MeasuredTraining training(project, &computers, listener.stopping);
    if (computers.Ready() == 0)
    {
        estimate.refused = "No other computer helps. Start ppokit-worker on one and add it with: ppokit-run computers add CODE";
        estimate.sentence = estimate.refused;
        estimate.computers = computers.Forecast().computers;
        return estimate;
    }
    // The rollout corrects what the short measure said: the forecast is then that of this update.
    double const learning = MeasureUpdate(training, computers).learningSeconds;
    ComputersForecast const& forecast = computers.Forecast();
    estimate.computers = forecast.computers;
    std::string names;
    for (ComputersForecast::Computer const& computer : forecast.computers)
        if (!computer.here && computer.environments != 0) names += (names.empty() ? "" : ", ") + computer.name;
    estimate.speedup = (forecast.aloneSeconds + learning) / (forecast.sharedSeconds + learning);
    std::string const limits = WhatLimits(project, forecast.aloneSeconds, learning);
    if (names.empty() || estimate.speedup < WorthSaying)
    {
        estimate.sentence = "Other computers would bring nothing here.";
        estimate.sentence += limits.empty() ? " This one is as fast alone: they are slower, or the network takes what they save." : limits;
    }
    else estimate.sentence = "With " + names + ": about " + Fixed(estimate.speedup, 1) + "x faster." + limits;
    return estimate;
}

std::string EstimateJson(ComputersEstimate const& estimate)
{
    Json const document{{"schema", "ppokit.computers-estimate/1"}, {"speedup", estimate.speedup}, {"sentence", estimate.sentence},
        {"needs_random_key", estimate.needsRandomKey}, {"refused", estimate.refused}, {"computers", ComputersJson(estimate.computers)}};
    return document.dump();
}

} // namespace ppokit::tools
