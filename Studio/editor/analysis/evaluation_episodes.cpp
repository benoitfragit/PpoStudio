// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "ppokit/editor/evaluation_episodes.hpp"

#include "ppokit/eval/evaluation_report.hpp"
#include "ppokit/schema/json_count.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ppokit::editor {
namespace {

using Json = nlohmann::ordered_json;
using schema::detail::CountOf;

struct FlagGate final
{
    std::size_t index;
    bool wanted;
};

bool FlagRate(std::string const& name)
{
    return name.size() > 5 && name.compare(name.size() - 5, 5, ".rate") == 0;
}

std::vector<FlagGate> FlagGates(Json const& document, std::vector<schema::EpisodeMetric> const& metrics)
{
    if (!document.contains("gates")) throw std::runtime_error("This report has no saved conditions.");
    auto const& gates = document.at("gates");
    if (!gates.is_array()) throw std::runtime_error("Invalid evaluation conditions.");
    std::vector<FlagGate> flags;
    for (auto const& gate : gates)
    {
        std::string const name = gate.at("metric").get<std::string>();
        auto const& comparison = gate.at("comparison");
        if (comparison != ">=" && comparison != "<=") throw std::runtime_error("Invalid condition for " + name);
        // success_rate counts every termination, including losses. Only a task flag describes an outcome.
        if (!FlagRate(name)) continue;
        auto const match = std::find_if(metrics.begin(), metrics.end(), [&](schema::EpisodeMetric const& metric) {
            return metric.kind == schema::MetricKind::Flag && metric.name + ".rate" == name;
        });
        if (match == metrics.end()) throw std::runtime_error("The task no longer measures " + name);
        flags.push_back({static_cast<std::size_t>(match - metrics.begin()), comparison == ">="});
    }
    return flags;
}

// Episode columns are positional. Check their interpretation against the named
// rates before showing a failure, in case the task's metric order changed.
void CheckRates(Json const& document, std::vector<schema::EpisodeMetric> const& metrics,
    eval::EvaluationReport& measured)
{
    eval::EvaluationSuite suite;
    suite.metrics = metrics;
    eval::Summarize(suite, measured);
    auto verify = [&](std::string const& name, Json const& expected) {
        if (!FlagRate(name)) return;
        double const rate = measured.Metric(name);
        if (std::isnan(rate) ? !expected.is_null() : expected != rate)
            throw std::runtime_error("The episode values do not match " + name + ".");
    };
    if (document.contains("aggregates"))
        for (auto const& item : document.at("aggregates").items()) verify(item.key(), item.value());
    for (auto const& gate : document.at("gates")) verify(gate.at("metric").get<std::string>(), gate.at("value"));
}

eval::EpisodeResult ReadEpisode(Json const& row, std::vector<schema::EpisodeMetric> const& metrics)
{
    if (!row.contains("metrics")) throw std::runtime_error("This report has no episode metrics.");
    auto const& values = row.at("metrics");
    if (!values.is_array() || values.size() > metrics.size() || !row.at("return").is_number())
        throw std::runtime_error("Invalid episode values.");
    eval::EpisodeResult episode;
    episode.seed = CountOf<std::uint32_t>(row.at("seed"));
    episode.length = CountOf<std::size_t>(row.at("length"));
    episode.terminated = row.at("terminated").get<bool>();
    episode.episodeReturn = row.at("return").get<double>();
    episode.metrics.resize(metrics.size(), std::numeric_limits<double>::quiet_NaN());
    for (std::size_t i = 0; i < values.size(); ++i)
    {
        auto const& value = values[i];
        if (value.is_null()) continue;
        if (!value.is_number() || (metrics[i].kind == schema::MetricKind::Flag && value != 0 && value != 1))
            throw std::runtime_error("Invalid episode value for " + metrics[i].name);
        episode.metrics[i] = value.get<double>();
    }
    return episode;
}

} // namespace

EvaluationEpisodes ReadEvaluationEpisodes(std::filesystem::path const& path,
    std::vector<schema::EpisodeMetric> const& metrics, Json* document)
{
    EvaluationEpisodes result;
    Json snapshot;
    result.saved = eval::detail::ReadSavedEvaluation(path, snapshot, &result.digest);
    auto const flags = FlagGates(snapshot, metrics);
    result.hasFlags = !flags.empty();
    eval::EvaluationReport measured;
    auto& episodes = measured.episodes;
    episodes.reserve(result.saved.episodeCount);
    auto const repeats = schema::detail::CountOr<std::size_t>(snapshot, "episodes_per_seed", 0);
    for (auto const& row : snapshot.at("episodes"))
    {
        std::size_t const index = episodes.size();
        episodes.push_back(ReadEpisode(row, metrics));
        auto const& episode = episodes.back();
        if (repeats && snapshot.contains("seeds") && snapshot.at("seeds").at(index / repeats) != episode.seed)
            throw std::runtime_error("The episode seeds do not match the recorded schedule.");
        bool assessed = false;
        std::string reason;
        for (auto const& gate : flags)
        {
            double const value = episode.metrics[gate.index];
            if (!std::isfinite(value))
            {
                result.completeFlags = false;
                continue;
            }
            assessed = true;
            if ((value == 1) == gate.wanted) continue;
            if (!reason.empty()) reason += ", ";
            reason += metrics[gate.index].name + (gate.wanted ? " = no" : " = yes");
        }
        if (assessed) ++result.assessed;
        if (!reason.empty()) ++result.failed;
        if (!result.hasFlags || !reason.empty()) result.rows.push_back({index, std::move(reason)});
    }
    if (result.hasFlags) CheckRates(snapshot, metrics, measured);
    else
        std::stable_sort(result.rows.begin(), result.rows.end(), [&](EpisodeRow const& a, EpisodeRow const& b) {
            return episodes[a.index].episodeReturn < episodes[b.index].episodeReturn;
        });
    result.saved.report.episodes = std::move(episodes);
    if (document) *document = std::move(snapshot);
    return result;
}

} // namespace ppokit::editor
