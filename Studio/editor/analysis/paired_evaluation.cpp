// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "ppokit/editor/paired_evaluation.hpp"

#include "ppokit/editor/number_text.hpp"
#include "ppokit/eval/evaluation.hpp"
#include "ppokit/schema/json_count.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <set>
#include <stdexcept>

namespace ppokit::editor {
namespace {
using Json = nlohmann::json;
using schema::detail::CountOf;
namespace fs = std::filesystem;

Json ReadReport(fs::path const& file)
{
    if (!fs::is_regular_file(fs::symlink_status(file))) throw std::runtime_error("missing evaluation");
    std::ifstream input(file, std::ios::binary);
    std::vector<std::set<std::string>> keys;
    return Json::parse(input, [&](int depth, Json::parse_event_t event, Json& value) {
        if (depth > 32) throw std::runtime_error("nested evaluation");
        if (event == Json::parse_event_t::object_start) keys.emplace_back();
        if (event == Json::parse_event_t::object_end) keys.pop_back();
        if (event == Json::parse_event_t::key && !keys.back().insert(value.get<std::string>()).second)
            throw std::runtime_error("duplicate evaluation field");
        return true;
    });
}

bool Digest(Json const& value)
{
    if (!value.is_string()) return false;
    auto const& text = value.get_ref<std::string const&>();
    return text.size() == 64 && text.find_first_not_of("0123456789abcdefABCDEF") == std::string::npos;
}

// ppokit-run eval writes explicit seeds and one row per repeat in campaign order.
// Recompute the four built-in summaries from those rows, independently of the stored totals.
bool CompleteCampaign(Json const& report)
{
    auto const& seeds = report.at("seeds");
    auto const& episodes = report.at("episodes");
    auto const& repeats = report.at("episodes_per_seed");
    if (!seeds.is_array() || seeds.empty() || !episodes.is_array() || episodes.empty()
        || !repeats.is_number_unsigned() || episodes.size() % seeds.size() != 0
        || repeats != episodes.size() / seeds.size()) return false;
    std::set<std::uint32_t> seen;
    for (auto const& seed : seeds)
    {
        if (!seed.is_number_unsigned() || seed > std::numeric_limits<std::uint32_t>::max()
            || !seen.insert(seed.get<std::uint32_t>()).second) return false;
    }
    eval::EvaluationReport measured;
    for (auto const& row : episodes)
    {
        auto const& values = row.at("metrics");
        if (!values.is_array() || values.size() != episodes.front().at("metrics").size()) return false;
        for (auto const& value : values)
            if (!value.is_number()) return false;
        auto const& seed = row.at("seed");
        if (!seed.is_number_unsigned() || seed != seeds.at(measured.episodes.size() / repeats.get<std::size_t>())
            || !row.at("return").is_number() || !row.at("length").is_number_unsigned()
            || row.at("length") == 0 || !row.at("terminated").is_boolean()) return false;
        measured.episodes.push_back({seed.get<std::uint32_t>(), row.at("return").get<double>(),
            CountOf<std::size_t>(row.at("length")), row.at("terminated").get<bool>(), {}});
    }
    eval::Summarize({}, measured);
    for (auto const& metric : eval::BuiltInMetrics())
    {
        auto const& value = report.at("metrics").at(metric);
        if (!value.is_number() || value != measured.Metric(metric)) return false;
    }
    auto const& aggregates = report.at("aggregates");
    if (!aggregates.is_object() || aggregates.size() != episodes.front().at("metrics").size()) return false;
    for (auto const& value : aggregates)
        if (!value.is_number()) return false;
    return true;
}

std::string CheckReport(Json const& report, std::string const& suite, runtime::RunLog const& log)
{
    if (report.at("suite") != suite || !Digest(report.at("evaluation_suite_sha256")))
        return "missing or different evaluation suite";
    if (log.updates.empty() || !report.at("update").is_number_unsigned()
        || report.at("update") != log.updates.back().update) return "evaluation is not at the last update";
    if (report.at("policy_role") != "LATEST" || report.at("context_source") != "checkpoint")
        return "evaluation not from the latest checkpoint";
    if (!Digest(report.at("policy_sha256")) || !report.at("task_contract").is_string()
        || !report.at("effective_environment_state").is_string()
        || (report.contains("scenario_sha256") && !Digest(report.at("scenario_sha256")))
        || (report.at("environment_scope") != "seed" && report.at("environment_scope") != "campaign"))
        return "missing evaluation context";

    auto const& stage = log.updates.back().stage;
    if (stage.empty() ? report.contains("curriculum")
                      : !report.contains("curriculum") || report.at("curriculum").at("name") != stage)
        return "evaluation stage unknown or different";
    std::vector<double> weights;
    for (auto const& channel : log.header.channels) weights.push_back(channel.weight);
    for (auto const& change : log.weightChanges)
        if (change.fromUpdate <= log.updates.back().update) weights = change.weights;
    if (report.at("reward_weights") != Json(weights)) return "different evaluation reward weights";
    if (!CompleteCampaign(report)) return "invalid evaluation seeds, episodes or summary";
    return {};
}
struct SeedReturn final
{
    double mean = 0;
    /** @brief Mean absolute return: the scale of the rounding of `mean`. */
    double scale = 0;
};

/** @brief Return of each seed over its repeats, in campaign order. The report passed CompleteCampaign. */
std::vector<SeedReturn> ReturnsBySeed(Json const& report)
{
    auto const repeats = CountOf<std::size_t>(report.at("episodes_per_seed"));
    std::vector<SeedReturn> seeds(report.at("seeds").size());
    std::size_t row = 0;
    for (auto const& episode : report.at("episodes"))
    {
        auto& seed = seeds[row++ / repeats];
        double const value = episode.at("return").get<double>();
        seed.mean += value;
        seed.scale += std::abs(value);
    }
    // One division after the sum: equal totals of whole rewards stay equal.
    for (auto& seed : seeds)
    {
        seed.mean /= static_cast<double>(repeats);
        seed.scale /= static_cast<double>(repeats);
    }
    return seeds;
}

/** @brief Counts seeds rather than testing them: evaluation seeds do not replace training seeds. */
std::string PairedReturns(Json const& left, Json const& right)
{
    auto const a = ReturnsBySeed(left);
    auto const b = ReturnsBySeed(right);
    std::vector<double> differences;
    std::size_t higher = 0, lower = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        double difference = b[i].mean - a[i].mean;
        double const rounding = 1e-12 * std::max(a[i].scale, b[i].scale);
        if (!std::isfinite(difference) || !std::isfinite(rounding))
            return "Return seed by seed: unavailable, returns out of range.";
        // The same returns summed in another order differ by rounding only.
        if (std::abs(difference) <= rounding) difference = 0;
        higher += difference > 0 ? 1 : 0;
        lower += difference < 0 ? 1 : 0;
        differences.push_back(difference);
    }
    std::sort(differences.begin(), differences.end());
    auto const middle = differences.size() / 2;
    double const median = differences.size() % 2 ? differences[middle]
        : differences[middle - 1] / 2 + differences[middle] / 2;
    return "Return seed by seed: B higher on " + std::to_string(higher) + " of " + std::to_string(a.size())
        + " evaluation seeds, A higher on " + std::to_string(lower) + ", equal on "
        + std::to_string(a.size() - higher - lower) + ". Median difference B - A " + GeneralText(median, 6)
        + ". This compares two policies, not two training settings.";
}

/** @brief success_rate counts every episode that ended by itself, lost ones included: say so beside a task's own success. */
std::string Named(std::string const& metric)
{
    return metric == "success_rate" ? metric + " (episodes ended before the time limit, won or lost)" : metric;
}

} // namespace

std::string CheckEvaluations(fs::path const& checkpointsA, fs::path const& checkpointsB, std::string const& suite,
    runtime::RunLog const& a, runtime::RunLog const& b, std::vector<std::string>& observations)
{
    auto const path = eval::EvaluationReportPath(checkpointsA, suite);
    if (path.empty()) return "invalid evaluation suite name";
    try
    {
        for (auto const* const checkpoints : {&checkpointsA, &checkpointsB})
        {
            if (fs::exists(eval::EvaluationReportPath(*checkpoints, suite))) continue;
            return std::string(checkpoints == &checkpointsA ? "A" : "B") + " has no evaluation on suite '" + suite
                + "': check the name in eval/, then run ppokit-run eval --project DIR --suite " + suite + " --model LATEST";
        }
        auto const left = ReadReport(path);
        auto const right = ReadReport(eval::EvaluationReportPath(checkpointsB, suite));
        if (auto reason = CheckReport(left, suite, a); !reason.empty()) return "A: " + reason;
        if (auto reason = CheckReport(right, suite, b); !reason.empty()) return "B: " + reason;
        for (auto key : {"seeds", "episodes_per_seed", "evaluation_suite_sha256", "task_contract",
                 "environment_scope", "effective_environment_state", "reward_weights", "update",
                 "curriculum", "scenario_sha256"})
        {
            if (left.contains(key) != right.contains(key) || (left.contains(key) && left.at(key) != right.at(key)))
                return std::string("different evaluation ") + key;
        }

        if (left.at("aggregates").size() != right.at("aggregates").size()) return "different task metrics";
        for (auto const& item : left.at("aggregates").items())
            if (!right.at("aggregates").contains(item.key())) return "different task metrics";
        observations.push_back("Reported " + suite + " at update " + left.at("update").dump() + ", "
            + std::to_string(left.at("seeds").size()) + " seeds. Journal provenance is unverified.");
        observations.push_back(PairedReturns(left, right));
        for (auto key : {"metrics", "aggregates"})
        {
            auto const& other = right.at(key);
            for (auto const& item : left.at(key).items())
            {
                if (item.value().is_number() && other.contains(item.key()) && other.at(item.key()).is_number())
                    observations.push_back(Named(item.key()) + " A " + item.value().dump() + " / B " + other.at(item.key()).dump());
            }
        }
        return {};
    }
    catch (std::exception const&)
    {
        return "missing, unreadable or incomplete evaluation report";
    }
}

} // namespace ppokit::editor
