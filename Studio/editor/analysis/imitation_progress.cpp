// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/editor/imitation_progress.cpp
 * @brief The demonstrations of a project, and the score of a copy beside its teacher.
 */
#include "ppokit/editor/imitation_progress.hpp"

#include "ppokit/editor/number_text.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>

namespace ppokit::editor {
namespace {

using Json = nlohmann::json;

constexpr int ScoreDigits = 4;
constexpr double Percent = 100.0;
/** @brief Beyond, a gap in % is no longer worth its digits. */
constexpr double MostPercent = 1000.0;
/** @brief A gap to the teacher under this share of its score is said to be none. */
constexpr double SameScore = 0.005;

std::optional<double> Named(runtime::NamedValues const& values, std::string const& name)
{
    auto const found = std::find_if(values.begin(), values.end(), [&](auto const& value) { return value.first == name; });
    return found == values.end() ? std::nullopt : std::optional<double>(found->second);
}

/** @brief The object of a file; null for one that is missing or is not an object. */
Json ReadObject(std::filesystem::path const& file)
{
    std::ifstream in(file, std::ios::binary);
    if (!in) return {};
    Json root = Json::parse(in, nullptr, false);
    return root.is_object() ? root : Json();
}

/** @brief The first criterion of "best" in the file of the suite. */
void ReadRanking(std::filesystem::path const& evaluations, CopyScore& score)
{
    std::error_code error;
    for (auto const& entry : std::filesystem::directory_iterator(evaluations, error))
    {
        if (entry.path().extension() != ".json") continue;
        Json const suite = ReadObject(entry.path());
        if (suite.is_null() || suite.value("suite", Json()) != score.suite) continue;
        Json const best = suite.value("best", Json::array());
        if (!best.is_array() || best.empty() || !best.front().is_object()) return;
        Json const metric = best.front().value("metric", Json());
        if (!metric.is_string()) return;
        score.metric = metric.get<std::string>();
        score.lowerIsBetter = best.front().value("prefer", Json()) == "lower";
        return;
    }
}

std::optional<double> ScoreOfTeacher(std::filesystem::path const& checkpoints, CopyScore const& score)
{
    Json const report = ReadObject(checkpoints / ("teacher_" + score.suite + ".json"));
    if (report.is_null()) return std::nullopt;
    for (char const* const part : {"metrics", "aggregates"})
    {
        Json const values = report.value(part, Json::object());
        if (!values.is_object()) continue;
        auto const found = values.find(score.metric);
        if (found != values.end() && found->is_number()) return found->get<double>();
    }
    return std::nullopt;
}

} // namespace

DemonstrationSummary ReadDemonstrations(std::filesystem::path const& root, schema::TaskSchema const& task,
    std::size_t validationEvery)
{
    DemonstrationSummary summary;
    try
    {
        if (demonstrations::DemonstrationFiles(root).empty()) return summary;
        demonstrations::Demonstrations const lines = demonstrations::LoadDemonstrations(root, task);
        summary.files = lines.Files();
        summary.episodes = lines.Episodes().size();
        summary.decisions = lines.Lines();
        std::vector<std::uint8_t> const aside = demonstrations::KeptAside(lines, validationEvery);
        summary.kept = static_cast<std::size_t>(std::count(aside.begin(), aside.end(), std::uint8_t{1}));
        for (demonstrations::ChoiceShare const& share : demonstrations::CountChoices(lines, task))
        {
            for (std::size_t choice = 0; choice < share.counts.size(); ++choice)
                if (share.counts[choice] == 0) summary.neverShown.push_back(share.name + ", choice " + std::to_string(choice));
        }
    }
    catch (std::exception const& failure)
    {
        summary.problem = failure.what();
    }
    return summary;
}

std::string DemonstrationStamp(std::filesystem::path const& root)
{
    std::string stamp;
    try
    {
        for (std::filesystem::path const& file : demonstrations::DemonstrationFiles(root))
        {
            stamp += file.filename().u8string() + " " + std::to_string(std::filesystem::file_size(file)) + " "
                + std::to_string(std::filesystem::last_write_time(file).time_since_epoch().count()) + "\n";
        }
    }
    catch (std::filesystem::filesystem_error const&)
    {
        // A file that is being replaced: it is read again at the next look.
        stamp += "changing";
    }
    return stamp;
}

bool IsImitationJournal(runtime::RunLog const& log)
{
    if (!log.updates.empty()) return Named(log.updates.back().ppo, "agreement").has_value();
    return Named(log.header.settings, "validation_every").has_value();
}

bool IsImprovementJournal(runtime::RunLog const& log)
{
    return Named(log.header.settings, "improve_policy").has_value();
}

std::optional<CopyScore> ScoreOfCopy(runtime::RunLog const& log, std::filesystem::path const& evaluations,
    std::filesystem::path const& checkpoints)
{
    if (log.evaluations.empty()) return std::nullopt;
    CopyScore score;
    score.suite = log.evaluations.back().suite;
    score.metric = "mean_return";
    ReadRanking(evaluations, score);
    score.copy.name = score.metric;
    score.improves = IsImprovementJournal(log);
    score.copy.label = score.improves ? "agent" : "copy";
    for (runtime::EvaluationRecord const& campaign : log.evaluations)
    {
        std::optional<double> const value = campaign.suite == score.suite ? Named(campaign.metrics, score.metric) : std::nullopt;
        if (!value || !std::isfinite(*value)) continue;
        bool const first = score.copy.values.empty();
        if (first || (score.lowerIsBetter ? *value < score.best : *value > score.best)) score.best = *value;
        score.copy.updates.push_back(static_cast<double>(campaign.update));
        score.copy.values.push_back(*value);
    }
    if (score.copy.values.empty()) return std::nullopt;
    score.teacher = ScoreOfTeacher(checkpoints, score);
    return score;
}

namespace {

/** @brief "4.2 %", "770 %", "more than 1000 %": never a power of ten. */
std::string ShareText(double percent)
{
    if (percent > MostPercent) return "more than " + GeneralText(MostPercent, 4) + " %";
    return (percent < 10.0 ? GeneralText(percent, 2) : std::to_string(std::lround(percent))) + " %";
}

} // namespace

std::string CopyScore::Sentence() const
{
    std::string const who = improves ? "The agent" : "The copy";
    std::string text = (improves ? "Best agent: " : "Best copy: ") + GeneralText(best, ScoreDigits);
    if (!teacher) return text + ". The teacher was not played on this test.";
    text += ". Teacher: " + GeneralText(*teacher, ScoreDigits) + ". ";
    double const ahead = lowerIsBetter ? *teacher - best : best - *teacher;
    double const share = *teacher != 0.0 ? std::abs(ahead / *teacher) : 0.0;
    if (ahead == 0.0 || (*teacher != 0.0 && share < SameScore)) return text + who + " is as good as its teacher.";
    std::string const gap = *teacher != 0.0 ? " by " + ShareText(Percent * share) : std::string();
    return text + who + (ahead > 0.0 ? " is ahead" : " is behind") + gap + ".";
}

} // namespace ppokit::editor
