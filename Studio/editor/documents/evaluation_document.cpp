// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Reading, checking and writing the evaluation suites of a project.
 */
#include "ppokit/editor/evaluation_document.hpp"

#include "ppokit/artifacts/atomic_file.hpp"

#include <algorithm>
#include <cstring>
#include <iterator>
#include <map>
#include <set>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace ppokit::editor {
namespace {

/** @brief Whether the seeds follow each other (a range the editor can show). */
bool Consecutive(std::vector<std::uint32_t> const& seeds) noexcept
{
    for (std::size_t index = 1; index < seeds.size(); ++index)
    {
        if (seeds[index] != seeds[index - 1] + 1)
        {
            return false;
        }
    }
    return !seeds.empty();
}

/** @brief Editable conditions as the parser's gates. */
std::vector<eval::Gate> ToGates(std::vector<EditableGate> const& conditions)
{
    std::vector<eval::Gate> gates;
    for (EditableGate const& gate : conditions)
    {
        eval::Gate written;
        written.metric = gate.metric;
        written.comparison = gate.atLeast ? eval::Comparison::GreaterOrEqual : eval::Comparison::LessOrEqual;
        written.threshold = gate.threshold;
        gates.push_back(written);
    }
    return gates;
}

std::vector<EditableGate> ToEditableGates(std::vector<eval::Gate> const& gates)
{
    std::vector<EditableGate> conditions;
    for (eval::Gate const& gate : gates)
    {
        conditions.push_back({gate.metric, gate.comparison == eval::Comparison::GreaterOrEqual, gate.threshold});
    }
    return conditions;
}

/** @brief The editable suite as the parser's structure, for SuiteToJson. */
eval::EvaluationSuite ToSuite(EditableSuite const& editable)
{
    eval::EvaluationSuite suite;
    suite.name = editable.name;
    suite.seeds = editable.Seeds();
    suite.episodesPerSeed = editable.episodesPerSeed;
    suite.campaignEnvironment = editable.campaignEnvironment;
    suite.gates = ToGates(editable.gates);
    suite.goal = ToGates(editable.goal);
    if (editable.duringTraining)
    {
        suite.everyUpdates = editable.everyUpdates;
    }
    for (EditableRank const& rank : editable.ranking)
    {
        suite.best.push_back({rank.metric, rank.higher});
    }
    return suite;
}

/** @brief Whether two lists of conditions are written the same; each field is named, so that a new one cannot be forgotten. */
bool SameGates(std::vector<EditableGate> const& first, std::vector<EditableGate> const& second)
{
    return std::equal(first.begin(), first.end(), second.begin(), second.end(), [](EditableGate const& left, EditableGate const& right) {
        auto const& [metric, atLeast, threshold] = left;
        // The bits of the number: -0 is not written as 0.
        return metric == right.metric && atLeast == right.atLeast && std::memcmp(&threshold, &right.threshold, sizeof(double)) == 0;
    });
}

/** @brief Whether two suites are written the same; as SameGates, a new field does not compile until it is compared. */
bool SameSuite(EditableSuite const& first, EditableSuite const& second)
{
    auto const& [name, firstSeed, seedCount, seedList, episodesPerSeed, campaignEnvironment, duringTraining, everyUpdates,
        gates, goal, ranking, onDisk] = first;
    static_cast<void>(onDisk); // Where it was read from: nothing that is written.
    return name == second.name && firstSeed == second.firstSeed && seedCount == second.seedCount && seedList == second.seedList
        && episodesPerSeed == second.episodesPerSeed && campaignEnvironment == second.campaignEnvironment
        && duringTraining == second.duringTraining && everyUpdates == second.everyUpdates && SameGates(gates, second.gates)
        && SameGates(goal, second.goal)
        && std::equal(ranking.begin(), ranking.end(), second.ranking.begin(), second.ranking.end(),
            [](EditableRank const& left, EditableRank const& right) {
                auto const& [metric, higher] = left;
                return metric == right.metric && higher == right.higher;
            });
}

/** @brief A suite name (an identifier) without the case of its letters: what its file is known by on some disks. */
std::string WithoutCase(std::string name)
{
    for (char& letter : name)
        if (letter >= 'A' && letter <= 'Z') letter = static_cast<char>(letter - 'A' + 'a');
    return name;
}

/** @brief Whether two paths lead to one existing file, as names that differ by their case do on some disks. */
bool SameFile(std::filesystem::path const& first, std::filesystem::path const& second)
{
    std::error_code absent;
    return std::filesystem::equivalent(first, second, absent) && !absent;
}

/** @brief Whether a suite stays in the file it was read from: only a name changed on the page renames its file. */
bool KeepsItsFile(EditableSuite const& suite)
{
    return !suite.onDisk.file.empty() && suite.name == suite.onDisk.name;
}

/** @brief Whether a suite already has this name. */
bool NameTaken(std::vector<EditableSuite> const& suites, std::string const& name) noexcept
{
    for (EditableSuite const& suite : suites)
    {
        if (WithoutCase(suite.name) == WithoutCase(name))
        {
            return true;
        }
    }
    return false;
}

} // namespace

bool IsRateMetric(std::string_view metric) noexcept
{
    // The built-in shares end in "_rate", the share of a flag in ".rate"; a mean ends in "mean" or ".mean".
    constexpr std::string_view Suffix = "rate";
    return metric.size() > Suffix.size() && metric.substr(metric.size() - Suffix.size()) == Suffix
        && (metric[metric.size() - Suffix.size() - 1] == '_' || metric[metric.size() - Suffix.size() - 1] == '.');
}

std::string_view BuiltInMetricTitle(std::string_view metric) noexcept
{
    // An episode that ends before the time limit counts as a success, a lost one too: its share is not called one.
    if (metric == "success_rate") return "Termination rate";
    if (metric == "truncation_rate") return "Truncation rate";
    if (metric == "mean_length") return "Mean episode length";
    if (metric == "mean_return") return "Return per episode";
    return {};
}

std::vector<std::uint32_t> EditableSuite::Seeds() const
{
    if (!seedList.empty())
    {
        return seedList;
    }
    std::vector<std::uint32_t> seeds;
    for (std::size_t index = 0; index < seedCount; ++index)
    {
        seeds.push_back(firstSeed + static_cast<std::uint32_t>(index));
    }
    return seeds;
}

EditableSuite ToEditable(eval::EvaluationSuite const& suite)
{
    EditableSuite editable;
    editable.name = suite.name;
    if (Consecutive(suite.seeds))
    {
        editable.firstSeed = suite.seeds.front();
        editable.seedCount = suite.seeds.size();
    }
    else
    {
        editable.seedList = suite.seeds;
    }
    editable.episodesPerSeed = suite.episodesPerSeed;
    editable.campaignEnvironment = suite.campaignEnvironment;
    editable.gates = ToEditableGates(suite.gates);
    editable.goal = ToEditableGates(suite.goal);
    editable.duringTraining = suite.everyUpdates != 0;
    if (editable.duringTraining)
    {
        editable.everyUpdates = suite.everyUpdates;
    }
    for (eval::RankKey const& key : suite.best)
    {
        editable.ranking.push_back({key.metric, key.higher});
    }
    return editable;
}

EvaluationDocument::EvaluationDocument(std::filesystem::path folder, std::vector<schema::EpisodeMetric> metrics)
    : folder_(std::move(folder)), metrics_(std::move(metrics)), metricNames_(eval::MetricNames(metrics_))
{
    Load();
}

void EvaluationDocument::Load()
{
    // Nothing is replaced until every file has read: a Revert on a broken file keeps the suites shown.
    std::vector<EditableSuite> suites;
    std::vector<std::filesystem::path> files;
    FileTexts texts = JsonTextsOf(folder_);
    std::vector<std::filesystem::path> paths;
    std::error_code error;
    for (std::filesystem::directory_entry const& entry : std::filesystem::directory_iterator(folder_, error))
    {
        if (entry.path().extension() == ".json")
        {
            paths.push_back(entry.path());
        }
    }
    std::sort(paths.begin(), paths.end());
    for (std::filesystem::path const& path : paths)
    {
        suites.push_back(ToEditable(eval::LoadEvaluationSuite(path, metrics_)));
        suites.back().onDisk = {path.filename(), suites.back().name, eval::SuiteToJson(ToSuite(suites.back()))};
        files.push_back(path.filename());
    }
    suites_ = std::move(suites);
    files_ = std::move(files);
    onDisk_ = std::move(texts);
    TakeAsSaved();
}

std::vector<std::string> EvaluationDocument::Snapshot() const
{
    std::vector<std::string> texts;
    for (std::size_t index = 0; index < suites_.size(); ++index)
    {
        texts.push_back(Text(index));
    }
    return texts;
}

std::string EvaluationDocument::FreeName(std::string const& stem) const
{
    std::string name = stem;
    for (std::size_t number = 2;; ++number)
    {
        if (!NameTaken(suites_, name))
        {
            return name;
        }
        name = stem + "_" + std::to_string(number);
    }
}

std::string EvaluationDocument::SuccessMetric() const
{
    if (std::find(metricNames_.begin(), metricNames_.end(), "success.rate") != metricNames_.end()) return "success.rate";
    // A flag may as well be a failure: only another suite of the project tells which one is to be reached.
    std::set<std::string> asked;
    for (EditableSuite const& suite : suites_)
        for (EditableGate const& gate : suite.gates)
            if (gate.atLeast && IsFlagRate(gate.metric)) asked.insert(gate.metric);
    return asked.size() == 1 ? *asked.begin() : "success_rate";
}

bool EvaluationDocument::IsFlagRate(std::string const& metric) const
{
    return std::any_of(metrics_.begin(), metrics_.end(), [&metric](schema::EpisodeMetric const& declared) {
        return declared.kind == schema::MetricKind::Flag && declared.name + ".rate" == metric;
    });
}

bool EvaluationDocument::HasFlag() const
{
    return std::any_of(metrics_.begin(), metrics_.end(),
        [](schema::EpisodeMetric const& declared) { return declared.kind == schema::MetricKind::Flag; });
}

std::size_t EvaluationDocument::Add()
{
    EditableSuite suite;
    suite.name = FreeName("evaluation");
    suite.gates.push_back({SuccessMetric(), true, 0.9});
    suites_.push_back(std::move(suite));
    return suites_.size() - 1;
}

std::size_t EvaluationDocument::Duplicate(std::size_t index)
{
    EditableSuite copy = suites_.at(index);
    copy.name = FreeName(copy.name + "_copy");
    copy.onDisk = {};
    suites_.insert(suites_.begin() + static_cast<std::ptrdiff_t>(index) + 1, std::move(copy));
    return index + 1;
}

void EvaluationDocument::Remove(std::size_t index)
{
    suites_.erase(suites_.begin() + static_cast<std::ptrdiff_t>(index));
}

std::string EvaluationDocument::Text(std::size_t index) const
{
    return eval::SuiteToJson(ToSuite(suites_.at(index)));
}

std::string EvaluationDocument::Sha256(std::size_t index) const
{
    return eval::SuiteSha256(ToSuite(suites_.at(index)));
}

std::string EvaluationDocument::Problem(std::size_t index) const
{
    EditableSuite const& suite = suites_.at(index);
    for (std::vector<EditableGate> const* const conditions : {&suite.gates, &suite.goal})
    {
        std::set<std::string> metrics;
        for (EditableGate const& gate : *conditions)
        {
            // The file names each condition by its metric: the second one would take the place of the first.
            if (!metrics.insert(gate.metric).second)
            {
                return gate.metric + " has two conditions: a suite takes one per metric.";
            }
            // The parser takes any number: a share of 1.5 would be asked of every training, and never reached.
            if (IsRateMetric(gate.metric) && (gate.threshold < 0.0 || gate.threshold > 1.0))
            {
                return gate.metric + " is between 0 and 1 (0.95 for 95 %).";
            }
        }
    }
    try
    {
        eval::ParseEvaluationSuite(Text(index), suite.name + ".json", metrics_);
    }
    catch (std::exception const& error)
    {
        return error.what();
    }
    return {};
}

bool EvaluationDocument::Dirty() const
{
    // The pages ask at every frame: the texts are written again only once a suite has changed.
    if (!std::equal(suites_.begin(), suites_.end(), compared_.begin(), compared_.end(), SameSuite))
    {
        dirty_ = Snapshot() != saved_;
        compared_ = suites_;
    }
    return dirty_;
}

void EvaluationDocument::TakeAsSaved()
{
    saved_ = Snapshot();
    compared_ = suites_;
    dirty_ = false;
}

std::vector<std::filesystem::path> EvaluationDocument::FilesToSave() const
{
    std::vector<std::filesystem::path> files(suites_.size());
    std::set<std::string> taken;
    for (std::size_t index = 0; index < suites_.size(); ++index)
    {
        if (!KeepsItsFile(suites_[index])) continue;
        files[index] = suites_[index].onDisk.file;
        taken.insert(WithoutCase(files[index].u8string()));
    }
    for (std::size_t index = 0; index < suites_.size(); ++index)
    {
        if (!files[index].empty()) continue;
        std::string const& name = suites_[index].name;
        files[index] = name + ".json";
        for (std::size_t number = 2; !taken.insert(WithoutCase(files[index].u8string())).second; ++number)
            files[index] = name + "_" + std::to_string(number) + ".json";
    }
    return files;
}

bool EvaluationDocument::SharesItsFile(std::size_t suite) const
{
    EditableSuite const& own = suites_.at(suite);
    return std::any_of(suites_.begin(), suites_.end(), [&own](EditableSuite const& other) {
        if (&other == &own || WithoutCase(other.name) != WithoutCase(own.name)) return false;
        // Two suites that stay in their files may keep such names.
        return other.name == own.name || !KeepsItsFile(other) || !KeepsItsFile(own);
    });
}

bool EvaluationDocument::Save(std::string& error)
{
    std::map<std::string, std::size_t> names;
    std::set<std::string> exactNames;
    for (std::size_t index = 0; index < suites_.size(); ++index)
    {
        std::string const problem = Problem(index);
        if (!problem.empty())
        {
            error = "suite '" + suites_[index].name + "': " + problem;
            return false;
        }
        if (!exactNames.insert(suites_[index].name).second)
        {
            error = "two suites are named '" + suites_[index].name + "'";
            return false;
        }
        auto const [other, added] = names.emplace(WithoutCase(suites_[index].name), index);
        // Two suites that stay in their files may keep such names.
        if (!added && (!KeepsItsFile(suites_[other->second]) || !KeepsItsFile(suites_[index])))
        {
            error = "'" + suites_[other->second].name + "' and '" + suites_[index].name
                + "' are the same file on some disks: rename one";
            return false;
        }
    }
    if (ChangedOnDisk())
    {
        error = ChangedOnDiskText;
        return false;
    }
    std::vector<std::filesystem::path> const files = FilesToSave();
    std::vector<std::filesystem::path> written;
    try
    {
        std::filesystem::create_directories(folder_);
        for (std::size_t index = 0; index < suites_.size(); ++index)
        {
            EditableSuite& suite = suites_[index];
            std::string const text = Text(index);
            // A suite that did not change stays as someone laid it out.
            if (!KeepsItsFile(suite) || text != suite.onDisk.text)
            {
                artifacts::WriteFileAtomically(
                    folder_ / files[index], [&text](std::ostream& out) { out << text; }, artifacts::AtomicWriteOptions{},
                    "evaluation suite");
                // The suite that had this file before, renamed on the page, is no longer there.
                for (EditableSuite& former : suites_)
                    if (SameFile(folder_ / former.onDisk.file, folder_ / files[index])) former.onDisk = {};
                suite.onDisk = {files[index], suite.name, text};
                // Part of the page is in the files: none of it is saved until all of it is.
                saved_.assign(1, {});
                dirty_ = true;
            }
            written.push_back(files[index]);
        }
    }
    catch (std::exception const& failure)
    {
        // The suites already written are of this page: the next Save goes on, it does not blame another program.
        FileTexts const texts = JsonTextsOf(folder_);
        for (std::filesystem::path const& file : written)
        {
            if (std::find(files_.begin(), files_.end(), file) == files_.end()) files_.push_back(file);
            // The disk may list the file under the case of its former name.
            for (auto known = onDisk_.begin(); known != onDisk_.end();)
                known = SameFile(known->first, folder_ / file) ? onDisk_.erase(known) : std::next(known);
            for (auto const& [path, text] : texts)
                if (SameFile(path, folder_ / file)) onDisk_[path] = text;
        }
        error = failure.what();
        return false;
    }
    // The files of suites removed or renamed in the editor go with them. One that stays would still be a suite.
    std::vector<std::filesystem::path> kept;
    for (std::filesystem::path const& old : files_)
    {
        if (std::find(written.begin(), written.end(), old) != written.end())
        {
            continue;
        }
        std::error_code failure;
        auto const same = std::find_if(written.begin(), written.end(),
            [&](std::filesystem::path const& file) { return SameFile(folder_ / old, folder_ / file); });
        if (same != written.end())
        {
            // Renamed by the case of its letters only: the file just written takes the new name.
            std::filesystem::rename(folder_ / old, folder_ / *same, failure);
        }
        else
        {
            std::filesystem::remove(folder_ / old, failure);
        }
        if (failure)
        {
            kept.push_back(old);
            error = old.u8string() + " cannot be removed: " + failure.message() + ". Close the program that uses it and save again.";
        }
    }
    files_ = std::move(written);
    files_.insert(files_.end(), kept.begin(), kept.end());
    onDisk_ = JsonTextsOf(folder_);
    if (!kept.empty()) return false;
    TakeAsSaved();
    error.clear();
    return true;
}

void EvaluationDocument::Revert()
{
    Load();
}

} // namespace ppokit::editor
