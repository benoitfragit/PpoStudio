// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The evaluation suites of a project (eval/<suite>.json), as the studio edits them (no GUI).
 * @details One editable suite per file. A suite is played on a range of seeds (or a list
 * the file already had), a number of episodes per seed, gates on the metrics (the built-in
 * ones and the m.rate / m.mean of the task's episode metrics), and, optionally, a rhythm
 * during training and the criteria that rank the BEST policy. Each suite is checked by the
 * parser of ppokit-run itself (eval::ParseEvaluationSuite), so the studio never saves a
 * suite that training would refuse. Saving writes a suite back into the file it was read
 * from, whatever its name. A new suite, or one renamed in the editor, goes to
 * eval/<suite>.json, and the file of a suite deleted or renamed in the editor is removed.
 */
#pragma once

#include "ppokit/editor/file_texts.hpp"
#include "ppokit/eval/evaluation.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace ppokit::editor {

/**
 * @brief Whether a metric is a share of the episodes, between 0 and 1: "success_rate",
 *        "truncation_rate", the "m.rate" of a yes/no episode metric.
 */
bool IsRateMetric(std::string_view metric) noexcept;

/** @brief The words of a metric every evaluation has: "Termination rate" for "success_rate"; empty for one of the task. */
std::string_view BuiltInMetricTitle(std::string_view metric) noexcept;

/** @brief A gate as the editor shows it: metric, comparison, threshold. */
struct EditableGate final
{
    std::string metric;
    /** @brief True for ">=", false for "<=". */
    bool atLeast = true;
    double threshold = 0.0;
};

/** @brief A BEST criterion as the editor shows it. */
struct EditableRank final
{
    std::string metric;
    bool higher = true;
};

/** @brief One suite being edited. */
struct EditableSuite final
{
    std::string name;
    std::uint32_t firstSeed = 1000;
    std::size_t seedCount = 10;
    /** @brief Seeds of a file that are not a range; empty when the suite uses the range above. */
    std::vector<std::uint32_t> seedList;
    std::size_t episodesPerSeed = 1;
    /** @brief Keep one environment across the campaign, resetting it explicitly on each seed. */
    bool campaignEnvironment = false;
    /** @brief Runs during training, every `everyUpdates` updates and after the last one. */
    bool duringTraining = false;
    std::size_t everyUpdates = 10;
    std::vector<EditableGate> gates;
    /** @brief Further conditions for the training to be finished (train --until-passed). */
    std::vector<EditableGate> goal;
    std::vector<EditableRank> ranking;
    /** @brief What the project holds of it: the file in eval/, and the name and the text it has there. */
    struct OnDisk final
    {
        /** @brief Empty for a suite that was never saved. */
        std::filesystem::path file;
        std::string name;
        std::string text;
    };
    OnDisk onDisk;

    /** @brief The seeds of a campaign. */
    std::vector<std::uint32_t> Seeds() const;
};

/** @brief The eval/ folder of a project, edited suite by suite. */
class EvaluationDocument final
{
public:
    /**
     * @brief Reads every eval/<suite>.json of `folder` (it may not exist yet).
     * @param metrics Episode metrics of the task (task.json "metrics").
     * @throws schema::SchemaError for a file that does not read as a suite.
     */
    EvaluationDocument(std::filesystem::path folder, std::vector<schema::EpisodeMetric> metrics);

    std::vector<EditableSuite> const& Suites() const noexcept { return suites_; }
    /** @brief Suite `index` to edit in place; Problem and Dirty see the change at once. */
    EditableSuite& Suite(std::size_t index) { return suites_.at(index); }
    /** @brief Names a gate or a criterion may use, built-in ones first. */
    std::vector<std::string> const& MetricNames() const noexcept { return metricNames_; }
    std::vector<schema::EpisodeMetric> const& Metrics() const noexcept { return metrics_; }

    /** @brief Whether the task measures a flag of its own, which may say better than success_rate what is to be reached. */
    bool HasFlag() const;

    /** @brief Adds a new suite (a free name, ten seeds, SuccessMetric >= 0.9); returns its index. */
    std::size_t Add();
    /** @brief Adds a copy of suite `index` under a free name; returns its index. */
    std::size_t Duplicate(std::size_t index);
    void Remove(std::size_t index);

    /** @brief Why suite `index` would be refused (the parser's own message), or empty. */
    std::string Problem(std::size_t index) const;
    /** @brief The file text of suite `index`. */
    std::string Text(std::size_t index) const;
    /** @brief The identity of suite `index` as ppokit-run plays it once saved (eval::SuiteSha256). */
    std::string Sha256(std::size_t index) const;
    /** @brief Changes since the last load or save. */
    bool Dirty() const;
    /** @brief Whether another program changed, added or removed a suite file since the last load or save. */
    bool ChangedOnDisk() const { return JsonTextsOf(folder_) != onDisk_; }
    /** @brief Whether Save would refuse the name of a suite for the one of another: the same, or, on some disks, the same file. */
    bool SharesItsFile(std::size_t suite) const;
    /**
     * @brief Writes the suites that changed and removes the files of the suites that are gone.
     * @return False, with the reason in `error`: a suite is invalid, two share a name or the files
     *         ChangedOnDisk (nothing is written then), or a file cannot be written or removed (what
     *         the page shows stays unsaved, and the next Save goes on).
     */
    bool Save(std::string& error);
    /**
     * @brief Back to the files.
     * @throws schema::SchemaError for a file that does not read as a suite; the suites are then kept.
     */
    void Revert();

private:
    void Load();
    /** @brief The file of each suite: the one it has while it keeps its name, else a free one after its name. */
    std::vector<std::filesystem::path> FilesToSave() const;
    /** @brief The suites as their file texts, by name, for Dirty. */
    std::vector<std::string> Snapshot() const;
    /** @brief What the files hold now is what the page shows: nothing is unsaved. */
    void TakeAsSaved();
    std::string FreeName(std::string const& stem) const;
    /**
     * @brief What a new suite asks for: "success.rate", else the one flag that the other suites
     *        ask to reach, else the built-in success_rate, which counts the lost episodes too.
     */
    std::string SuccessMetric() const;
    /** @brief Whether `metric` is the share of a flag of the task ("caught.rate"). */
    bool IsFlagRate(std::string const& metric) const;

    std::filesystem::path folder_;
    std::vector<schema::EpisodeMetric> metrics_;
    std::vector<std::string> metricNames_;
    std::vector<EditableSuite> suites_;
    /** @brief File names of the suites as last loaded or saved. */
    std::vector<std::filesystem::path> files_;
    std::vector<std::string> saved_;
    /** @brief The last answer of Dirty, and the suites it was given for. */
    mutable bool dirty_ = false;
    mutable std::vector<EditableSuite> compared_;
    /** @brief The suite files as last loaded or saved. */
    FileTexts onDisk_;
};

/** @brief An editable copy of a parsed suite. */
EditableSuite ToEditable(eval::EvaluationSuite const& suite);

} // namespace ppokit::editor
