// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The files of a run: which ones a training owns, holds, archives and reads again.
 */
#include "ppokit/runtime/run_files.hpp"

#include "ppokit/eval/best_store.hpp"
#include "ppokit/runtime/competition.hpp"
#include "ppokit/runtime/history.hpp"
#include "ppokit/runtime/publication.hpp"
#include "ppokit/runtime/run_log.hpp"
#include "ppokit/runtime/run_state.hpp"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <thread>
#include <utility>

namespace ppokit::runtime {

namespace fs = std::filesystem;

std::vector<fs::path> TrainingOutputs(schema::Project const& project)
{
    return {project.Checkpoints() / "generation.json", project.LatestCheckpoint(), project.TrainingPolicy(),
        project.Journal()};
}

WriterLock HoldTraining(schema::Project const& project)
{
    constexpr std::chrono::milliseconds patience{3000};
    constexpr std::chrono::milliseconds release{200};
    auto const started = std::chrono::steady_clock::now();
    for (;;)
    {
        try
        {
            return WriterLock(TrainingOutputs(project));
        }
        catch (WriterLockHeld const&)
        {
            auto const waited = std::chrono::steady_clock::now() - started;
            if (waited >= (SaveInProgress(project) ? patience : release)) throw;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds{20});
    }
}

std::vector<eval::EvaluationSuite> ProjectSuites(schema::Project const& project, schema::TaskSchema const& task)
{
    std::vector<fs::path> files;
    if (fs::is_directory(project.Evaluations()))
    {
        for (fs::directory_entry const& entry : fs::directory_iterator(project.Evaluations()))
        {
            if (entry.path().extension() == ".json") files.push_back(entry.path());
        }
    }
    std::sort(files.begin(), files.end());
    std::vector<eval::EvaluationSuite> suites;
    for (fs::path const& file : files)
    {
        eval::EvaluationSuite suite = eval::LoadEvaluationSuite(file, task.metrics);
        for (std::size_t former = 0; former < suites.size(); ++former)
        {
            if (suites[former].name != suite.name) continue;
            throw std::runtime_error(files[former].string() + " and " + file.filename().string()
                + " both name their suite '" + suite.name + "': give each its own \"suite\" name, or remove one");
        }
        suites.push_back(std::move(suite));
    }
    return suites;
}

std::vector<fs::path> RunFiles(schema::Project const& project, std::vector<eval::EvaluationSuite> const& suites)
{
    fs::path const checkpoints = project.Checkpoints();
    std::vector<fs::path> files{project.LatestCheckpoint(), project.TrainingPolicy(), project.Journal(),
        TrainingStateFolder(checkpoints), checkpoints / "generation.json",
        // The learning history of the run and the timelines made from it: a fresh run starts its own.
        HistoryFolder(checkpoints), checkpoints / TimelineFolderName};
    if (IsOpponentPool(checkpoints / "opponents")) files.push_back(checkpoints / "opponents");
    std::vector<fs::path> const best = eval::BestRunFiles(checkpoints, suites, project.TrainingPolicy());
    files.insert(files.end(), best.begin(), best.end());
    if (!project.externalCurriculumProgress.empty()) files.push_back(project.root / project.externalCurriculumProgress);
    return files;
}

std::vector<double> WeightsInForce(fs::path const& journal, std::uint64_t updates, std::size_t channels)
{
    if (!fs::exists(journal)) return {};
    RunLog const log = LoadRunLog(journal);
    return log.header.channels.size() == channels ? WeightsAfter(log, updates) : std::vector<double>{};
}

} // namespace ppokit::runtime
