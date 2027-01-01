// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Publishes the generations of a training and keeps its history.
 */
#include "training_publication.hpp"

#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/runtime/publication.hpp"

#include <exception>
#include <iostream>

namespace ppokit::tools {

namespace fs = std::filesystem;

namespace {

/** @brief Exit code of a training that ended on an update its learner could not make. */
constexpr int FailedUpdateExitCode = 1;

/** @brief What a failed update's message adds once the last good state is published: what a resume does. */
constexpr char const* ResumeAfterFailureNotice =
    "train --resume restarts from that saved state (learner, environments, curriculum, reward weights): "
    "the rollout of the failed update is dropped, and the resumed run is not bit-identical to a run that "
    "never failed.\n";

} // namespace

void WriteCurriculumStatus(schema::Project const& project, std::string const& text)
{
    artifacts::WriteFileAtomically(project.CurriculumStatus(), [&text](std::ostream& output) { output << text; },
        artifacts::AtomicWriteOptions{}, "curriculum status");
}

void PublishBoundary(Trainee& trainee, schema::Project const& project, UpdateBoundary const& boundary,
    std::vector<std::string> const& campaigns)
{
    runtime::PublishGeneration(project, trainee.Updates(), boundary.state, boundary.weights,
        [&](fs::path const& training, fs::path const& policy) { trainee.Save(training, policy); }, campaigns);
    if (boundary.curriculumStatus) WriteCurriculumStatus(project, *boundary.curriculumStatus);
}

void SnapshotHistory(Trainee& trainee, fs::path const& checkpoints, UpdateBoundary const& boundary,
    runtime::HistorySettings const& settings)
{
    std::uint64_t const update = trainee.Updates();
    try
    {
        fs::path const stage = runtime::BeginSnapshot(checkpoints, update);
        trainee.Save({}, stage / runtime::HistoryPolicyFile);
        runtime::WriteSnapshotContext(stage, boundary.state, boundary.weights);
        runtime::CommitSnapshot(checkpoints, update, settings);
    }
    catch (runtime::HistoryUpkeepError const& failure)
    {
        std::cerr << "Learning history: " << failure.what() << '\n';
    }
    catch (std::exception const& failure)
    {
        std::cerr << "The history snapshot of update " << update << " was not kept: " << failure.what() << '\n';
    }
}

void DropAbandonedSnapshots(fs::path const& checkpoints, std::uint64_t update)
{
    try
    {
        runtime::DropHistoryAfter(checkpoints, update);
    }
    catch (std::exception const& failure)
    {
        std::cerr << "The learning history could not be tidied at the resume (snapshots beyond update " << update
                  << " may remain): " << failure.what() << '\n';
    }
}

int EndAfterFailedUpdate(Trainee& trainee, schema::Project const& project, UpdateBoundary const& boundary,
    std::optional<std::uint64_t> published, std::string const& cause)
{
    std::uint64_t const good = trainee.Updates();
    std::cout << std::flush;
    std::cerr << "Update " << good + 1 << " failed: " << cause << '\n';
    if (!trainee.UndoesFailedUpdates())
    {
        std::cerr << "This network library does not promise to undo a failed update: its state is not saved. ";
        if (published) std::cerr << "The last checkpoint is the one of update " << *published << ".\n";
        else std::cerr << "This run saved no checkpoint.\n";
        return FailedUpdateExitCode;
    }
    if (published == good)
    {
        std::cerr << "The learner undid it. The last good state, update " << good << ", is already saved: "
                  << ResumeAfterFailureNotice;
        return FailedUpdateExitCode;
    }
    try
    {
        PublishBoundary(trainee, project, boundary);
        std::cerr << "The learner undid it. The last good state, update " << good
                  << ", is saved as a save at that update would have saved it: " << ResumeAfterFailureNotice;
    }
    catch (std::exception const& refusal)
    {
        std::cerr << "The last good state, update " << good << ", could not be saved (" << refusal.what() << "). ";
        if (published) std::cerr << "The last checkpoint is the one of update " << *published << ".\n";
        else std::cerr << "This run saved no checkpoint.\n";
    }
    return FailedUpdateExitCode;
}

} // namespace ppokit::tools
