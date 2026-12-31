// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/runtime/publication.cpp
 * @brief A ready directory is the commit decision. Its contents survive partial installation.
 */
#include "ppokit/runtime/publication.hpp"
#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/runtime/run_state.hpp"
#include "ppokit/runtime/writer_lock.hpp"
#include "ppokit/schema/json_count.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <system_error>
#include <thread>

namespace ppokit::runtime {
namespace {

namespace fs = std::filesystem;
using Json = nlohmann::json;
using schema::detail::CountOf;
constexpr char Schema[] = "ppokit.generation/2";
constexpr char Manifest[] = "generation.json";
constexpr char ReadyFolder[] = ".publication-ready";
constexpr char PendingCampaigns[] = "pending_campaigns";
constexpr char InstallingSuffix[] = ".installing";
/** @brief How long a reader waits for the saves of a live training, and between two tries. */
constexpr std::chrono::milliseconds ReadPatience{3000};
constexpr std::chrono::milliseconds ReadPause{20};
/** @brief The same wait when the writer lock cannot even be opened: nothing says that a training is alive. */
constexpr std::chrono::milliseconds UnknownWriterPatience{500};

/** @brief A generation carries the coefficients effective at its next collection boundary. */
void CheckWeights(std::vector<double> const& weights)
{
    if (weights.empty() || !std::all_of(weights.begin(), weights.end(), [](double weight) { return std::isfinite(weight); }))
        throw std::runtime_error("invalid generation reward weights");
}

Json Read(fs::path const& path)
{
    std::ifstream input(path, std::ios::binary);
    try
    {
        auto result = Json::parse(input);
        if (result.at("schema") != Schema)
            throw std::runtime_error("invalid publication manifest at " + path.string());
        CheckWeights(result.at("reward_weights").get<std::vector<double>>());
        return result;
    }
    catch (Json::exception const&)
    {
        throw std::runtime_error(path.string() + " is damaged. The saved agent cannot be checked: put this file back from a copy, "
            "or move the folder " + path.parent_path().string() + " aside and train again");
    }
}

void Write(fs::path const& path, Json const& manifest)
{
    artifacts::WriteFileAtomically(path, [&](std::ostream& out) { out << manifest.dump() << '\n'; },
        artifacts::AtomicWriteOptions{}, "generation manifest");
}

void CheckFile(fs::path const& path, std::string const& digest)
{
    if (artifacts::Sha256OfFile(path) != digest)
        throw std::runtime_error("generation digest mismatch for " + path.string());
}

/** @brief Copy, verify and atomically install one immutable member of a prepared generation. */
void Install(fs::path const& source, fs::path const& target, std::string const& digest)
{
    if (!target.parent_path().empty()) fs::create_directories(target.parent_path());
    auto const next = artifacts::detail::UniqueTemporaryPath(target, InstallingSuffix);
    try
    {
        fs::copy_file(source, next);
        CheckFile(next, digest);
        artifacts::CommitTemporaryFile(next, target, artifacts::AtomicWriteOptions{}, "generation member");
    }
    catch (...)
    {
        std::error_code ignored;
        fs::remove(next, ignored);
        throw;
    }
}

Json Destinations(schema::Project const& project)
{
    return {{"training", project.LatestCheckpoint().lexically_relative(project.root).generic_string()},
        {"policy", project.TrainingPolicy().lexically_relative(project.root).generic_string()}};
}

/** @brief Whether two reads identify the same complete generation and context. */
bool SameGeneration(PublishedGeneration const& left, PublishedGeneration const& right)
{
    return left.update == right.update && left.trainingDigest == right.trainingDigest
        && left.policyDigest == right.policyDigest && left.state == right.state
        && left.rewardWeights == right.rewardWeights;
}

/**
 * @brief Replays one prepared transaction. The caller serializes publication for this project.
 * @param justWritten Whether the caller has just read the files of this transaction for its manifest, under the same lock.
 */
void RecoverPublicationUnlocked(schema::Project const& project, bool justWritten = false)
{
    auto const root = project.Checkpoints();
    auto const pending = root / ReadyFolder;
    if (!fs::is_directory(pending)) return;
    auto const record = Read(pending / Manifest);
    if (record.at("destinations") != Destinations(project))
        throw std::runtime_error("project outputs differ from its prepared generation");
    std::string const trainingDigest = record.at("training_sha256").get<std::string>();
    std::string const policyDigest = record.at("policy_sha256").get<std::string>();
    // Both are verified before anything is replaced. The training file is the first one installed, once its copy is verified
    // (Install): that is enough when it was just read for the manifest. The policy is installed after it, hence its own check.
    if (!justWritten) CheckFile(pending / "training", trainingDigest);
    CheckFile(pending / "policy", policyDigest);
    auto const update = CountOf<std::uint64_t>(record.at("update"));
    SaveTrainingState(root, update, record.at("state").get<std::string>());
    Install(pending / "training", project.LatestCheckpoint(), trainingDigest);
    Install(pending / "policy", project.TrainingPolicy(), policyDigest);
    Install(pending / Manifest, root / Manifest, artifacts::Sha256OfFile(pending / Manifest));
    KeepOnlyTrainingState(root, update);
    // Retire by rename before deleting. An interruption during removal leaves no incomplete ready directory.
    auto const retired = root / ".publication-retired";
    fs::remove_all(retired);
    artifacts::RenameWhileHeld(pending, retired);
    std::error_code ignored;
    fs::remove_all(retired, ignored);
}

/** @brief Records in a manifest the campaigns still to run; none leaves no key, as before they were recorded. */
void WritePendingCampaigns(Json& manifest, std::vector<std::string> const& campaigns)
{
    if (campaigns.empty()) manifest.erase(PendingCampaigns);
    else manifest[PendingCampaigns] = campaigns;
}

/**
 * @brief Removes the temporaries of killed runs, once no publication is pending.
 * @details A file whose name is free keeps its temporary: it may be the only copy left
 * (artifacts::CommitTemporaryFile). An environment state is always in its generation too.
 */
void RemoveAbandonedFiles(schema::Project const& project)
{
    auto const root = project.Checkpoints();
    auto const remove = [](fs::path const& file, char const* suffix) {
        std::error_code ignored;
        if (fs::exists(file, ignored)) artifacts::detail::RemoveAbandonedTemporaries(file, suffix);
    };
    for (fs::path const& file : {project.LatestCheckpoint(), project.TrainingPolicy(), root / Manifest})
        remove(file, InstallingSuffix);
    char const* const temporary = artifacts::AtomicWriteOptions{}.temporarySuffix;
    for (fs::path const& file : {root / Manifest, project.Journal(), project.CurriculumStatus()})
        remove(file, temporary);
    RemoveAbandonedTrainingStates(root);
}

} // namespace

void RecoverPublication(schema::Project const& project)
{
    artifacts::detail::ScopedPathLock const lock(project.root, "generation publication");
    RecoverPublicationUnlocked(project);
    RemoveAbandonedFiles(project);
}

void ReadPublished(schema::Project const& project, std::vector<fs::path> const& outputs, std::function<void()> const& read)
{
    auto const started = std::chrono::steady_clock::now();
    auto const root = project.Checkpoints();
    for (;;)
    {
        std::exception_ptr failure;
        try
        {
            read();
            return;
        }
        catch (std::exception const&)
        {
            failure = std::current_exception();
        }
        std::error_code ignored;
        // Without a published generation there is no save to wait for, and no lock file to create.
        if (!fs::exists(root / Manifest, ignored) && !fs::exists(root / ReadyFolder, ignored)) std::rethrow_exception(failure);
        std::string refusal;
        try
        {
            WriterLock const writer(outputs);
            // No training is alive: what is published is final, and a save left halfway is finished here.
            if (!SaveInProgress(project))
            {
                read();
                return;
            }
            RecoverPublication(project);
            if (SaveInProgress(project)) std::rethrow_exception(failure);
            // Read without the lock: a training may start.
            continue;
        }
        catch (WriterLockHeld const&)
        {
            // Its next save, or the end of this one, leaves a complete generation.
        }
        catch (std::system_error const& error)
        {
            refusal = error.what();
        }
        if (std::chrono::steady_clock::now() - started >= (refusal.empty() ? ReadPatience : UnknownWriterPatience))
        {
            if (!refusal.empty() && fs::exists(root / ReadyFolder, ignored))
                throw std::runtime_error("the last save of the training was interrupted and " + root.string()
                    + " cannot be written to finish it (" + refusal + ")");
            std::rethrow_exception(failure);
        }
        std::this_thread::sleep_for(ReadPause);
    }
}

bool SaveInProgress(schema::Project const& project)
{
    std::error_code ignored;
    return fs::exists(project.Checkpoints() / ReadyFolder, ignored);
}

void PublishGeneration(schema::Project const& project, std::uint64_t update, std::string const& state,
    std::vector<double> const& weights, std::function<void(fs::path const&, fs::path const&)> const& save,
    std::vector<std::string> const& pendingCampaigns)
{
    CheckWeights(weights);
    artifacts::detail::ScopedPathLock const lock(project.root, "generation publication");
    RecoverPublicationUnlocked(project);
    auto const root = project.Checkpoints();
    auto const stage = root / ".publication-stage";
    fs::remove_all(stage);
    fs::create_directories(stage);
    save(stage / "training", stage / "policy");
    Json manifest{{"schema", Schema}, {"update", update}, {"state", state}, {"reward_weights", weights},
        {"destinations", Destinations(project)}, {"training_sha256", artifacts::Sha256OfFile(stage / "training")},
        {"policy_sha256", artifacts::Sha256OfFile(stage / "policy")}};
    WritePendingCampaigns(manifest, pendingCampaigns);
    Write(stage / Manifest, manifest);
    artifacts::RenameWhileHeld(stage, root / ReadyFolder);
    RecoverPublicationUnlocked(project, true);
}

void SetPendingCampaigns(schema::Project const& project, std::vector<std::string> const& pendingCampaigns)
{
    artifacts::detail::ScopedPathLock const lock(project.root, "generation publication");
    auto const file = project.Checkpoints() / Manifest;
    Json manifest = Read(file);
    WritePendingCampaigns(manifest, pendingCampaigns);
    Write(file, manifest);
}

std::optional<PublishedGeneration> ReadPublicationManifest(schema::Project const& project)
{
    auto const root = project.Checkpoints();
    if (fs::exists(root / ReadyFolder)) throw std::runtime_error("training generation publication in progress");
    if (!fs::exists(root / Manifest)) return std::nullopt;
    auto const record = Read(root / Manifest);
    if (fs::exists(root / ReadyFolder)) throw std::runtime_error("training generation publication in progress");
    if (record.at("destinations") != Destinations(project)) throw std::runtime_error("generation outputs have changed");
    return PublishedGeneration{CountOf<std::uint64_t>(record.at("update")),
        record.at("training_sha256").get<std::string>(), record.at("policy_sha256").get<std::string>(), record.at("state").get<std::string>(),
        record.at("reward_weights").get<std::vector<double>>(),
        record.value(PendingCampaigns, std::vector<std::string>{})};
}

std::optional<PublishedGeneration> VerifyPublication(schema::Project const& project)
{
    auto generation = ReadPublicationManifest(project);
    if (!generation) return std::nullopt;
    CheckFile(project.LatestCheckpoint(), generation->trainingDigest);
    CheckFile(project.TrainingPolicy(), generation->policyDigest);
    auto const state = TrainingStateOfUpdate(ReadTrainingStates(project.Checkpoints()), generation->update);
    if (!state) throw std::runtime_error("no environment state of update " + std::to_string(generation->update));
    if (*state != generation->state) throw std::runtime_error("generation environment state mismatch");
    auto const confirmed = ReadPublicationManifest(project);
    if (!confirmed || !SameGeneration(*generation, *confirmed))
        throw std::runtime_error("training generation changed while it was being verified");
    return generation;
}

} // namespace ppokit::runtime
