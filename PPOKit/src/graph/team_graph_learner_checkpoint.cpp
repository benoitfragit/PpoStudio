// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief MAPPO team learner: writing and reading its checkpoints.
 */
#include "ppokit/graph/team_graph_learner.hpp"

#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/graph/checkpoint_io.hpp"

#include <algorithm>
#include <fstream>
#include <locale>
#include <stdexcept>

namespace ppokit::graph {

void TeamGraphLearner::SaveTraining(std::filesystem::path const& path, artifacts::ArtifactIdentity const& identity)
{
    if (!trainer_.UpdateFailed())
    {
        RequireBoundary("save a training state");
    }
    Write(path, identity, artifacts::ArtifactKind::Training);
}

void TeamGraphLearner::SavePolicy(std::filesystem::path const& path, artifacts::ArtifactIdentity const& identity)
{
    Write(path, identity, artifacts::ArtifactKind::Policy);
}

artifacts::ArtifactHeader TeamGraphLearner::LoadTraining(
    std::filesystem::path const& path, artifacts::ArtifactIdentity const& expected)
{
    RequireBoundary("load a training state");
    artifacts::ArtifactHeader header = Read(path, expected, true);
    ClearMemory();
    return header;
}

artifacts::ArtifactHeader TeamGraphLearner::LoadPolicy(
    std::filesystem::path const& path, artifacts::ArtifactIdentity const& expected)
{
    artifacts::ArtifactHeader header = Read(path, expected, false);
    ClearMemory();
    return header;
}

void TeamGraphLearner::RequireBoundary(char const* operation) const
{
    if (!trainer_.AtUpdateBoundary())
    {
        throw std::logic_error(std::string("PPOKit team learner: ") + operation
            + " requires an update boundary (an empty rollout)");
    }
}

std::mt19937 const& TeamGraphLearner::SavedGenerator() noexcept
{
    return trainer_.UpdateFailed() ? randomAtLastUpdate_ : random_.Engine();
}

void TeamGraphLearner::Write(std::filesystem::path const& path, artifacts::ArtifactIdentity const& identity,
    artifacts::ArtifactKind kind)
{
    artifacts::ArtifactHeader header;
    header.kind = kind;
    header.identity = identity;
    header.updates = updates_;
    header.seed = seed_;
    header.created = artifacts::UtcNow();
    bool const training = kind == artifacts::ArtifactKind::Training;
    artifacts::WriteFileAtomically(
        path,
        [&](std::ostream& out) {
            out << artifacts::HeaderLine(header);
            checkpoint::WriteTensors(out, "actor", models_.Actor().Parameters());
            if (models_.ObservationStatistics().Running())
            {
                // The policy reads its observations through them: they belong to the policy too.
                checkpoint::WriteStatistics(out, "observation_statistics", models_.ObservationStatistics().Moments());
            }
            if (!training)
            {
                return;
            }
            checkpoint::WriteTensors(out, "critic", models_.Critic().Parameters());
            checkpoint::WriteAdam(out, "actor_adam", models_.ActorOptimizer().Save());
            checkpoint::WriteAdam(out, "critic_adam", models_.CriticOptimizer().Save());
            checkpoint::WriteRandomState(out, SavedGenerator());
            WriteStabilization(out);
        },
        artifacts::AtomicWriteOptions{}, "PPOKit team learner checkpoint");
}

artifacts::ArtifactHeader TeamGraphLearner::Read(
    std::filesystem::path const& path, artifacts::ArtifactIdentity const& expected, bool training)
{
    std::string const source = path.filename().string();
    std::ifstream in(path, std::ios::binary);
    if (!in)
    {
        throw std::runtime_error(source + ": cannot open the checkpoint");
    }
    in.imbue(std::locale::classic());
    artifacts::ArtifactHeader const header = artifacts::ReadCompatibleHeader(in, expected, source, training);
    // Everything is read before anything is applied: a damaged file leaves the learner as it was.
    std::vector<Parameter*> const actorParameters = models_.Actor().Parameters();
    checkpoint::Tensors const actor =
        checkpoint::ReadTensors(in, "actor", checkpoint::SizesOf(actorParameters), source);
    // Present exactly when the task normalizes with running statistics (part of the identity checked above).
    core::ObservationNormalizer const& normalizer = models_.ObservationStatistics();
    std::vector<core::RunningMoments> const observationStatistics = normalizer.Running()
        ? checkpoint::ReadStatistics(in, "observation_statistics", normalizer.Moments().size(), source)
        : std::vector<core::RunningMoments>{};
    if (!training)
    {
        if (header.kind == artifacts::ArtifactKind::Policy)
        {
            artifacts::RequirePayloadEnd(in, source);
        }
        RestoreObservationStatistics(observationStatistics, source);
        checkpoint::Apply(actor, actorParameters);
        return header;
    }
    std::vector<Parameter*> const criticParameters = models_.Critic().Parameters();
    checkpoint::Tensors const critic =
        checkpoint::ReadTensors(in, "critic", checkpoint::SizesOf(criticParameters), source);
    Adam::State actorState = checkpoint::ReadAdam(in, "actor_adam", actorParameters, source);
    Adam::State criticState = checkpoint::ReadAdam(in, "critic_adam", criticParameters, source);
    std::mt19937 const engine = checkpoint::ReadRandomState(in, source);
    Stabilization const stabilization = ReadStabilization(in, source);
    models_.ActorOptimizer().ValidateState(actorState);
    models_.CriticOptimizer().ValidateState(criticState);
    RestoreObservationStatistics(observationStatistics, source);
    checkpoint::Apply(actor, actorParameters);
    checkpoint::Apply(critic, criticParameters);
    models_.ActorOptimizer().Restore(std::move(actorState));
    models_.CriticOptimizer().Restore(std::move(criticState));
    random_.Engine() = engine;
    randomAtLastUpdate_ = engine;
    seed_ = header.seed;
    updates_ = header.updates;
    trainer_.ResumeSchedules(updates_);
    ApplyStabilization(stabilization);
    return header;
}

void TeamGraphLearner::RestoreObservationStatistics(std::vector<core::RunningMoments> const& statistics,
    std::string const& source)
{
    if (!models_.ObservationStatistics().Running())
    {
        return;
    }
    try
    {
        models_.RestoreObservationStatistics(statistics);
    }
    catch (std::invalid_argument const& failure)
    {
        throw std::runtime_error(source + ": damaged checkpoint: " + failure.what());
    }
}

void TeamGraphLearner::WriteStabilization(std::ostream& out) const
{
    if (trainer_.ValueStatistics().Enabled())
    {
        checkpoint::WriteStatistics(out, "value_statistics", {trainer_.ValueStatistics().Moments()});
    }
    if (schedule_.learningRateSchedule == core::LearningRateSchedule::KlAdaptive)
    {
        checkpoint::WriteNumber(out, "actor_learning_rate", models_.Optimization().actorLearningRate);
    }
    if (EnvironmentRandom().Enabled())
    {
        checkpoint::WriteEnvironmentRandom(
            out, trainer_.UpdateFailed() ? EnvironmentRandom().AtLastUpdate() : EnvironmentRandom().Current());
    }
}

TeamGraphLearner::Stabilization TeamGraphLearner::ReadStabilization(std::istream& in, std::string const& source) const
{
    Stabilization read;
    while (std::optional<std::string> const label = checkpoint::ReadOptionalLabel(in))
    {
        if (*label == "value_statistics" && !read.valueStatistics)
        {
            read.valueStatistics = checkpoint::ReadStatisticsAfterLabel(in, "value_statistics", 1, source).front();
        }
        else if (*label == "actor_learning_rate" && !read.actorLearningRate)
        {
            read.actorLearningRate = checkpoint::ReadNumber(in, "actor_learning_rate", source);
        }
        else if (*label == "environment_rng" && read.environmentRandom.empty())
        {
            read.environmentRandom = checkpoint::ReadEnvironmentRandomAfterLabel(in, source);
        }
        else
        {
            throw std::runtime_error(source + ": damaged checkpoint: unexpected section '" + *label + "'");
        }
    }
    artifacts::RequirePayloadEnd(in, source);
    if (!read.environmentRandom.empty() && !EnvironmentRandom().Enabled())
    {
        checkpoint::RefuseEnvironmentRandom(source);
    }
    if (read.valueStatistics && !trainer_.ValueStatistics().Enabled())
    {
        throw std::runtime_error(source + ": its critic learned normalized values (value_normalization "
                                          "\"running\"); training.json no longer normalizes them");
    }
    return read;
}

void TeamGraphLearner::ApplyStabilization(Stabilization const& read)
{
    if (EnvironmentRandom().Enabled())
    {
        random_.Environments().Restore(read.environmentRandom, seed_, updates_, environments_);
    }
    trainer_.ValueStatistics().Restore(read.valueStatistics.value_or(core::RunningMoments{}));
    if (schedule_.learningRateSchedule == core::LearningRateSchedule::KlAdaptive)
    {
        double const rate = read.actorLearningRate.value_or(schedule_.actorLearningRate);
        models_.SetActorLearningRate(
            std::clamp(rate, schedule_.minimumActorLearningRate, schedule_.maximumActorLearningRate));
    }
}

} // namespace ppokit::graph
