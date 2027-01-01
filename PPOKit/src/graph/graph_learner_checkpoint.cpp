// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief PPO learner on block graphs: writing and reading its checkpoints.
 */
#include "ppokit/graph/graph_learner.hpp"

#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/graph/checkpoint_io.hpp"

#include <algorithm>
#include <fstream>
#include <locale>
#include <stdexcept>
#include <utility>

namespace ppokit::graph {

void GraphLearnerCore::SaveTraining(std::filesystem::path const& path, artifacts::ArtifactIdentity const& identity)
{
    Write(path, identity, artifacts::ArtifactKind::Training);
}

void GraphLearnerCore::SavePolicy(std::filesystem::path const& path, artifacts::ArtifactIdentity const& identity)
{
    Write(path, identity, artifacts::ArtifactKind::Policy);
}

artifacts::ArtifactHeader GraphLearnerCore::LoadTraining(
    std::filesystem::path const& path, artifacts::ArtifactIdentity const& expected)
{
    ForgetKeptValues();
    artifacts::ArtifactHeader header = Read(path, expected, true);
    StartEpisodes();
    return header;
}

artifacts::ArtifactHeader GraphLearnerCore::LoadPolicy(
    std::filesystem::path const& path, artifacts::ArtifactIdentity const& expected)
{
    ForgetKeptValues();
    artifacts::ArtifactHeader header = Read(path, expected, false);
    StartEpisodes();
    return header;
}

void GraphLearnerCore::WriteStabilization(std::ostream& out) const
{
    if (valueNormalizer_.Enabled())
    {
        checkpoint::WriteStatistics(out, "value_statistics", {valueNormalizer_.Moments()});
    }
    if (settings_.learningRateSchedule == core::LearningRateSchedule::KlAdaptive)
    {
        checkpoint::WriteNumber(out, "actor_learning_rate", actorLearningRate_);
    }
    if (environmentRandom_.Enabled())
    {
        checkpoint::WriteEnvironmentRandom(
            out, updateFailed_ ? environmentRandom_.AtLastUpdate() : environmentRandom_.Current());
    }
}

GraphLearnerCore::Stabilization GraphLearnerCore::ReadStabilization(std::istream& in, std::string const& source) const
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
    if (!read.environmentRandom.empty() && !environmentRandom_.Enabled())
    {
        checkpoint::RefuseEnvironmentRandom(source);
    }
    if (read.valueStatistics && !valueNormalizer_.Enabled())
    {
        throw std::runtime_error(source + ": its critic learned normalized values (value_normalization "
                                          "\"running\"); training.json no longer normalizes them");
    }
    return read;
}

void GraphLearnerCore::RestoreObservationStatistics(std::vector<core::RunningMoments> const& statistics,
    std::string const& source)
{
    if (!observationNormalizer_.Running())
    {
        return;
    }
    try
    {
        observationNormalizer_.Restore(statistics);
    }
    catch (std::invalid_argument const& failure)
    {
        throw std::runtime_error(source + ": damaged checkpoint: " + failure.what());
    }
    ForgetKeptValues();
}

void GraphLearnerCore::ApplyStabilization(Stabilization const& read)
{
    if (environmentRandom_.Enabled())
    {
        environmentRandom_.Restore(read.environmentRandom, settings_.seed, updates_, Environments());
    }
    valueNormalizer_.Restore(read.valueStatistics.value_or(core::RunningMoments{}));
    if (settings_.learningRateSchedule == core::LearningRateSchedule::KlAdaptive)
    {
        double const rate = read.actorLearningRate.value_or(settings_.actorLearningRate);
        SetActorLearningRate(std::clamp(rate, settings_.minimumActorLearningRate, settings_.maximumActorLearningRate));
    }
}

void GraphLearnerCore::Write(std::filesystem::path const& path, artifacts::ArtifactIdentity const& identity,
    artifacts::ArtifactKind kind)
{
    artifacts::ArtifactHeader header;
    header.kind = kind;
    header.identity = identity;
    header.updates = updates_;
    header.seed = settings_.seed;
    header.created = artifacts::UtcNow();
    bool const training = kind == artifacts::ArtifactKind::Training;
    artifacts::WriteFileAtomically(
        path,
        [&](std::ostream& out) {
            out << artifacts::HeaderLine(header);
            checkpoint::WriteTensors(out, "actor", actor_.Parameters());
            if (observationNormalizer_.Running())
            {
                // The policy reads its observations through them: they belong to the policy too.
                checkpoint::WriteStatistics(out, "observation_statistics", observationNormalizer_.Moments());
            }
            if (!training)
            {
                return;
            }
            checkpoint::WriteTensors(out, "critic", critic_.Parameters());
            if (Joint())
            {
                checkpoint::WriteAdam(out, "adam", jointOptimizer_->Save());
                checkpoint::WriteRandomState(out, SavedGenerator());
                WriteStabilization(out);
                return;
            }
            checkpoint::WriteAdam(out, "actor_adam", actorOptimizer_->Save());
            checkpoint::WriteAdam(out, "critic_adam", criticOptimizer_->Save());
            checkpoint::WriteRandomState(out, SavedGenerator());
            WriteStabilization(out);
        },
        artifacts::AtomicWriteOptions{}, "PPOKit graph learner checkpoint");
}

artifacts::ArtifactHeader GraphLearnerCore::Read(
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
    std::vector<Parameter*> const actorParameters = actor_.Parameters();
    checkpoint::Tensors const actor =
        checkpoint::ReadTensors(in, "actor", checkpoint::SizesOf(actorParameters), source);
    // Present exactly when the task normalizes with running statistics: the task's
    // "normalize" is part of the identity the header was checked against.
    std::vector<core::RunningMoments> const observationStatistics = observationNormalizer_.Running()
        ? checkpoint::ReadStatistics(in, "observation_statistics", observationNormalizer_.Moments().size(), source)
        : std::vector<core::RunningMoments>{};
    if (!training)
    {
        if (header.kind == artifacts::ArtifactKind::Policy)
        {
            artifacts::RequirePayloadEnd(in, source);
        }
        RestoreObservationStatistics(observationStatistics, source);
        checkpoint::Apply(actor, actorParameters);
        CopySharedValues();
        return header;
    }
    std::vector<Parameter*> const criticParameters = critic_.Parameters();
    checkpoint::Tensors const critic =
        checkpoint::ReadTensors(in, "critic", checkpoint::SizesOf(criticParameters), source);
    if (Joint())
    {
        Adam::State state = checkpoint::ReadAdam(in, "adam", JointParameters(), source);
        std::mt19937 const rng = checkpoint::ReadRandomState(in, source);
        Stabilization const stabilization = ReadStabilization(in, source);
        jointOptimizer_->ValidateState(state);
        RestoreObservationStatistics(observationStatistics, source);
        checkpoint::Apply(actor, actorParameters);
        checkpoint::Apply(critic, criticParameters);
        CopySharedValues();
        jointOptimizer_->Restore(std::move(state));
        RestoreGenerator(rng);
        settings_.seed = header.seed;
        updates_ = header.updates;
        ApplyStabilization(stabilization);
        return header;
    }
    Adam::State actorState = checkpoint::ReadAdam(in, "actor_adam", actorParameters, source);
    Adam::State criticState = checkpoint::ReadAdam(in, "critic_adam", criticParameters, source);
    std::mt19937 const rng = checkpoint::ReadRandomState(in, source);
    Stabilization const stabilization = ReadStabilization(in, source);
    actorOptimizer_->ValidateState(actorState);
    criticOptimizer_->ValidateState(criticState);
    RestoreObservationStatistics(observationStatistics, source);
    checkpoint::Apply(actor, actorParameters);
    checkpoint::Apply(critic, criticParameters);
    actorOptimizer_->Restore(std::move(actorState));
    criticOptimizer_->Restore(std::move(criticState));
    RestoreGenerator(rng);
    settings_.seed = header.seed;
    updates_ = header.updates;
    ApplyStabilization(stabilization);
    return header;
}

void GraphLearnerCore::RestoreGenerator(std::mt19937 const& engine) noexcept
{
    rng_ = engine;
    randomAtLastUpdate_ = engine;
    updateFailed_ = false;
}

} // namespace ppokit::graph
