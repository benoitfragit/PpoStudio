// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Makes a checkpoint of another environment the starting point of a project.
 */
#include "transfer_command.hpp"

#include "actors.hpp"
#include "trainee.hpp"
#include "ppokit/artifacts/artifact.hpp"
#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/runtime/writer_lock.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace ppokit::tools {

namespace fs = std::filesystem;

int Transfer(RunSetup const& setup, Options const& options)
{
    fs::path const source = options.from.is_absolute() ? options.from : fs::current_path() / options.from;
    artifacts::ArtifactHeader const header = artifacts::ReadArtifactHeader(source);
    bool const training = header.kind == artifacts::ArtifactKind::Training;
    fs::path const target = training ? setup.project.LatestCheckpoint() : setup.project.Policy();
    runtime::WriterLock const writer({target, setup.project.Checkpoints() / "generation.json"});
    if (fs::exists(target) || fs::exists(setup.project.Checkpoints() / ".publication-ready"))
        throw std::runtime_error("nothing is overwritten: transfer destination is already in use: " + target.string());
    std::string const& contract = setup.task.contract;
    artifacts::RetargetArtifact(source, target, contract);
    try
    {
        if (training)
        {
            CreateTrainee(setup)->Load(target);
        }
        else
        {
            OpenActor(setup, target, artifacts::Sha256OfFile(target));
        }
    }
    catch (...)
    {
        std::error_code ignored;
        fs::remove(target, ignored);
        throw;
    }
    std::cout << "Transferred " << source.string() << " (" << artifacts::ArtifactKindName(header.kind) << ", update "
              << header.updates << ", environment '" << header.identity.contract << "') to " << target.string()
              << " for the environment '" << contract << "'.\n";
    if (!training && !fs::exists(setup.project.LatestCheckpoint()))
        std::cout << "A policy file holds the actor alone: play and eval use it, but the next train starts from zero. "
                     "To train on from that agent, transfer its training checkpoint (latest.ppokit) instead.\n";
    return 0;
}

} // namespace ppokit::tools
