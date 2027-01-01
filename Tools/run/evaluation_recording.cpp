// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Opens the replay and the X-ray of a campaign.
 */
#include "evaluation_recording.hpp"

#include "ppokit/network/network_library.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "ppokit/schema/train_schema.hpp"

#include <cstdint>
#include <exception>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ppokit::tools {

namespace fs = std::filesystem;

namespace {

/** @brief What the probe of `policyFile` is built from. */
tools::XrayProbeSetup XrayProbeSetupFor(RunSetup const& setup, fs::path const& policyFile)
{
    tools::XrayProbeSetup probe;
    probe.task = &setup.task;
    probe.graphs = &setup.graphs;
    probe.settings = setup.settings;
    probe.sequenceLength = setup.sequenceLength;
    probe.trainsCritic = setup.plan.TrainsCritic();
    probe.imitates = setup.plan.Imitates();
    probe.policyFile = policyFile;
    probe.trainingFile = tools::TrainingArtifactFor(setup.project, policyFile);
    return probe;
}

/** @brief Tells why a replay has no X-ray and removes the X-ray of a former recording of it. */
XrayRecording XrayUnavailable(fs::path const& sidecar, std::string const& reason)
{
    std::cout << "X-ray unavailable: " << reason << std::endl;
    fs::remove(sidecar);
    return {};
}

} // namespace

std::unique_ptr<view::ReplayWriter> OpenReplayAt(RunSetup const& setup, fs::path const& file)
{
    if (!setup.task.world) return nullptr;
    std::vector<view::ReplayGroup> groups;
    for (schema::ObservationGroup const& group : setup.task.world->groups)
        groups.push_back({group.name, static_cast<std::uint32_t>(group.Size()), group.offset});
    fs::create_directories(file.parent_path());
    return std::make_unique<view::ReplayWriter>(file, std::move(groups), setup.task.world->size,
        setup.environment->Info().agentCapacity);
}

XrayRecording OpenXray(RunSetup const& setup, bool asked, fs::path const& policyFile, fs::path const& replayFile,
    bool announceValue)
{
    fs::path const sidecar = view::XrayPathFor(replayFile);
    if (!asked)
    {
        fs::remove(sidecar);
        return {};
    }
    if (!tools::XrayBackendSupported(setup.network->Info().backend))
        return XrayUnavailable(sidecar, "the network library is not a PPOKit graph backend");
    XrayRecording recording;
    try
    {
        recording.probe = std::make_unique<tools::XrayProbe>(XrayProbeSetupFor(setup, policyFile));
    }
    catch (std::exception const& failure)
    {
        return XrayUnavailable(sidecar, failure.what());
    }
    recording.file = std::make_unique<view::XrayWriter>(sidecar, recording.probe->Header());
    recording.probe->RecordTo(recording.file.get());
    if (announceValue && !recording.probe->Header().hasValue)
        std::cout << "X-ray without value: " << recording.probe->ValueNote() << std::endl;
    return recording;
}

void FinishXray(XrayRecording const& recording, fs::path const& replayFile)
{
    if (!recording.probe) return;
    if (!recording.probe->Finish()) throw std::runtime_error("the X-ray file can no longer be written");
    std::cout << "X-ray of " << recording.file->Records() << " records ("
              << (recording.probe->Verified() ? "verified" : "NOT verified")
              << "): " << view::XrayPathFor(replayFile).string() << std::endl;
}

} // namespace ppokit::tools
