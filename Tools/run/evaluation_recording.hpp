// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief What `eval` and `timeline` record of the episodes they play: the replay, and the X-ray beside it.
 */
#pragma once

#include "run_setup.hpp"
#include "xray_probe.hpp"
#include "ppokit/view/replay.hpp"
#include "ppokit/view/xray.hpp"

#include <filesystem>
#include <memory>

namespace ppokit::tools {

/**
 * @brief A recorder of world frames at `file`: one port per world group of task.json, named
 *        as the group (ppokit/view/replay.hpp).
 * @param setup Project whose task declares the world.
 * @param file Replay file to write; its folder is created.
 * @return The recorder; null when the task has no world section: there is nothing to record.
 */
std::unique_ptr<view::ReplayWriter> OpenReplayAt(RunSetup const& setup, std::filesystem::path const& file);

/** @brief The decision X-ray of one replay: the shadow of the played policy and the file it fills. */
struct XrayRecording final
{
    std::unique_ptr<view::XrayWriter> file;
    std::unique_ptr<XrayProbe> probe;

    /** @brief The probe PlayCampaign records with; null when there is no X-ray. */
    XrayProbe* Probe() const noexcept { return probe.get(); }
};

/**
 * @brief Opens the decision X-ray recorded beside a replay (view::XrayPathFor).
 * @param setup Project, task and libraries.
 * @param asked Whether --xray was given.
 * @param policyFile The policy the network library plays.
 * @param replayFile The replay being recorded; null replay (a task without world): no X-ray.
 * @param announceValue Whether a recording without value says why at once; the timeline says
 *        it once for all its snapshots (TimelineValueNotes).
 * @return The recording; empty when none was asked or when the networks have no shadow (a
 *         network library that is not a PPOKit graph backend, or a policy file the shadow
 *         cannot load): the reason is printed and the evaluation goes on without X-ray.
 * @details Without X-ray, the sidecar of a former recording is removed: it would describe
 * other frames than the replay written now.
 */
XrayRecording OpenXray(RunSetup const& setup, bool asked, std::filesystem::path const& policyFile, std::filesystem::path const& replayFile,
    bool announceValue = true);

/**
 * @brief Ends an X-ray: writes whether the shadow played, bit for bit, what the library played.
 * @param replayFile The replay it belongs to, where the user finds it: only named, never opened.
 * @throws std::runtime_error when the file can no longer be written.
 */
void FinishXray(XrayRecording const& recording, std::filesystem::path const& replayFile);

} // namespace ppokit::tools
