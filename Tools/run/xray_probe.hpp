// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tools/xray_probe.hpp
 * @brief The decision X-ray probe of ppokit-run: a host-side shadow of the policy a network
 *        DLL plays, which tells what the DLL does not (distribution, value, critic input).
 * @details The network ABI returns the action of a policy and nothing else. The probe builds,
 * from the same task.json, network.json and training settings, the learner the shared graph
 * module builds (graph::GraphLearnerCore for one agent, graph::TeamGraphLearner for a team),
 * loads the same policy file and runs it on the same observations. For each decision it gives
 * the parameters of the action distribution (Gaussian means and log standard deviations,
 * Bernoulli logits, categorical logits), its own deterministic action and, when a training
 * artifact of the same actor is given, the critic's value V(s) in the unit of the returns
 * (the critic output is de-normalized when training.json normalizes the value targets).
 *
 * The runner calls it twice per step, beside its own calls:
 *
 * @code
 * probe.StartEpisode(episode);                                   // once per episode
 * actor.Act(signals);                                            // the DLL decides
 * probe.Decide(signals.current.data(), signals.currentAvailable.data(), signals.action.data());
 * end = signals.Step(environment, observers);
 * probe.Close(signals.rewards.data(), signals.channels.data(), end,
 *     signals.observation.data(), signals.available.data());
 * @endcode
 *
 * With a writer attached (RecordTo) every Close appends one record of ppokit.xray/1
 * (ppokit/view/xray.hpp), and the Close that ends an episode appends its terminal record, so
 * record i of the file is the decision made in the state replay frame i shows.
 *
 * Self-check: Verified() tells whether the shadow's deterministic action was, bit for bit, the
 * action really taken at every decision. It only means something in deterministic play
 * (eval, play): a sampled action never equals the mode.
 *
 * Limits of version 1, told by the header flags (`recurrent`, `has_value`, `has_critic_input`):
 * - networks with memory (a gru block): the shadow follows the episode with its own memory,
 *   cleared by StartEpisode, so the distribution and the action are still exact; but the
 *   value of a critic with memory (one agent) and the value and critic input of a team whose
 *   actor has a memory are not computed (peeking them would have to move a memory);
 * - without a training artifact, or with one of another generation than the policy file
 *   (another update or run, as their headers tell, or another actor), there is no value: a
 *   policy artifact holds the actor alone;
 * - only the PPOKit graph backends: a native network DLL has no shadow (XrayBackendSupported).
 */
#pragma once

#include "ppokit/core/ppo_settings.hpp"
#include "ppokit/runtime/rollout.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "ppokit/view/xray.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace ppokit::schema {
struct Project;
}

namespace ppokit::tools {

/** @brief Candidate critic checkpoint for recording and audit. The probe verifies its generation. */
std::filesystem::path TrainingArtifactFor(schema::Project const& project, std::filesystem::path const& policyFile);

/**
 * @brief ValueNote() of a policy whose training artifact is of another generation (another
 *        update or run in their headers, or another actor): a snapshot of the learning
 *        history, whose folder keeps the actor alone, probed with the LATEST training checkpoint.
 */
inline constexpr char XrayOtherGenerationNote[] =
    "the training artifact is of another generation than the policy file (another update, run or actor)";

/** @brief What the probe is built from: the loaded project and the files of the policy. */
struct XrayProbeSetup final
{
    /** @brief task.json of the project; must outlive the constructor only. */
    schema::TaskSchema const* task = nullptr;
    /** @brief network.json of the project, read against `task`. */
    schema::BlockGraphSchema const* graphs = nullptr;
    /** @brief PPO settings of training.json (defaults without one), as the network DLL reads them. */
    core::PpoSettings settings;
    /** @brief training.json "sequence_length" (TrainingPlan::ppo.SequenceLength()); used by networks with memory. */
    std::size_t sequenceLength = DefaultSequenceLength;
    /** @brief The policy file the network DLL plays. */
    std::filesystem::path policyFile;
    /** @brief False for an algorithm that trains no critic (DQN): no value is looked for. */
    bool trainsCritic = true;
    /** @brief Whether the reason is imitation, which needs none, rather than DQN, whose actor gives the values. */
    bool imitates = false;
    /**
     * @brief The training artifact of the same generation (LATEST training.ppokit), for V(s);
     *        empty when there is none. One that does not load, or is of another generation
     *        than the policy file (update, run or actor), gives no value (ValueNote says why).
     */
    std::filesystem::path trainingFile;

    /** @brief graph::GraphLearnerCore::DefaultSequenceLength. */
    static constexpr std::size_t DefaultSequenceLength = 16;
};

/**
 * @brief Whether a network DLL of this backend (PpokitNetworkInfo::backend) has a shadow.
 * @return True for the PPOKit graph backends; false for a native backend ("X-ray unavailable").
 */
bool XrayBackendSupported(std::string_view backend) noexcept;

/** @brief The shadow of a played policy; see the file comment. Not thread-safe. */
class XrayProbe final
{
public:
    /**
     * @brief Builds the shadow learner and loads the policy (and the training artifact).
     * @throws std::invalid_argument for a setup without task or graphs; std::runtime_error,
     *         artifacts::ArtifactMismatch or schema errors when the policy file does not fit
     *         the project (the messages of the learners).
     */
    explicit XrayProbe(XrayProbeSetup const& setup);
    ~XrayProbe();
    XrayProbe(XrayProbe const&) = delete;
    XrayProbe& operator=(XrayProbe const&) = delete;

    /** @brief The header of the files this probe writes (`verified` false until Finish). */
    view::XrayHeader const& Header() const noexcept;
    /** @brief Where each field is in a row of Rows(). */
    view::XrayLayout const& Layout() const noexcept;
    /** @brief Why Header().hasValue is false, in words; empty when the value is recorded. */
    std::string const& ValueNote() const noexcept;

    /**
     * @brief Records are appended to `writer` from now on (null: none). The writer must have
     *        been opened with Header() and outlive the probe's calls.
     */
    void RecordTo(view::XrayWriter* writer) noexcept;

    /**
     * @brief An episode starts: the shadow forgets its memory and the team of the previous one.
     * @param episode Number written in the records: the episode number of the replay.
     * @throws std::logic_error when the previous step has no Close yet.
     */
    void StartEpisode(std::uint32_t episode);

    /**
     * @brief Shadows one decision: runs the shadow on the observations the DLL acted on.
     * @param observations agentCapacity rows of observations (the state the action was chosen in).
     * @param available Per agent row: non-zero when the agent acts; null when all do.
     * @param actionTaken agentCapacity rows: the action the DLL returned for these observations.
     * @throws std::logic_error without StartEpisode, or when the previous Decide has no Close.
     * @throws std::runtime_error, std::invalid_argument as the learners (non-finite values...).
     */
    void Decide(float const* observations, std::uint8_t const* available, float const* actionTaken);

    /**
     * @brief Closes the step of the last Decide with what the environment returned, and
     *        writes its record; at the end of an episode, also the terminal record.
     * @param rewards One reward per agent row.
     * @param channels Per agent row, the value of each reward channel; null without channels.
     * @param end How the step ended.
     * @param finalObservations, finalAvailable The state the step led to, read only when it
     *        ended the episode: the terminal record holds it and, after a truncation, its
     *        value. Null: the terminal record is empty.
     * @throws std::logic_error without a pending Decide; std::runtime_error when the file can
     *         no longer be written.
     */
    void Close(double const* rewards, double const* channels, runtime::StepEnd end,
        float const* finalObservations = nullptr, std::uint8_t const* finalAvailable = nullptr);

    /**
     * @brief True when at least one decision was shadowed and the shadow's deterministic
     *        action equalled the action taken, bit for bit, at every one of them.
     */
    bool Verified() const noexcept;
    /** @brief Decisions shadowed, and those whose action differed from the shadow's. */
    std::uint64_t Decisions() const noexcept;
    std::uint64_t Mismatches() const noexcept;

    /** @brief Writes Verified() in the header of the attached writer. @return False without one or on failure. */
    bool Finish();

    /**
     * @brief The rows of the last decision, as its record holds them (Layout()): complete
     *        after Close, without rewards between Decide and Close.
     */
    float const* Rows() const noexcept;
    /** @brief Terminal rows immediately after an episode-ending Close, including truncated values. */
    float const* FinalRows() const noexcept;
    /** @brief The shadow's deterministic action of the last decision, agentCapacity rows. */
    float const* ShadowActions() const noexcept;

private:
    class State;
    std::unique_ptr<State> state_;
};

} // namespace ppokit::tools
