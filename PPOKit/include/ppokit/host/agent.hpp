// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/host/agent.hpp
 * @brief An agent that learns inside a program that keeps its own loop.
 * @details ppokit-run drives an environment library: it owns the loop. Here the program owns
 * it (a game, a simulator, a robot) and calls the agent once before each step and once after:
 *
 * @code
 * ppokit::host::AgentOptions options;
 * options.project = "my_project";                                  // task.json, network.json, training.json
 * options.control = ppokit::host::ControlArgument(argc, argv);     // the Studio, when it is there
 * ppokit::host::Agent agent(options);
 * while (gameRuns)
 * {
 *     agent.Act(game.Look().data(), keys.data());                  // instead of the keyboard
 *     game.Step(keys);
 *     agent.Learn(game.Rewards().data(), game.End(), game.Look().data());
 *     if (game.Over()) game.Restart();
 * }
 * @endcode
 *
 * The project folder is an ordinary PPOStudio project without environment library. The agent
 * writes in checkpoints/ what ppokit-run writes there (journal, LATEST, policy, published as
 * one generation), so the Studio draws its curves live, and a run resumes where it was saved.
 *
 * The loop never waits for the Studio: Pause and Stop hold the learning, not the program.
 * Meanwhile Act gives the best action the agent knows, and Learn ignores the step. Only an
 * update of the networks takes time, inside the Learn that fills the rollout.
 *
 * One agent and one trajectory: a team task, a training.json with several environments and
 * potential reward channels are refused with a message. Not thread-safe.
 */
#pragma once

#include "ppokit/runtime/step_end.hpp"
#ifndef PPOKIT_PUBLIC_ONLY
#include "ppokit/runtime/rollout.hpp" // 1.x programs may use the names it declares.
#endif

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace ppokit::host {

/** @brief How a step ended its episode: Running, Terminated (it really ended) or Truncated (time limit). */
using StepEnd = runtime::StepEnd;

/** @brief What the program chooses; everything else is in the project folder. */
struct AgentOptions final
{
    /** @brief Project folder: task.json, network.json and, optionally, training.json. */
    std::filesystem::path project = ".";
    /** @brief False to play with the saved policy only: nothing is learned nor written. */
    bool learn = true;
    /** @brief Continue the run saved in checkpoints/, if any. False archives it and starts from nothing. */
    bool resume = true;
    /** @brief Update at which the learning ends by itself; 0 for no limit. */
    std::uint64_t updates = 0;
    /** @brief Updates between two saves; 0 saves only when the learning ends or on Save(). */
    std::uint64_t saveEvery = 10;
    /** @brief Control address the Studio gives (ControlArgument); empty for a program on its own. Unused without `learn`. */
    std::string control;
};

/**
 * @brief The value of `--control` in a command line: what the Studio adds to Train when
 *        project.json has `"controlProtocol": "udp/1"`, and what its "Connect a terminal run" gives.
 * @return Empty when the argument is absent.
 * @throws std::invalid_argument for a `--control` without value.
 */
std::string ControlArgument(int argc, char const* const* argv);

/** @brief See the file comment. */
class Agent final
{
public:
    /**
     * @brief Reads the project, resumes its saved run if asked, and takes its checkpoints for writing.
     * @throws std::exception with the reason: an invalid file, a project this class does not
     *         support, checkpoints another training holds, no saved policy with `learn` false.
     */
    explicit Agent(AgentOptions const& options);
    /** @brief Saves nothing: call Finish() or Save() first to keep the last updates. */
    ~Agent();
    Agent(Agent const&) = delete;
    Agent& operator=(Agent const&) = delete;

    /** @brief Values Act reads: the observation of task.json. */
    std::size_t ObservationSize() const noexcept;
    /** @brief Values Act writes: the actions of task.json. */
    std::size_t ActionSize() const noexcept;
    /** @brief Values Learn reads: the reward channels of task.json, in order. */
    std::size_t RewardCount() const noexcept;

    /**
     * @brief Chooses the action of this step: tried at random around what is known while it
     *        learns, the best known action otherwise.
     * @param observation ObservationSize() values.
     * @param action Receives ActionSize() values. A continuous action is within its "bounds"
     *        when task.json says `"map": "clip"`; a yes/no action is 0 or 1; a choice is its number.
     * @throws std::logic_error when the previous action, still being learned, had no Learn.
     * @throws std::invalid_argument for an observation that is not finite.
     */
    void Act(float const* observation, float* action);

    /**
     * @brief What the step gave. Trains the networks when the rollout is full.
     * @param rewards RewardCount() raw values: the agent multiplies them by the weights in force.
     * @param end Whether the episode goes on. After an end the program starts another episode.
     * @param nextObservation What the program shows after the step, before it starts another episode.
     * @return True when the networks were updated.
     * @throws std::logic_error without a previous Act.
     * @throws std::invalid_argument for a reward or an observation that is not finite; the step is
     *         then not recorded and Learn may be called again.
     * @throws std::runtime_error when an update or a save fails. After a failed update the last
     *         good agent is saved, the learning is over and Act goes on with that agent.
     */
    bool Learn(double const* rewards, StepEnd end, float const* nextObservation);

    /** @brief True until the learning ends: Finish, the Stop of the Studio, or the `updates` option. */
    bool Learning() const noexcept;
    /** @brief True while the Studio holds the learning. The program goes on. */
    bool Paused() const noexcept;
    /** @brief Updates of the networks since the start of the run, those of a resumed run included. */
    std::uint64_t Updates() const noexcept;
    /** @brief Reward weights in force: the Studio changes them between two steps, in the order of task.json. */
    std::vector<double> const& RewardWeights() const noexcept;

    /** @brief Saves the agent now; steps collected since the last update are not part of it. */
    void Save();
    /**
     * @brief Ends the learning: saves the agent and frees the checkpoints. Act goes on with the
     *        best action. Does nothing when the learning is already over.
     */
    void Finish();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ppokit::host
