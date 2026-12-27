// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/editor/algorithm_readiness.hpp
 * @brief What keeps a project from training with the algorithm it chose, and the repairs the studio offers (no GUI).
 * @details SAC asks three things of a project that PPO does not: every continuous action mapped with "tanh", a
 * log-std computed from the state, and a critic that reads the action. Each missing one is a problem with a
 * repair: of task.json for the first (task_actions.hpp), of the graph document for the two others, so that the
 * Network page undoes them and writes them only when the user saves. The task is read as JSON text, not as a
 * parsed schema, for the keys that only training reads.
 */
#pragma once

#include "ppokit/editor/algorithm_catalog.hpp"
#include "ppokit/editor/graph_document.hpp"
#include "ppokit/editor/imitation_progress.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ppokit::editor {

/** @brief What repairs a problem; None when the user has to do it. */
enum class ReadinessFix : std::uint8_t
{
    None,
    /** @brief Every continuous action of task.json mapped with "tanh" (SaveActionMap). */
    TanhActions,
    /** @brief The Gaussian head computes its log-std from the state (UseStateLogStd). */
    StateLogStd,
    /** @brief An input reading the action joins the critic (AddCriticAction). */
    CriticAction,
    /** @brief The inputs reading the action leave the critic (RemoveCriticAction). */
    NoCriticAction,
    /** @brief The teacher of the environment plays and is recorded: demonstrations to learn from (ppokit-run demonstrate). */
    RecordTeacher,
    /** @brief The curriculum of the project is switched off: its stages are kept. */
    CurriculumOff,
    /** @brief The next Train starts from scratch: the former run is archived. */
    StartFresh,
};

/** @brief One thing to change before training. */
struct ReadinessProblem final
{
    ReadinessFix fix = ReadinessFix::None;
    /** @brief One short line. */
    std::string summary;
    /** @brief Why, or what to do by hand: shown on demand. */
    std::string detail;
};

/**
 * @brief The problems of a project for `algorithm` (null: PPO or MAPPO), most fundamental first.
 * @param task The parsed task.
 * @param taskText Text of task.json, for the keys of its actions.
 * @param network The network as edited, or null when the program builds it itself.
 * @param shown The demonstrations of the project, when the algorithm is imitation.
 */
std::vector<ReadinessProblem> ReadinessProblems(AlgorithmEntry const* algorithm, schema::TaskSchema const& task,
    std::string_view taskText, GraphDocument const* network, DemonstrationSummary const* shown = nullptr);

/** @brief How the next Train starts, for LaunchProblems. */
struct NextTraining final
{
    /** @brief The curriculum of the project is on. */
    bool curriculum = false;
    /** @brief The agent it would continue was trained by this algorithm (AlgorithmOfCheckpoint); empty: none, or not known. */
    std::string continues;
};

/** @brief What would make the next Train of `algorithm` (null: PPO or MAPPO) stop at once, whatever the task and the network. */
std::vector<ReadinessProblem> LaunchProblems(AlgorithmEntry const* algorithm, NextTraining const& next);

/** @brief Every Gaussian head of the actor computes its log-std from the state, in one undo step. */
void UseStateLogStd(GraphDocument& network);

/** @brief Why an input reading the action cannot be wired into the critic without guessing; empty when it can. */
std::string CriticActionRefusal(GraphDocument const& network);

/**
 * @brief Adds an input reading the action to the critic and connects it, in one undo step: to the port of its only
 * concatenation, or through a new one before the block its only input feeds.
 * @throws std::runtime_error with CriticActionRefusal when the shape of the critic does not allow it.
 */
void AddCriticAction(GraphDocument& network);

/** @brief Removes the inputs reading the action, and the concatenation left with one wire, in one undo step. */
void RemoveCriticAction(GraphDocument& network);

/** @brief Whether an input of the critic reads "action" or "action.<group>". */
bool CriticReadsAction(GraphDocument const& network);

} // namespace ppokit::editor
