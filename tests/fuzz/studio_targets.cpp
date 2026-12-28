// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/fuzz/studio_targets.cpp
 * @brief The documents Studio opens, edits and undoes, and the results of the programs it reads.
 */
#include "fuzz_target.hpp"

#include "ppokit/editor/graph_document.hpp"
#include "ppokit/editor/loaded_model.hpp"
#include "ppokit/editor/reward_estimate.hpp"
#include "ppokit/editor/seed_trial.hpp"
#include "ppokit/editor/timeline_document.hpp"
#include "ppokit/editor/train_settings_document.hpp"
#include "ppokit/editor/tune_document.hpp"
#include "ppokit/eval/evaluation.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "ppokit/schema/train_schema.hpp"

#include <exception>
#include <sstream>

namespace ppokit::fuzz {
namespace {

/** @brief A network, then its layout: saved twice it is the same file, and an undo undoes. */
void EditNetwork(std::string const& content)
{
    static schema::TaskSchema const task = schema::LoadTaskSchema(Sources() / "examples/tanks/task.json");
    Parts const parts = Split(content);
    editor::GraphDocument document = editor::GraphDocument::Open(parts.first, parts.second);
    std::string const saved = document.GraphJson();
    (void)document.Validate(task);
    if (editor::GraphDocument::Open(saved, document.LayoutJson()).GraphJson() != saved) Broken("a network saved twice is the same file");
    for (editor::Network const network : {editor::Network::Actor, editor::Network::Critic})
    {
        if (document.At(network).nodes.empty()) continue;
        std::string const name = document.At(network).nodes.front().name;
        try
        {
            document.RemoveNode(network, name);
        }
        catch (std::exception const&)
        {
            continue;
        }
        document.Undo();
        if (document.GraphJson() != saved) Broken("undo puts the network back");
    }
}

void EditTraining(std::string const& content)
{
    editor::TrainSettingsDocument document = editor::TrainSettingsDocument::Open(content, "training.json");
    auto const before = document.ProbeEvery();
    document.SetProbeEvery(7);
    // What Studio writes, the training reads.
    try
    {
        (void)schema::ParseTrainingPlan(document.Text(), "training.json");
    }
    catch (std::exception const& error)
    {
        Broken(std::string("the training reads what Studio writes: ") + error.what());
    }
    document.Undo();
    if (document.ProbeEvery() != before) Broken("undo puts the settings back");
    document.ResetAll();
    (void)editor::TrainSettingsDocument::Open(document.Text(), "training.json");
}

std::vector<std::string> Lines(std::string const& content)
{
    std::vector<std::string> lines;
    std::istringstream stream(content);
    for (std::string line; std::getline(stream, line);) lines.push_back(line);
    return lines;
}

/** @brief What the programs print while they work: every reader is given every text. */
void ReadConsole(std::string const& content)
{
    std::vector<std::string> const lines = Lines(content);
    (void)editor::ParseSeedTrialProgress(lines);
    (void)editor::ReadTimelineProgress(lines);
    (void)editor::ParseTuneProgress(lines);
    editor::LoadedModelTracker model;
    model.StartRun();
    for (std::string const& line : lines) model.Read(line);
}

void ReadEvaluation(std::string const& content) { (void)eval::ReadSavedEvaluation(WriteFile(Scratch() / "evaluation.json", content)); }

} // namespace

std::vector<Target> StudioTargets()
{
    return {
        {"studio_network", EditNetwork, Networks, 800},
        {"studio_training", EditTraining, [] { return FilesNamed("training.json"); }, 1500},
        {"studio_console", ReadConsole, [] { return Seeds("console"); }, 1500},
        {"studio_rewards", [](std::string const& content) { (void)editor::ParseRewardProbe(content); }, [] { return Seeds("rewards"); }, 3000},
        {"studio_tune", [](std::string const& content) { (void)editor::ParseTuneDocument(content); }, [] { return Seeds("tune"); }, 1500},
        {"studio_timeline", [](std::string const& content) { (void)editor::ParseTimeline(content, Scratch(), "timeline.json"); },
            [] { return Seeds("timeline"); }, 1500},
        {"evaluation", ReadEvaluation, [] { return Seeds("evaluation"); }, 1500},
    };
}

} // namespace ppokit::fuzz
