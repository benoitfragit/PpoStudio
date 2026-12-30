// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/sac_document_tests.cpp
 * @brief What the studio writes for SAC, read back by the parsers of ppokit-run: the "sac" section of
 *        training.json, "map": "tanh" of task.json and a critic "from": "action".
 * @details Returns 77 (skipped) while the parsers of this build do not know SAC.
 */
#include "ppokit/editor/algorithm_readiness.hpp"
#include "ppokit/editor/task_actions.hpp"
#include "ppokit/editor/train_settings_document.hpp"

#include "ppokit/core/sac_settings.hpp"
#include "ppokit/schema/train_schema.hpp"

#include <iostream>
#include <string>

namespace {

using namespace ppokit;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

constexpr char const* Task = R"({ "schema": "ppokit.task/1", "name": "tank", "namespace": "tank",
  "observation": { "level": { "fields": ["level", "target"] } },
  "actions": { "valve": { "head": "gaussian", "names": ["valve"], "bounds": [0, 1] } },
  "rewards": { "Error": { "label": "Error", "weight": 1.0 } } })";

editor::AlgorithmEntry const& Sac()
{
    for (editor::AlgorithmEntry const& entry : editor::AlgorithmCatalog())
    {
        if (std::string(entry.name) == "sac") return entry;
    }
    throw std::runtime_error("no SAC");
}

void Settings()
{
    auto document = editor::TrainSettingsDocument::Open({}, "train.json");
    document.UseAlgorithm(&Sac());
    for (std::size_t index = 0; index < Sac().count; ++index) document.SetOwn(index, Sac().specs[index].defaultValue);
    (void)schema::ParseTrainingPlan(document.Text(), "train.json");
    auto const opened = editor::TrainSettingsDocument::Open(document.Text(), "train.json");
    Check(opened.Algorithm() == &Sac() && !opened.Dirty(), "a SAC file is read back, unchanged");
    document.UseAlgorithm(nullptr);
    Check(document.Text().find("sac") == std::string::npos, "back to PPO: nothing of SAC is written");

    // A generator per environment is for PPO and MAPPO: the line waits while another algorithm is chosen.
    std::string const perEnvironment = R"("random": "per_environment")";
    document = editor::TrainSettingsDocument::Open("{ \"schema\": \"ppokit.train/1\", " + perEnvironment + " }", "train.json");
    document.UseAlgorithm(&Sac());
    Check(!schema::ParseTrainingPlan(document.Text(), "train.json").randomPerEnvironment, "with SAC the training reads what Studio writes");
    document.UseAlgorithm(nullptr);
    Check(document.Text().find(perEnvironment) != std::string::npos && schema::ParseTrainingPlan(document.Text(), "train.json").randomPerEnvironment,
        "back to PPO: the generators per environment are back");
}

void TaskAndNetwork()
{
    std::string const tanh = editor::WithActionMap(Task, "task.json", {"valve"}, "tanh");
    Check(editor::ActionMapOf(tanh, "valve") == "tanh", "the task parser accepts tanh");
    schema::TaskSchema const task = schema::ParseTaskSchema(tanh, "task.json");
    editor::GraphDocument network = editor::GraphDocument::Open(R"({ "schema": "ppokit.graph/2",
      "actor": { "nodes": { "level": { "type": "input", "from": "observation.level" },
          "trunk": { "type": "mlp", "layers": 1, "width": 8, "activation": "tanh" },
          "push": { "type": "gaussian_head" } }, "edges": [ ["level", "trunk"], ["trunk", "push"] ] },
      "critic": { "nodes": { "level": { "type": "input", "from": "observation.level" },
          "trunk": { "type": "mlp", "layers": 1, "width": 8, "activation": "tanh" },
          "value": { "type": "value" } }, "edges": [ ["level", "trunk"], ["trunk", "value"] ] } })");
    editor::UseStateLogStd(network);
    editor::AddCriticAction(network);
    editor::Validation const validation = network.Validate(task);
    Check(validation.valid, "the repaired network validates: " + validation.message);
    Check(editor::ReadinessProblems(&Sac(), task, tanh, &network).empty(), "nothing is left to repair");
}

} // namespace

int main()
{
    try
    {
        (void)schema::ParseTrainingPlan(R"({ "schema": "ppokit.train/1", "algorithm": "sac" })", "train.json");
    }
    catch (std::exception const& error)
    {
        std::cout << "SKIPPED: the parsers of this build do not know SAC (" << error.what() << ")\n";
        return 77;
    }
    try
    {
        Settings();
        TaskAndNetwork();
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    return failures == 0 ? 0 : 1;
}
