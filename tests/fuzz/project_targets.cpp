// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/fuzz/project_targets.cpp
 * @brief The files a project is made of, which a person writes by hand.
 */
#include "fuzz_target.hpp"

#include "ppokit/component/library.hpp"
#include "ppokit/demonstrations/demonstrations.hpp"
#include "ppokit/eval/evaluation.hpp"
#include "ppokit/runtime/curriculum.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/policy_reference.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_codegen.hpp"
#include "ppokit/schema/train_schema.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <new>

namespace ppokit::fuzz {
namespace {

std::vector<schema::TaskSchema> Tasks()
{
    std::vector<schema::TaskSchema> tasks;
    for (std::string const& content : FilesNamed("task.json")) tasks.push_back(schema::ParseTaskSchema(content, "task.json"));
    return tasks;
}

void ReadTask(std::string const& content)
{
    schema::TaskSchema const task = schema::ParseTaskSchema(content, "task.json");
    if (schema::GenerateTaskLayoutHeader(task, "task.json").empty()) Broken("an accepted task has a layout");
}

void ReadNetwork(std::string const& content)
{
    // A network is read for its task: it is accepted when one of them is the right one.
    static std::vector<schema::TaskSchema> const tasks = Tasks();
    std::exception_ptr refusal;
    bool accepted = false;
    for (schema::TaskSchema const& task : tasks)
    {
        try
        {
            schema::BlockGraphSchema const graphs = schema::ParseBlockGraph(content, "network.json", task);
            (void)schema::ArtifactIdentityOf(task, graphs);
            accepted = true;
        }
        catch (std::bad_alloc const&)
        {
            throw;
        }
        catch (std::exception const&)
        {
            refusal = std::current_exception();
        }
    }
    if (!accepted) std::rethrow_exception(refusal);
}

void ReadTraining(std::string const& content) { (void)schema::ParseTrainingPlan(content, "training.json").Settings(); }

/** @brief With the metrics of all the tasks: a suite may name those of any. */
void ReadSuite(std::string const& content)
{
    static std::vector<schema::EpisodeMetric> const metrics = [] {
        std::vector<schema::EpisodeMetric> all;
        for (schema::TaskSchema const& task : Tasks())
            for (schema::EpisodeMetric const& metric : task.metrics)
                if (std::none_of(all.begin(), all.end(), [&](auto const& known) { return known.name == metric.name; })) all.push_back(metric);
        return all;
    }();
    (void)eval::ParseEvaluationSuite(content, "suite.json", metrics);
}

std::vector<std::string> Suites()
{
    std::vector<std::string> suites;
    for (char const* name : {"smoke.json", "validation.json", "confirmation.json"})
        for (std::string& content : FilesNamed(name)) suites.push_back(std::move(content));
    return suites;
}

void ReadProject(std::string const& content)
{
    WriteFile(Scratch() / "project.json", content);
    (void)schema::LoadProject(Scratch());
}

void ReadModels(std::string const& content)
{
    std::filesystem::path const folder = Scratch() / "models";
    std::filesystem::create_directories(folder);
    WriteFile(folder / "models.json", content);
    (void)schema::LoadPolicyReferences(folder);
}

void ReadManifest(std::string const& content)
{
    Parts const parts = Split(content);
    auto const manifest = component::ParseManifest(parts.first, "manifest");
    if (parts.both) (void)component::ValidateConfig(manifest, parts.second);
}

/** @brief A plan, then a saved state: a refused state changes nothing. */
void ReadCurriculum(std::string const& content)
{
    Parts const parts = Split(content);
    std::filesystem::path const file = Scratch() / "curriculum.json";
    WriteFile(file, parts.first);
    runtime::CurriculumEngine curriculum(runtime::LoadOrchestrationPlan(file));
    std::string const start = curriculum.StateJson();
    runtime::CurriculumEngine again(runtime::LoadOrchestrationPlan(file));
    again.RestoreJson(start);
    if (again.StateJson() != start) Broken("a saved curriculum comes back as it was");
    if (!parts.both) return;
    try
    {
        curriculum.RestoreJson(parts.second);
    }
    catch (std::bad_alloc const&)
    {
        throw;
    }
    catch (std::exception const&)
    {
        if (curriculum.StateJson() != start) Broken("a refused state leaves the curriculum as it was");
    }
    if (curriculum.Stage() >= curriculum.Stages() || curriculum.ActiveStage() >= curriculum.Stages()) Broken("the stage exists");
    (void)curriculum.StatusJson();
}

std::vector<std::string> Curricula()
{
    std::vector<std::string> contents = FilesNamed("curriculum.json");
    std::filesystem::path const file = Scratch() / "curriculum.json";
    for (std::size_t index = 0, count = contents.size(); index < count; ++index)
    {
        WriteFile(file, contents[index]);
        runtime::CurriculumEngine const curriculum(runtime::LoadOrchestrationPlan(file));
        contents.push_back(contents[index] + std::string(Separator) + curriculum.StateJson());
    }
    return contents;
}

std::vector<std::string> ShownFiles()
{
    // The last one as Excel saves it in French: a byte order mark, and the line ends of Windows.
    std::string excel = "\xEF\xBB\xBF";
    for (char const letter : ShownTanks(';', ',')) excel += letter == '\n' ? std::string("\r\n") : std::string(1, letter);
    return {ShownTanks(',', '.'), ShownTanks('\t', '.'), excel};
}

/** @brief What is accepted is finite and complete, whatever the separator and the decimal mark of the file. */
void ReadDemonstrations(std::string const& content)
{
    static schema::TaskSchema const task = schema::LoadTaskSchema(Sources() / "examples/tanks/task.json");
    demonstrations::Demonstrations shown(task.observation.size, task.actionSize);
    shown.Add(content, "shown.csv", task);
    auto const finite = [](float const* values, std::size_t count) {
        for (std::size_t index = 0; index < count; ++index)
            if (!std::isfinite(values[index])) Broken("an accepted demonstration holds finite numbers");
    };
    for (std::size_t line = 0; line < shown.Lines(); ++line)
    {
        finite(shown.Observation(line), task.observation.size);
        finite(shown.Command(line), task.actionSize);
        if (!std::isfinite(shown.Reward(line))) Broken("an accepted demonstration holds finite rewards");
    }
    std::size_t next = 0;
    for (auto const& episode : shown.Episodes())
    {
        if (episode.first != next || episode.lines == 0) Broken("the episodes follow each other");
        next += episode.lines;
    }
    if (next != shown.Lines()) Broken("the episodes hold every line");
    (void)demonstrations::KeptAside(shown, 5);
    (void)demonstrations::CountChoices(shown, task);
}

} // namespace

std::vector<Target> ProjectTargets()
{
    return {
        {"task", ReadTask, [] { return FilesNamed("task.json"); }, 1500},
        {"network", ReadNetwork, Networks, 1000},
        {"training", ReadTraining, [] { return FilesNamed("training.json"); }, 3000},
        {"suite", ReadSuite, Suites, 3000},
        {"project", ReadProject, [] { return FilesNamed("project.json"); }, 1500},
        {"models", ReadModels, [] { return Seeds("models"); }, 1500},
        {"manifest", ReadManifest, [] { return Seeds("manifest"); }, 3000},
        {"curriculum", ReadCurriculum, Curricula, 800},
        {"demonstrations", ReadDemonstrations, ShownFiles, 3000},
    };
}

} // namespace ppokit::fuzz
