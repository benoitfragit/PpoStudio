// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tools/ppokit_artifact.cpp
 * @brief ppokit-artifact: what a checkpoint holds, and whether it fits a task and a graph.
 *
 * Usage: ppokit-artifact inspect <checkpoint>
 *        ppokit-artifact check <checkpoint> <task.json> <graph.json>
 *
 * `check` exits with 0 when the checkpoint loads with these files, 1 otherwise, and says
 * why in plain words (the same message the learner gives). The networks of another engine
 * than the PPOKit graphs are read by their own library alone: only their header is compared,
 * and the answer says so.
 */
#include "ppokit/algorithms/registry.hpp"
#include "ppokit/artifacts/artifact.hpp"
#include "ppokit/compute/project_task.hpp"
#include "ppokit/graph/graph_learner.hpp"
#include "ppokit/graph/team_graph_learner.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/component/native_module.hpp"

#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

namespace {

void PrintList(char const* title, std::vector<std::string> const& values)
{
    std::cout << "  " << std::left << std::setw(14) << title;
    for (std::size_t index = 0; index < values.size(); ++index)
    {
        std::cout << (index == 0 ? "" : ", ") << values[index];
    }
    std::cout << '\n';
}

int Inspect(std::filesystem::path const& path)
{
    auto const header = ppokit::artifacts::ReadArtifactHeader(path);
    auto const& identity = header.identity;
    std::cout << path.filename().string() << ": " << ppokit::artifacts::ArtifactKindName(header.kind) << " checkpoint\n"
              << "  task          " << identity.task << " (observation " << identity.observationSize << ", actions "
              << identity.actionSize << ")\n"
              << "  networks      " << identity.backend << " / " << identity.scalar << '\n'
              << "  updates       " << header.updates << "\n"
              << "  seed          " << header.seed << "\n"
              << "  written       " << header.created << '\n';
    PrintList("actor", identity.actorBlocks);
    PrintList("critic", identity.criticBlocks);
    for (auto const& [component, hash] : identity.components)
    {
        std::cout << "  component     " << component << " (" << std::hex << hash << std::dec << ")\n";
    }
    return 0;
}

/** @brief Engine of the checkpoints this program can load: the PPOKit graphs, for one agent and for a team. */
constexpr char GraphBackend[] = "graph";

/** @brief The algorithm of a training of one agent, from the section after the actor in its checkpoint. */
char const* AlgorithmOf(std::filesystem::path const& path)
{
    std::ifstream in(path, std::ios::binary);
    for (std::string line; std::getline(in, line);)
    {
        std::string const label = line.substr(0, line.find(' '));
        if (label == ppokit::graph::checkpoint::DqnTargetLabel) return "dqn";
        if (label == ppokit::graph::checkpoint::SacCriticLabel) return "sac";
        if (label == ppokit::graph::checkpoint::ImitationAdamLabel) return "imitation";
    }
    return "ppo";
}

/**
 * @brief Loads the whole checkpoint into the learner that would resume or play it.
 * @throws std::runtime_error for a damaged file, with the message of the learner.
 */
void Load(std::filesystem::path const& path, ppokit::artifacts::ArtifactKind kind,
    ppokit::schema::TaskSchema const& task, ppokit::schema::BlockGraphSchema const& graphs)
{
    auto const identity = ppokit::schema::ArtifactIdentityOf(task, graphs);
    auto const load = [&](auto& learner) {
        if (kind == ppokit::artifacts::ArtifactKind::Training) learner.LoadTraining(path, identity);
        else learner.LoadPolicy(path, identity);
    };
    ppokit::core::PpoSettings settings = ppokit::core::InferenceSettings({});
    // training.json is not given: with the normalization on, a critic trained with or without it loads.
    settings.valueNormalization = ppokit::core::ValueNormalization::Running;
    if (task.maximumAgents > 1)
    {
        ppokit::graph::TeamGraphLearner learner(task, graphs, settings, 1);
        load(learner);
        return;
    }
    std::string const algorithm = kind == ppokit::artifacts::ArtifactKind::Training ? AlgorithmOf(path) : "ppo";
    if (algorithm != "ppo")
    {
        auto const plan = ppokit::schema::ParseTrainingPlan(
            R"({"schema": "ppokit.train/1", "algorithm": ")" + algorithm + "\"}", "training.json");
        if (plan.Imitates())
        {
            // Without the demonstrations of the project, which this command does not ask for: it learns nothing.
            ppokit::demonstrations::Demonstrations const none(task.observation.size, task.actionSize);
            ppokit::algorithms::ImitationAlgorithm({task, graphs, plan}, none).LoadTraining(path, identity);
            return;
        }
        ppokit::algorithms::MakeSingleAgent({task, graphs, plan})->LoadTraining(path, identity);
        return;
    }
    ppokit::graph::GraphLearnerCore learner(ppokit::schema::BuildGraph(graphs.actor),
        ppokit::schema::BuildGraph(graphs.critic), ppokit::schema::MakePolicyLayout(graphs, task), settings,
        task.observation.size, task.actionSize);
    load(learner);
}

int Check(std::filesystem::path const& path, std::filesystem::path const& taskPath, std::filesystem::path const& graphPath)
{
    // The task.json of a project: its networks read what the project computes.
    auto const task = taskPath.filename() == "task.json" ? ppokit::compute::LoadEffectiveTask(taskPath.parent_path())
                                                         : ppokit::schema::LoadTaskSchema(taskPath);
    auto const graphs = ppokit::schema::LoadBlockGraph(graphPath, task);
    auto const header = ppokit::artifacts::ReadArtifactHeader(path);
    try
    {
        ppokit::artifacts::RequireCompatible(
            header.identity, ppokit::schema::ArtifactIdentityOf(task, graphs, header.identity.backend),
            path.filename().string());
    }
    catch (ppokit::artifacts::ArtifactMismatch const& mismatch)
    {
        std::cout << mismatch.what() << '\n';
        return 1;
    }
    bool const loads = header.identity.backend == GraphBackend;
    if (loads) Load(path, header.kind, task, graphs);
    std::cout << path.filename().string() << ": fits " << taskPath.filename().string() << " and "
              << graphPath.filename().string() << " (" << ppokit::artifacts::ArtifactKindName(header.kind)
              << ", " << header.updates << " updates)\n";
    if (!loads)
    {
        std::cout << "Only its header was checked: its " << header.identity.backend
                  << " networks are read by their own library, so ppokit-run says whether the file is whole.\n";
    }
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    try
    {
        ppokit::component::SetKnownModules(ppokit::schema::ReadProgramRegistry(PPOKIT_PROGRAM_REGISTRY));
        std::string const command = argc > 1 ? argv[1] : "";
        if (command == "inspect" && argc == 3)
        {
            return Inspect(argv[2]);
        }
        if (command == "check" && argc == 5)
        {
            return Check(argv[2], argv[3], argv[4]);
        }
        std::cerr << "usage: ppokit-artifact inspect <checkpoint>\n"
                     "       ppokit-artifact check <checkpoint> <task.json> <graph.json>\n";
        return 2;
    }
    catch (std::exception const& error)
    {
        std::cerr << "ppokit-artifact: " << error.what() << '\n';
        return 1;
    }
}
