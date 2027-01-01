// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Prepares a training that improves the copy of a teacher.
 */
#include "improve_command.hpp"

#include "campaign.hpp"
#include "improve_tools.hpp"
#include "policy_choice.hpp"
#include "reward_weights.hpp"
#include "stop_request.hpp"
#include "trainee.hpp"
#include "ppokit/editor/imitation_progress.hpp"
#include "ppokit/environment/environment_library.hpp"
#include "ppokit/runtime/run_files.hpp"
#include "ppokit/runtime/run_log.hpp"
#include "ppokit/runtime/writer_lock.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "ppokit/schema/train_schema.hpp"
#include "ppokit/tools/project_build.hpp"

#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace ppokit::tools {

namespace fs = std::filesystem;
using runtime::HoldTraining;

namespace {

/** @brief The policy improve starts from: the one named, else the copy the last training made. */
fs::path CopyToImprove(RunSetup const& setup, Options const& options)
{
    if (!options.policy.empty() || !options.model.empty()) return ChoosePolicy(setup, options, nullptr).file;
    fs::path const journal = setup.project.Journal();
    if (!fs::exists(journal)) throw std::runtime_error("there is no copy to improve yet: train one first (ppokit-run train)");
    if (!editor::IsImitationJournal(runtime::LoadRunLog(journal)))
    {
        throw std::runtime_error("the last training did not copy a teacher, so its agent is not a copy: train a copy first (ppokit-run train "
                                 "--fresh), or name the policy to start from, such as --policy " + std::string(tools::CopyPolicyFile));
    }
    // The BEST of that training, else its last policy: never the reference, or the deployed model, of the project.
    SelectedPolicy const chosen = ChoosePolicy(setup, options, nullptr);
    return chosen.role == "BEST" && !chosen.reference ? chosen.file : setup.project.TrainingPolicy();
}

} // namespace

int Improve(RunSetup const& setup, Options const& options, ipc::Worker* control)
{
    if (setup.task.maximumAgents > 1) throw UsageError("improve goes on from the copy of one agent, and this project is a team");
    tools::StopSignals const signals("\nStopping: nothing will have changed.\n");
    schema::Project const& project = setup.project;
    runtime::WriterLock const writer = HoldTraining(project);
    tools::ImproveRequest const request{CopyToImprove(setup, options), options.improveAlgorithm, options.improveSettings};
    tools::PreparedImprovement prepared(project, setup.task, setup.graphs, request);
    if (prepared.Plan().improvement.demonstrations)
    {
        environment::Environment environment(setup.environment, project.root, setup.settings.seed);
        std::vector<double> requested;
        if (!options.rewardWeights.empty()) requested = RequestedWeights(setup, LibraryWeights(setup, environment), options.rewardWeights);
        tools::CheckDemonstratedWeights(
            project, setup.task, EffectiveWeights(environment, setup.task.rewards.size(), requested), false);
    }
    tools::StopGate<ipc::Worker> gate(control);
    if (!gate.Stopping())
    {
        // The training is made once, as train will make it: what refuses it is said now, and everything is put back.
        prepared.WriteTraining();
        RunSetup next = setup;
        next.plan = prepared.Plan();
        (void)CreateTrainee(next);
    }
    if (gate.Stopping())
    {
        std::cout << "Stopped on request: nothing has changed." << std::endl;
        return 1;
    }
    prepared.Keep();
    prepared.Describe(std::cout);
    std::cout << "Now train it (the copy is archived, not lost):\n  ppokit-run train --project " << tools::QuotedPath(project.root) << " --fresh";
    if (!options.rewardWeights.empty()) std::cout << " --reward-weights " << tools::QuotedPath(options.rewardWeights);
    std::cout << '\n';
    if (control) control->Finish();
    return 0;
}

} // namespace ppokit::tools
