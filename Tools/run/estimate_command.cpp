// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Measures, on a copy, what the other computers would bring to a training.
 */
#include "estimate_command.hpp"

#include "bench_project.hpp"
#include "computers_check.hpp"
#include "computers_measure.hpp"
#include "play_control.hpp"
#include "ppokit_run_tools.hpp"
#include "project_setup.hpp"
#include "run_setup.hpp"
#include "stop_request.hpp"
#include "trainee.hpp"
#include "training_checks.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/train_schema.hpp"

#include <filesystem>
#include <iostream>
#include <memory>
#include <string>

namespace ppokit::tools {

int Estimate(Options options)
{
    tools::RequireBuilt(schema::LoadProject(options.project));
    tools::StopSignals const stopSignals("Stopping the estimate (Ctrl+C again to kill)...\n");
    tools::ComputersEstimate estimate;
    try
    {
        // With --json, only the answer goes to the standard output.
        std::ostream& notes = options.answerJson ? std::cerr : std::cout;
        ProjectCopy const copy(options.project, notes);
        options.project = copy.Project();
        auto setup = std::make_unique<RunSetup const>(Prepare(options));
        estimate.refused = WhyNotShared(*setup, true);
        if (estimate.refused.empty())
        {
            bool const lacksKey = !setup->plan.randomPerEnvironment;
            if (lacksKey)
            {
                tools::AddRandomKey(setup->project);
                setup = std::make_unique<RunSetup const>(Prepare(options));
            }
            std::unique_ptr<Trainee> const trainee = MeasuredTrainee(*setup, options);
            estimate = tools::EstimateComputers({*setup, *trainee, BenchSeed(*setup), FirstStage(*setup, options), CollectionThreads(*setup, options)},
                {[&notes](std::string const& line) { notes << line << std::endl; }, &tools::StopSignals::Requested});
            estimate.needsRandomKey = lacksKey;
        }
        else estimate.sentence = estimate.refused;
    }
    catch (RunStopped const&)
    {
        std::cerr << "Estimate stopped on request." << std::endl;
        return 1;
    }
    if (options.answerJson) std::cout << tools::EstimateJson(estimate) << std::endl;
    else
    {
        std::cout << estimate.sentence << std::endl;
        if (estimate.needsRandomKey)
            std::cout << "To share its training, add \"random\": \"per_environment\" at the top of its training settings." << std::endl;
    }
    return 0;
}

} // namespace ppokit::tools
