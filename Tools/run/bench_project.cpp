// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The seed, the first stage and the learner of a training that is measured.
 */
#include "bench_project.hpp"

#include "training_checks.hpp"
#include "training_curriculum.hpp"
#include "ppokit/runtime/curriculum.hpp"
#include "ppokit/schema/project.hpp"

namespace ppokit::tools {

std::uint64_t BenchSeed(RunSetup const& setup) { return setup.profile ? setup.profile->trainingSeed : setup.settings.seed + 1; }

std::optional<StageToPlay> FirstStage(RunSetup const& setup, Options const& options)
{
    if (!setup.project.RunsCommonCurriculum()) return std::nullopt;
    runtime::CurriculumEngine const curriculum(
        SelectedCurriculumPlan(runtime::LoadOrchestrationPlan(setup.project.root / setup.project.externalCurriculum), options));
    return StageToPlay{curriculum.ActiveStageName(), curriculum.StagePayload()};
}

#if PPOSTUDIO_DISTRIBUTED
std::unique_ptr<Trainee> MeasuredTrainee(RunSetup const& setup, Options const& options)
{
    std::unique_ptr<Trainee> trainee = CreateTrainee(setup);
    RequireEnvironments(setup, *trainee);
    RequireCollectionApart(setup);
    (void)GiveUpdateThreads(*trainee, options);
    return trainee;
}
#endif

} // namespace ppokit::tools
