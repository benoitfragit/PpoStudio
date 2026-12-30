// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "measured_training.hpp"

#include "play_control.hpp"
#include <string>
#include <utility>
#include <vector>

namespace ppokit::tools {
namespace {

CollectionStart StartOf(MeasuredProject const& project)
{
    CollectionStart start;
    start.span = {0, project.setup.environments};
    start.seed = project.seed;
    start.states.assign(project.setup.environments, std::string());
    start.stage = project.stage;
    return start;
}

} // namespace

MeasuredTraining::MeasuredTraining(MeasuredProject const& project, RolloutHelpers* helpers, std::function<bool()> stopping)
    : project_(project), stopping_(std::move(stopping)),
      rollouts_(project.setup, project.trainee, StartOf(project), [seed = project.seed](std::uint64_t update) { return seed + update; },
          project.threads, {}, helpers),
      ledger_(rollouts_.Prepare({}), rollouts_.Count() * project.setup.environment->Info().agentCapacity),
      observers_(std::make_unique<runtime::ObserverSet>(project.setup.task, std::vector<schema::ObserverSpec>{},
          project.setup.environment->Info().agentCapacity, project.setup.settings.seed))
{
    // It may have learned from other environments before.
    project.trainee.RestartEpisode();
}

TimedUpdate MeasuredTraining::Update()
{
    using Clock = std::chrono::steady_clock;
    TimedUpdate update;
    auto const started = Clock::now();
    rollouts_.Play({project_.setup, project_.trainee, ledger_, nullptr, observers_, observed_, [] {}, [this] {
        if (stopping_ && stopping_()) throw RunStopped{};
    }, [](runtime::CurriculumDecision const&) {}}, update.times);
    auto const collected = Clock::now();
    update.statistics = project_.trainee.Update();
    update.times.collection = collected - started;
    update.times.update = Clock::now() - collected;
    rollouts_.Learned(project_.trainee.Updates(), update.times.update);
    return update;
}

} // namespace ppokit::tools
