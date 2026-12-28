// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/compute/computed_environment.cpp
 * @brief Puts the computed groups in the rows of an environment.
 */
#include "ppokit/compute/computed_environment.hpp"

#include "ppokit/compute/plan.hpp"
#include "ppokit/compute/recipe.hpp"
#include "ppokit/compute/signal_row.hpp"
#include "ppokit/environment/episode_observation.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ppokit::compute {
namespace {

/** @brief Values that follow each other in the observation and come from one place. */
struct Span final
{
    bool native = false;
    std::size_t from = 0;
    std::size_t to = 0;
    std::size_t size = 0;
};

/** @brief What every environment of a library reads and none changes. */
struct Layout final
{
    schema::SignalCatalog catalog;
    std::shared_ptr<Plan const> plan;
    std::vector<Span> spans;
    std::shared_ptr<InputComparison> comparison;
};

class ComputedObservation final : public environment::EpisodeObservation
{
public:
    explicit ComputedObservation(std::shared_ptr<Layout const> layout)
        : layout_(std::move(layout)), signals_(layout_->catalog, layout_->plan->SignalNames()), runner_(layout_->plan),
          computed_(layout_->plan->OutputSize())
    {
    }

    void Start(environment::Environment& environment) override
    {
        environment.SelectSignals(signals_.Wanted(), signals_.Count());
    }

    void ObserveAt(Phase phase, environment::Environment& environment, float const* written, std::uint8_t const* available,
        float* observation) override
    {
        signals_.Clear();
        environment.WriteSignals(available, signals_.Buffers(), signals_.Count());
        signals_.Collect();
        // Step returns a row for observers and truncation. BeginStep may change it before the next decision.
        // In that case preview the transition with the same memory and clock. Otherwise reuse the transition.
        if (phase == Phase::Reset) runner_.Reset();
        bool const reuse = phase == Phase::Decision && !layout_->catalog.beginStep && !layout_->plan->Source().policies.empty();
        if (!reuse)
            runner_.Run(signals_.Values().data(), computed_.data(), phase != Phase::Transition || !layout_->catalog.beginStep);
        if (layout_->comparison) layout_->comparison->Add(signals_.Values(), written, computed_, runner_);
        for (Span const& span : layout_->spans)
            std::copy_n((span.native ? written : computed_.data()) + span.from, span.size, observation + span.to);
    }

private:
    std::shared_ptr<Layout const> layout_;
    SignalRow signals_;
    Runner runner_;
    std::vector<float> computed_;
};

std::vector<Span> SpansOf(ProjectTask const& task)
{
    std::vector<Span> spans;
    std::size_t computed = 0;
    std::size_t to = 0;
    for (schema::ComputeGroup const& group : task.compute->groups)
    {
        Span span;
        span.native = group.native;
        span.to = to;
        if (group.native)
        {
            auto const& groups = task.native.observation.groups;
            auto const found = std::find_if(groups.begin(), groups.end(),
                [&group](schema::ObservationGroup const& candidate) { return candidate.name == group.name; });
            span.from = found->offset;
            span.size = found->Size();
        }
        else
        {
            span.from = computed;
            span.size = group.fields.size();
            computed += span.size;
        }
        to += span.size;
        spans.push_back(span);
    }
    return spans;
}

} // namespace

std::shared_ptr<environment::EnvironmentLibrary const> OpenEnvironment(schema::Project const& project, ProjectTask const& task,
    std::filesystem::path const& file, std::shared_ptr<InputComparison> comparison)
{
    if (!task.compute) return environment::EnvironmentLibrary::OpenFor(project, file);
    auto layout = std::make_shared<Layout>();
    layout->plan = Plan::Compile(Expand(*task.compute), project.root);
    layout->spans = SpansOf(task);
    layout->comparison = std::move(comparison);
    auto library = environment::EnvironmentLibrary::OpenComputed(project, file, task.effective.observation.size,
        [layout] { return std::make_unique<ComputedObservation>(layout); });
    std::string const described = library->DescribeSignals(project.root);
    if (described.empty())
        throw std::runtime_error(file.filename().string() + " describes no signals, and " + project.compute
            + " computes the observation from them: build the game with Describe and Write");
    layout->catalog = schema::ParseSignalCatalog(described, file.filename().string());
    schema::RequireSignals(*task.compute, layout->catalog, file.filename().string());
    return library;
}

} // namespace ppokit::compute
