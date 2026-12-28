// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/compute/computed_environment.cpp
 * @brief Puts the computed groups in the rows of an environment, changes its actions, and adds the computed rewards to its own.
 */
#include "ppokit/compute/computed_environment.hpp"

#include "ppokit/compute/plan.hpp"
#include "ppokit/compute/recipe.hpp"
#include "ppokit/compute/signal_row.hpp"

#include <algorithm>
#include <cstdint>
#include <map>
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

/** @brief Where one input of a zone is: values of a row of signals, of an action, or a flag. */
struct InputPlace final
{
    schema::InputMoment moment = schema::InputMoment::Now;
    /** @brief First value in the row of signals, or component of the action. */
    std::size_t from = 0;
    std::size_t size = 1;
    /** @brief For an end: the one that makes it 1. */
    runtime::StepEnd end = runtime::StepEnd::Terminated;
};

/** @brief How a component of the action becomes the command of the game. */
struct Axis final
{
    /** @brief The game would bring it within its bounds itself; `none` in task.json has no bounds. */
    bool bounded = false;
    float lower = 0.F;
    float upper = 0.F;
    /** @brief The value of the step before the first. */
    float start = 0.F;

    float Within(float value) const noexcept { return bounded ? std::clamp(value, lower, upper) : value; }
};

/** @brief What every environment of a library reads and none changes. */
struct Layout final
{
    schema::SignalCatalog catalog;
    std::vector<Span> spans;
    std::shared_ptr<InputComparison> comparison;
    /** @brief The signals to ask for: those of the observation first, then those only the actions and the rewards read. */
    std::vector<std::string> signals;
    std::shared_ptr<Plan const> observation;
    std::vector<InputPlace> observationInputs;
    /** @brief The observation reads the start of the row of signals, and nothing else. */
    bool observationReadsRow = true;
    std::shared_ptr<Plan const> actions;
    std::vector<InputPlace> actionInputs;
    /** @brief The component each command takes the place of. */
    std::vector<std::size_t> commands;
    std::vector<Axis> axes;
    std::shared_ptr<Plan const> rewards;
    std::vector<InputPlace> rewardInputs;
    std::size_t agents = 1;
    /** @brief The values of one agent: what the library writes, and what the networks read. */
    std::size_t written = 0;
    std::size_t observationSize = 0;
};

class ComputedState final : public environment::StateSource
{
public:
    explicit ComputedState(std::shared_ptr<Layout const> layout)
        : layout_(std::move(layout)), signals_(layout_->catalog, layout_->signals, layout_->agents), observation_(layout_->observation),
          observed_(layout_->observation->OutputSize()), observationRead_(layout_->observation->SignalSize()), actions_(layout_->actions),
          changed_(layout_->actions->OutputSize()), actionRead_(layout_->actions->SignalSize()), rewards_(layout_->rewards),
          rewardRead_(layout_->rewards->SignalSize()), observationMemory_(layout_->agents * layout_->observation->KeptSize()),
          observationKept_(observationMemory_.size()), actionMemory_(layout_->agents * layout_->actions->KeptSize()), present_(layout_->agents, 0), started_(layout_->agents, 0)
    {
        std::size_t const size = layout_->agents * layout_->axes.size();
        for (std::vector<float>* values : {&decided_, &sent_, &command_, &previous_}) values->resize(size);
        NewEpisode();
    }

    void Start(environment::Environment& environment) override
    {
        environment.SelectSignals(signals_.Wanted(), signals_.Count());
    }

    void NewEpisode() override
    {
        for (std::size_t agent = 0; agent < layout_->agents; ++agent) Forget(agent);
    }

    bool ChangesActions() const noexcept override { return !layout_->commands.empty(); }

    float const* Command(float const* actions, std::uint8_t const* acting) override
    {
        std::vector<Axis> const& axes = layout_->axes;
        previous_ = command_;
        // A step begins. Until then, the same state may have been observed twice: before and after BeginStep.
        observationMemory_ = observationKept_;
        std::copy_n(actions, sent_.size(), sent_.begin());
        for (std::size_t agent = 0; agent < layout_->agents; ++agent)
        {
            if (acting[agent] == 0) continue;
            std::size_t const row = agent * axes.size();
            for (std::size_t axis = 0; axis < axes.size(); ++axis) decided_[row + axis] = axes[axis].Within(actions[row + axis]);
            if (ChangesActions())
                ForAgent(agent, [&] {
                    Gather(layout_->actionInputs, agent, runtime::StepEnd::Running, actionRead_);
                    actions_.Run(actionRead_.data(), changed_.data(), actionMemory_.data() + agent * actions_.KeptSize());
                });
            for (std::size_t axis = 0; axis < axes.size(); ++axis) command_[row + axis] = decided_[row + axis];
            for (std::size_t index = 0; index < changed_.size(); ++index)
            {
                std::size_t const axis = layout_->commands[index];
                command_[row + axis] = sent_[row + axis] = axes[axis].Within(changed_[index]);
            }
            started_[agent] = 1;
        }
        return ChangesActions() ? sent_.data() : actions;
    }

    void Observe(environment::StatePhase phase, environment::Environment& environment, float const* written, std::uint8_t const* available,
        std::uint8_t const* asked, float* observations) override
    {
        if (!layout_->rewardInputs.empty()) before_ = signals_.Values();
        signals_.Clear();
        environment.WriteSignals(asked, signals_.Buffers(), signals_.Count());
        signals_.Collect(asked);
        // Step returns a state for observers and truncation. BeginStep may change it before the next decision: the frozen
        // policies then give a preview of it, with the same memory and clock. Otherwise the decision reads what the step computed.
        bool const changes = layout_->catalog.beginStep;
        bool const reuse = phase == environment::StatePhase::Decision && !changes && !layout_->observation->Source().policies.empty();
        for (std::size_t agent = 0; agent < layout_->agents; ++agent)
        {
            float const* const own = written + agent * layout_->written;
            if (available[agent] == 0)
                std::fill(observed_.begin(), observed_.end(), 0.F);
            else
                ForAgent(agent, [&] {
                    // Back in the game, it starts again.
                    if (present_[agent] == 0) Forget(agent);
                    double const* read = signals_.Row(agent);
                    if (!layout_->observationReadsRow)
                    {
                        Gather(layout_->observationInputs, agent, runtime::StepEnd::Running, observationRead_);
                        read = observationRead_.data();
                    }
                    if (!reuse)
                        observation_.Run(read, observed_.data(), observationKept_.data() + agent * observation_.KeptSize(),
                            phase != environment::StatePhase::Transition || !changes);
                    if (layout_->comparison) layout_->comparison->Add(read, own, observed_, observation_);
                });
            present_[agent] = available[agent];
            float* const observation = observations + agent * layout_->observationSize;
            for (Span const& span : layout_->spans)
                std::copy_n((span.native ? own : observed_.data()) + span.from, span.size, observation + span.to);
        }
    }

    void Reward(std::uint8_t const* acted, runtime::StepEnd end, double* points) override
    {
        for (std::size_t agent = 0; agent < layout_->agents; ++agent, points += rewards_.OutputSize())
        {
            if (acted[agent] == 0)
                std::fill_n(points, rewards_.OutputSize(), 0.0);
            else
                ForAgent(agent, [&] {
                    Gather(layout_->rewardInputs, agent, end, rewardRead_);
                    rewards_.Run(rewardRead_.data(), points);
                });
        }
    }

    std::vector<double> const* Signals() const noexcept override { return Recorded(signals_.Values()); }
    std::vector<double> const* ObservationInputs() const noexcept override
    {
        return Recorded(layout_->observationReadsRow ? signals_.Values() : observationRead_);
    }
    std::vector<double> const* ActionInputs() const noexcept override { return Recorded(actionRead_); }
    std::vector<double> const* RewardInputs() const noexcept override { return Recorded(rewardRead_); }
    std::vector<double> PolicyValues() const override { return observation_.PolicyValues(); }

private:
    std::vector<double> const* Recorded(std::vector<double> const& values) const noexcept
    {
        return layout_->agents == 1 ? &values : nullptr;
    }

    /** @brief In a team, a refusal says whose value it is. */
    template<typename Body>
    void ForAgent(std::size_t agent, Body&& body)
    {
        try
        {
            body();
        }
        catch (std::runtime_error const& refusal)
        {
            if (layout_->agents == 1) throw;
            throw std::runtime_error("agent " + std::to_string(agent) + ": " + refusal.what());
        }
    }

    void Forget(std::size_t agent)
    {
        std::size_t const row = agent * layout_->axes.size();
        for (std::size_t axis = 0; axis < layout_->axes.size(); ++axis) command_[row + axis] = layout_->axes[axis].start;
        started_[agent] = 0;
        // Frozen policies are for an agent alone.
        observation_.Reset();
        auto const clear = [agent](std::vector<double>& memory, std::size_t size) {
            std::fill_n(memory.begin() + static_cast<std::ptrdiff_t>(agent * size), size, 0.0);
        };
        clear(observationMemory_, observation_.KeptSize());
        clear(observationKept_, observation_.KeptSize());
        clear(actionMemory_, actions_.KeptSize());
    }

    /** @brief The values a zone reads for one agent, one input after the other. */
    void Gather(std::vector<InputPlace> const& places, std::size_t agent, runtime::StepEnd end, std::vector<double>& read) const
    {
        std::size_t const row = agent * layout_->axes.size();
        double* to = read.data();
        for (InputPlace const& place : places)
        {
            switch (place.moment)
            {
            case schema::InputMoment::Now:
            case schema::InputMoment::After:
                std::copy_n(signals_.Row(agent) + place.from, place.size, to);
                break;
            case schema::InputMoment::Before:
                std::copy_n(before_.data() + agent * signals_.RowSize() + place.from, place.size, to);
                break;
            case schema::InputMoment::Action:
                *to = decided_[row + place.from];
                break;
            case schema::InputMoment::Command:
                *to = command_[row + place.from];
                break;
            case schema::InputMoment::Previous:
                // A reward looks at the step that ends; the others at the one that starts.
                *to = (&places == &layout_->rewardInputs ? previous_ : command_)[row + place.from];
                break;
            case schema::InputMoment::Start:
                *to = started_[agent] == 0 ? 1.0 : 0.0;
                break;
            case schema::InputMoment::End:
                *to = end == place.end ? 1.0 : 0.0;
                break;
            case schema::InputMoment::Memory:
                std::copy_n((&places == &layout_->actionInputs ? actionMemory_ : observationMemory_).data() + agent * place.size, place.size, to);
                break;
            }
            to += place.size;
        }
    }

    std::shared_ptr<Layout const> layout_;
    SignalRow signals_;
    Runner observation_;
    std::vector<float> observed_;
    std::vector<double> observationRead_;
    Runner actions_;
    std::vector<float> changed_;
    std::vector<double> actionRead_;
    Runner rewards_;
    std::vector<double> rewardRead_;
    /** @brief For each agent, what the blocks of the observation kept of the last step, and what they keep of this one. */
    std::vector<double> observationMemory_;
    std::vector<double> observationKept_;
    std::vector<double> actionMemory_;
    /** @brief The rows of signals of the state observed before this one. */
    std::vector<double> before_;
    /** @brief A row of the action vector for each agent: decided, given to the library, and the commands of the last step and of the one before. */
    std::vector<float> decided_;
    std::vector<float> sent_;
    std::vector<float> command_;
    std::vector<float> previous_;
    std::vector<std::uint8_t> present_;
    /** @brief The agent has acted since it is there. */
    std::vector<std::uint8_t> started_;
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
            span.size = group.Size();
            computed += span.size;
        }
        to += span.size;
        spans.push_back(span);
    }
    return spans;
}

/** @brief Finds the inputs of the zones, and the signals to ask the library for. */
class Placer final
{
public:
    std::vector<InputPlace> Place(std::vector<schema::SignalSpec> const& signals, std::vector<schema::ZoneInput> const& inputs)
    {
        std::vector<InputPlace> places;
        for (std::size_t input = 0; input < inputs.size(); ++input)
        {
            schema::ZoneInput const& read = inputs[input];
            InputPlace place;
            place.moment = read.moment;
            place.size = signals[input].size;
            place.from = read.component;
            if (read.moment == schema::InputMoment::End)
                place.end = read.name == "truncated" ? runtime::StepEnd::Truncated : runtime::StepEnd::Terminated;
            if (schema::OfTheGame(read.moment))
            {
                auto const [found, added] = first_.try_emplace(read.name, size_);
                place.from = found->second;
                if (added)
                {
                    names_.push_back(read.name);
                    size_ += place.size;
                }
            }
            places.push_back(place);
        }
        return places;
    }
    std::vector<std::string> const& Names() const noexcept { return names_; }

private:
    std::map<std::string, std::size_t> first_;
    std::vector<std::string> names_;
    std::size_t size_ = 0;
};

std::vector<environment::ComputedChannel> ChannelsOf(ProjectTask const& task)
{
    std::vector<environment::ComputedChannel> channels;
    std::vector<schema::RewardChannel> const& all = task.effective.rewards;
    for (schema::ComputeReward const& reward : task.compute->rewards.channels)
    {
        auto const found = std::find_if(all.begin(), all.end(), [&reward](schema::RewardChannel const& known) { return known.name == reward.name; });
        channels.push_back({static_cast<std::size_t>(found - all.begin()), found->weight});
    }
    return channels;
}

std::vector<Axis> AxesOf(schema::TaskSchema const& task)
{
    std::vector<Axis> axes(task.actionSize);
    for (schema::ActionGroup const& group : task.actions)
    {
        if (group.head != schema::ActionHead::Gaussian || group.mapping == schema::ActionMapping::None) continue;
        for (std::size_t component = 0; component < group.Size(); ++component)
        {
            Axis& axis = axes[group.offset + component];
            axis.bounded = true;
            axis.lower = static_cast<float>(group.lowerBound);
            axis.upper = static_cast<float>(group.upperBound);
            axis.start = axis.Within(0.F);
        }
    }
    return axes;
}

} // namespace

std::shared_ptr<environment::EnvironmentLibrary const> OpenEnvironment(schema::Project const& project, ProjectTask const& task,
    std::filesystem::path const& file, std::shared_ptr<InputComparison> comparison)
{
    if (!task.compute) return environment::EnvironmentLibrary::OpenFor(project, file);
    schema::ComputeSchema const& compute = *task.compute;
    auto layout = std::make_shared<Layout>();
    layout->spans = SpansOf(task);
    layout->comparison = std::move(comparison);
    layout->observation = Plan::Compile(Expand(compute), project.root);
    layout->actions = Plan::Compile(ExpandActions(compute.actions));
    layout->rewards = Plan::Compile(ExpandRewards(compute.rewards));
    layout->axes = AxesOf(task.effective);
    for (schema::ComputeCommand const& command : compute.actions.commands) layout->commands.push_back(command.component);
    Placer placer;
    layout->observationInputs = placer.Place(compute.signals, compute.inputs);
    layout->observationReadsRow = std::all_of(compute.inputs.begin(), compute.inputs.end(),
        [](schema::ZoneInput const& input) { return schema::OfTheGame(input.moment); });
    layout->actionInputs = placer.Place(compute.actions.signals, compute.actions.inputs);
    layout->rewardInputs = placer.Place(compute.rewards.signals, compute.rewards.inputs);
    layout->signals = placer.Names();
    environment::ComputedSizes sizes;
    sizes.observation = task.effective.observation.size;
    sizes.rewardChannels = task.effective.rewards.size();
    sizes.channels = ChannelsOf(task);
    auto library = environment::EnvironmentLibrary::OpenComputed(project, file, std::move(sizes),
        [layout] { return std::make_unique<ComputedState>(layout); });
    layout->agents = library->Info().agentCapacity;
    layout->written = library->WrittenObservationSize();
    layout->observationSize = library->Info().observationSize;
    std::string const described = library->DescribeSignals(project.root);
    if (described.empty())
        throw std::runtime_error(file.filename().string() + " describes no signals, and " + project.compute
            + " computes from them: build the game with Describe and Write");
    layout->catalog = schema::ParseSignalCatalog(described, file.filename().string());
    schema::RequireSignals(compute, layout->catalog, file.filename().string());
    return library;
}

} // namespace ppokit::compute
