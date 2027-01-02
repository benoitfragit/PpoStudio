// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief MAPPO team learner: the critic input of a team, the steps of its episodes and its updates.
 */
#include "ppokit/graph/team_graph_learner.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace ppokit::graph {

runtime::TeamPpoSettings TeamSettingsOf(core::PpoSettings const& settings) noexcept
{
    runtime::TeamPpoSettings team;
    team.gamma = static_cast<float>(settings.gamma);
    team.lambda = static_cast<float>(settings.lambda);
    team.clip = static_cast<float>(settings.clip);
    team.entropyCoefficient = static_cast<float>(settings.entropyCoefficient);
    team.targetKl = static_cast<float>(settings.targetKl);
    team.epochs = settings.epochs;
    team.minibatch = settings.minibatch;
    team.entropySchedule = settings.entropySchedule;
    team.finalEntropyCoefficient = static_cast<float>(settings.finalEntropyCoefficient);
    team.entropyScheduleUpdates = settings.entropyScheduleUpdates;
    team.valueNormalization = settings.valueNormalization;
    team.valueClip = static_cast<float>(settings.valueClip);
    return team;
}

TeamCriticBuilder::TeamCriticBuilder(schema::TeamCriticSpec const& spec, schema::InputLayout const& critic,
    std::size_t capacity)
    : width_(spec.width), capacity_(capacity), criticSize_(critic.size),
      ownOffset_(critic.groups.at(spec.own).offset), meanOffset_(critic.groups.at(spec.mean).offset),
      maxOffset_(critic.groups.at(spec.max).offset),
      livingOffset_(critic.groups.at(spec.livingFraction).offset),
      teamOffset_(critic.groups.at(spec.teamFraction).offset), mean_(spec.width), maximum_(spec.width)
{
}

void TeamCriticBuilder::Build(float const* features, std::vector<bool> const& members, std::vector<bool> const& alive,
    float* critics, std::size_t first)
{
    std::fill(mean_.begin(), mean_.end(), 0.F);
    std::fill(maximum_.begin(), maximum_.end(), -std::numeric_limits<float>::infinity());
    std::size_t living = 0;
    std::size_t memberCount = 0;
    for (std::size_t agent = 0; agent < capacity_; ++agent)
    {
        memberCount += members[first + agent] ? 1 : 0;
        if (!alive[first + agent])
        {
            continue;
        }
        ++living;
        float const* const row = features + agent * width_;
        for (std::size_t feature = 0; feature < width_; ++feature)
        {
            mean_[feature] += row[feature];
            maximum_[feature] = std::max(maximum_[feature], row[feature]);
        }
    }
    float const inverseLiving = InverseOf(living);
    float const livingFraction = static_cast<float>(living) / static_cast<float>(capacity_);
    float const teamFraction = static_cast<float>(memberCount) / static_cast<float>(capacity_);
    std::fill(critics, critics + capacity_ * criticSize_, 0.F);
    for (std::size_t agent = 0; agent < capacity_; ++agent)
    {
        if (!members[first + agent])
        {
            continue;
        }
        float* const critic = critics + agent * criticSize_;
        float const* const row = features + agent * width_;
        for (std::size_t feature = 0; feature < width_; ++feature)
        {
            // A destroyed member's own block stays zero: that is how the critic sees its death.
            if (alive[first + agent])
            {
                critic[ownOffset_ + feature] = row[feature];
            }
            critic[meanOffset_ + feature] = mean_[feature] * inverseLiving;
            critic[maxOffset_ + feature] = living == 0 ? 0.F : maximum_[feature];
        }
        critic[livingOffset_] = livingFraction;
        critic[teamOffset_] = teamFraction;
    }
}

float TeamCriticBuilder::InverseOf(std::size_t living) noexcept
{
    if (living == 0)
    {
        return 0.F;
    }
    return 1.F / static_cast<float>(living);
}

TeamGraphLearner::TeamGraphLearner(schema::TaskSchema const& task, schema::BlockGraphSchema const& graphs,
    core::PpoSettings const& settings, std::size_t teamSteps, std::size_t environments,
    std::size_t sequenceLength)
    : capacity_(RequireTeam(task, graphs)), environments_(RequireEnvironments(teamSteps, environments)),
      rows_(capacity_ * environments_), observationSize_(task.observation.size),
      criticSize_(task.critic->size), actionSize_(task.actionSize), seed_(settings.seed), schedule_(settings),
      models_(schema::BuildGraph(graphs.actor), schema::BuildGraph(graphs.critic),
          schema::MakeInputSlices(graphs.actor, "actor", task), schema::MakeCriticInputSlices(graphs.critic, task),
          ModelSettings(settings, capacity_ * teamSteps), observationSize_, criticSize_, actionSize_,
          schema::MakeActionHeads(task)),
      random_(settings.seed),
      trainer_(models_, random_, rows_, teamSteps / environments_, TeamSettingsOf(settings), models_.Heads()),
      critics_(*graphs.teamCritic, *task.critic, capacity_),
      featureNode_(models_.Actor().Find(graphs.teamCritic->features)), featureWidth_(graphs.teamCritic->width),
      members_(rows_, false), alive_(rows_, false), peekMembers_(capacity_), peekAlive_(capacity_), presence_(rows_),
      observationRows_(rows_, nullptr), actingRows_(rows_, nullptr), criticRows_(rows_, nullptr),
      means_(rows_ * models_.OutputSize()),
      features_(rows_ * featureWidth_), criticValues_(rows_ * criticSize_),
      rewards_(rows_), ends_(rows_), actions_(environments_ == 1 ? 0 : rows_ * actionSize_),
      episodeStarts_(environments_, true), stateSize_(models_.ActorStateSize())
{
    models_.NormalizeObservations(schema::ObservationNormalization(task));
    randomAtLastUpdate_ = random_.Engine();
    if (stateSize_ != 0)
    {
        ReserveMemory(teamSteps / environments_, sequenceLength);
    }
    if (CriticRecurrent())
    {
        trainer_.UseCriticSequences(sequenceLength, models_.CriticStateSize());
        if (Recurrent() && environments_ == 1)
        {
            peekStates_.resize(capacity_);
            zeroState_.resize(stateSize_);
        }
    }
    if (Recurrent() || CriticRecurrent())
    {
        sequenceLength_ = sequenceLength;
        models_.ReserveSequences(sequenceLength);
    }
}

void TeamGraphLearner::StartEpisodes() noexcept
{
    std::fill(playState_.begin(), playState_.end(), 0.F);
    std::fill(playing_.begin(), playing_.end(), std::uint8_t{0});
}

void TeamGraphLearner::SetDiagnostics(runtime::TeamDiagnostics* diagnostics)
{
    RequireBoundary("configure team diagnostics");
    if (diagnostics) diagnostics->Attach(models_, Settings().minibatch, capacity_);
    trainer_.SetDiagnostics(nullptr);
    diagnostics_ = diagnostics;
}

void TeamGraphLearner::Act(float const* observations, std::uint8_t const* available, float* actions, bool deterministic)
{
    RequireSingleEnvironment();
    Act(&observations, &available, &actions, deterministic);
}

void TeamGraphLearner::Act(float const* const* observations, std::uint8_t const* const* available,
    float* const* actions, bool deterministic)
{
    if (deterministic)
    {
        ActMeans(observations, available, actions);
        return;
    }
    if (trainer_.RolloutFull())
    {
        throw std::logic_error("PPOKit team learner: the rollout is full, update first");
    }
    for (std::size_t environment = 0; environment < environments_; ++environment)
    {
        if (episodeStarts_[environment])
        {
            BeginEpisode(environment, available[environment]);
        }
        ReadTeam(environment, observations[environment], available[environment]);
    }
    BuildCritics();
    if (stateSize_ != 0)
    {
        AdvanceMemory();
    }
    for (std::size_t row = 0; row < rows_; ++row)
    {
        presence_[row] = PresenceOf(row);
    }
    if (trainer_.AtUpdateBoundary())
    {
        ScheduleDiagnostics();
    }
    trainer_.ChooseActionsFromMeans(observationRows_.data(), means_.data(), criticRows_.data(), presence_.data(),
        ActionStorage(actions));
    DeliverActions(actions);
}

bool TeamGraphLearner::Observe(float const* observations, std::uint8_t const* available, double const* rewards,
    runtime::StepEnd end)
{
    RequireSingleEnvironment();
    return Observe(&observations, &available, &rewards, &end);
}

bool TeamGraphLearner::Observe(float const* const* observations, std::uint8_t const* const* available,
    double const* const* rewards, runtime::StepEnd const* ends)
{
    for (std::size_t environment = 0; environment < environments_; ++environment)
    {
        ReadTeam(environment, observations[environment], available[environment]);
    }
    BuildCritics(ends);
    for (std::size_t environment = 0; environment < environments_; ++environment)
    {
        ReadRewards(environment, rewards[environment], ends[environment]);
    }
    bool const updated = ObserveStep();
    for (std::size_t environment = 0; environment < environments_; ++environment)
    {
        episodeStarts_[environment] = runtime::EndsEpisode(ends[environment]);
    }
    if (updated)
    {
        CountUpdate();
    }
    return updated;
}

void TeamGraphLearner::Update()
{
    if (!trainer_.RolloutFull())
    {
        throw std::logic_error("PPOKit team learner: an update requires a full rollout");
    }
    ReplayDecisions();
    UpdateGuarded([this] { trainer_.UpdateFull(); });
    CountUpdate();
}

void TeamGraphLearner::RestartEpisode()
{
    RequireBoundary("restart an episode");
    std::fill(episodeStarts_.begin(), episodeStarts_.end(), true);
    ClearMemory();
}

void TeamGraphLearner::PeekCritic(float const* observations, std::uint8_t const* available, std::uint8_t const* members,
    float* values, float* inputs)
{
    RequireSingleEnvironment();
    if (Recurrent() && !CriticRecurrent())
    {
        throw std::logic_error("PPOKit team learner: the critic of an actor with memory cannot be peeked "
                               "(its input follows the memory of the actor)");
    }
    members_.swap(peekMembers_);
    alive_.swap(peekAlive_);
    std::uint8_t const* const team = members != nullptr ? members : available;
    for (std::size_t agent = 0; agent < capacity_; ++agent)
    {
        members_[agent] = team[agent] != 0;
    }
    try
    {
        PeekTeam(observations, available, values, inputs);
    }
    catch (...)
    {
        members_.swap(peekMembers_);
        alive_.swap(peekAlive_);
        throw;
    }
    members_.swap(peekMembers_);
    alive_.swap(peekAlive_);
}

std::size_t TeamGraphLearner::RequireTeam(schema::TaskSchema const& task, schema::BlockGraphSchema const& graphs)
{
    if (task.maximumAgents < 2 || !task.critic || !graphs.teamCritic)
    {
        throw std::invalid_argument("PPOKit team learner: a team task (agents.max above 1, a \"critic\" "
                                    "input) and a \"team_critic\" section in network.json are required");
    }
    return task.maximumAgents;
}

std::size_t TeamGraphLearner::RequireEnvironments(std::size_t teamSteps, std::size_t environments)
{
    if (environments == 0 || teamSteps % environments != 0)
    {
        throw std::invalid_argument("PPOKit team learner: " + std::to_string(teamSteps)
            + " team steps per update do not split equally between " + std::to_string(environments)
            + " environments");
    }
    return environments;
}

core::PpoSettings TeamGraphLearner::ModelSettings(core::PpoSettings settings, std::size_t rows) noexcept
{
    settings.minibatch = std::min(settings.minibatch, std::max<std::size_t>(rows, 1));
    return settings;
}

void TeamGraphLearner::RequireSingleEnvironment() const
{
    if (environments_ != 1)
    {
        throw std::logic_error("PPOKit team learner: " + std::to_string(environments_)
            + " environments step together; give one buffer per environment");
    }
}

std::string TeamGraphLearner::EnvironmentName(std::size_t environment) const
{
    return environments_ == 1 ? std::string() : " of environment " + std::to_string(environment);
}

void TeamGraphLearner::BeginEpisode(std::size_t environment, std::uint8_t const* available)
{
    std::size_t const first = environment * capacity_;
    bool anyMember = false;
    for (std::size_t agent = 0; agent < capacity_; ++agent)
    {
        members_[first + agent] = available[agent] != 0;
        anyMember = anyMember || available[agent] != 0;
    }
    if (!anyMember)
    {
        throw std::invalid_argument(
            "PPOKit team learner: an episode" + EnvironmentName(environment) + " starts without any agent");
    }
    episodeStarts_[environment] = false;
    // A new episode starts from a cleared memory (nothing to clear without one).
    std::fill_n(actorState_.data() + first * stateSize_, capacity_ * stateSize_, 0.F);
}

void TeamGraphLearner::ReadTeam(std::size_t environment, float const* observations, std::uint8_t const* available)
{
    std::size_t const first = environment * capacity_;
    for (std::size_t agent = 0; agent < capacity_; ++agent)
    {
        std::size_t const row = first + agent;
        bool const present = available[agent] != 0;
        if (present && !members_[row])
        {
            throw std::invalid_argument("PPOKit team learner: agent " + std::to_string(agent)
                + EnvironmentName(environment)
                + " appeared during an episode (the team is fixed at the episode's first step)");
        }
        alive_[row] = present;
        observationRows_[row] = members_[row] ? observations + agent * observationSize_ : nullptr;
        criticRows_[row] = criticValues_.data() + row * criticSize_;
    }
}

float const* const* TeamGraphLearner::ActorRows(runtime::StepEnd const* ends) noexcept
{
    if (!models_.SkipsInactiveRows())
    {
        return observationRows_.data();
    }
    for (std::size_t row = 0; row < rows_; ++row)
    {
        // Nothing follows a terminated episode: the value of its last observation counts for nothing.
        bool const over = ends != nullptr && ends[row / capacity_] == runtime::StepEnd::Terminated;
        actingRows_[row] = alive_[row] && !over ? observationRows_[row] : nullptr;
    }
    return actingRows_.data();
}

void TeamGraphLearner::BuildCritics(runtime::StepEnd const* ends, float const* const* actorStates)
{
    try
    {
        RunActor(ActorRows(ends), actorStates);
    }
    catch (RefusedRow const& refused)
    {
        RefuseAgent(refused);
    }
    for (std::size_t environment = 0; environment < environments_; ++environment)
    {
        std::size_t const first = environment * capacity_;
        critics_.Build(features_.data() + first * featureWidth_, members_, alive_,
            criticValues_.data() + first * criticSize_, first);
    }
}

void TeamGraphLearner::RefuseAgent(RefusedRow const& refused) const
{
    std::size_t const row = refused.Row();
    throw refused.At(row, "agent " + std::to_string(row % capacity_) + EnvironmentName(row / capacity_));
}

void TeamGraphLearner::RunActor(float const* const* observations, float const* const* actorStates)
{
    if (stateSize_ != 0)
    {
        // From the state of each agent, which stays where it is: Act moves it (AdvanceMemory),
        // Observe only looks at what the next observations give from it.
        models_.ActorMeansAndFeaturesFromStates(observations, actorStates ? actorStates : stateRows_.data(),
            rows_, means_.data(), nextState_.data(), featureNode_, featureWidth_, features_.data());
    }
    else
    {
        models_.ActorMeansAndFeatures(observations, rows_, means_.data(), featureNode_, featureWidth_,
            features_.data());
    }
}

void TeamGraphLearner::PeekTeam(float const* observations, std::uint8_t const* available, float* values, float* inputs)
{
    ReadTeam(0, observations, available);
    if (Recurrent())
    {
        // Act has already advanced the live actor. A pending decision is inspected from
        // the state recorded just before it. At a new episode BeginEpisode has yet to run.
        std::size_t const first = trainer_.CollectedTeamSteps() * rows_;
        for (std::size_t row = 0; row < rows_; ++row)
        {
            peekStates_[row] = trainer_.HasPendingAction() ? rolloutStates_.data() + (first + row) * stateSize_
                : episodeStarts_[0] ? zeroState_.data() : stateRows_[row];
        }
    }
    BuildCritics(nullptr, peekStates_.data());
    for (std::size_t agent = 0; agent < capacity_; ++agent)
    {
        if (!members_[agent]) criticRows_[agent] = nullptr;
    }
    trainer_.PeekCriticValues(criticRows_.data(), values);
    for (std::size_t agent = 0; agent < capacity_; ++agent)
    {
        if (members_[agent])
        {
            values[agent] = static_cast<float>(trainer_.ValueStatistics().Denormalize(values[agent]));
        }
    }
    if (inputs != nullptr)
    {
        std::copy_n(criticValues_.data(), capacity_ * criticSize_, inputs);
    }
}

bool TeamGraphLearner::ObserveStep()
{
    bool const fillsRollout = trainer_.CollectedTeamSteps() + 1 == trainer_.TeamSteps();
    if (!fillsRollout || trainer_.HoldsRollout())
    {
        return trainer_.Observe(criticRows_.data(), rewards_.data(), ends_.data());
    }
    bool updated = false;
    UpdateGuarded([this, &updated] { updated = trainer_.Observe(criticRows_.data(), rewards_.data(), ends_.data()); });
    return updated;
}

void TeamGraphLearner::CountUpdate()
{
    ++updates_;
    AdaptActorLearningRate();
}

void TeamGraphLearner::ScheduleDiagnostics()
{
    if (diagnostics_ == nullptr)
    {
        return;
    }
    bool const due = diagnostics_->Due(updates_);
    if (due) diagnostics_->Begin();
    trainer_.SetDiagnostics(due ? diagnostics_ : nullptr);
}

void TeamGraphLearner::ReplayDecisions()
{
    ScheduleDiagnostics();
    if (diagnostics_ == nullptr || !diagnostics_->Due(updates_))
    {
        return;
    }
    std::vector<float> states(rolloutStates_.begin(), rolloutStates_.begin() + static_cast<std::ptrdiff_t>(rows_ * stateSize_));
    std::vector<float const*> observations(rows_, nullptr);
    std::vector<float const*> from(rows_, nullptr);
    for (std::size_t step = 0; step < trainer_.TeamSteps(); ++step)
    {
        for (std::size_t row = 0; row < rows_; ++row)
        {
            auto const& transition = Rollout()[step * rows_ + row];
            observations[row] = transition.learnable ? transition.observation.data() : nullptr;
            from[row] = states.data() + row * stateSize_;
        }
        if (stateSize_ != 0)
        {
            models_.ActorMeansFromStates(observations.data(), from.data(), rows_, means_.data(), nextState_.data());
        }
        else
        {
            models_.ActorMeans(observations.data(), rows_, means_.data());
        }
        trainer_.ReplayDecisions(step, means_.data());
        for (std::size_t row = 0; row < rows_; ++row)
        {
            // The memory of an agent that did not act, and of a new episode, is empty (AdvanceMemory, BeginEpisode).
            bool const continues = observations[row] != nullptr && !runtime::EndsEpisode(Rollout()[step * rows_ + row].end);
            for (std::size_t value = row * stateSize_; value < (row + 1) * stateSize_; ++value)
            {
                states[value] = continues ? nextState_[value] : 0.F;
            }
        }
    }
}

void TeamGraphLearner::ReadRewards(std::size_t environment, double const* rewards, runtime::StepEnd end)
{
    std::size_t const first = environment * capacity_;
    for (std::size_t agent = 0; agent < capacity_; ++agent)
    {
        std::size_t const row = first + agent;
        float const reward = static_cast<float>(rewards[agent]);
        if (members_[row] && !std::isfinite(reward))
        {
            throw std::invalid_argument("PPOKit team learner: non-finite reward for agent "
                + std::to_string(agent) + EnvironmentName(environment));
        }
        rewards_[row] = members_[row] ? reward : 0.F;
        ends_[row] = end;
    }
}

runtime::AgentPresence TeamGraphLearner::PresenceOf(std::size_t row) const noexcept
{
    if (!members_[row])
    {
        return runtime::AgentPresence::Absent;
    }
    return alive_[row] ? runtime::AgentPresence::Active : runtime::AgentPresence::Destroyed;
}

float* TeamGraphLearner::ActionStorage(float* const* actions) noexcept
{
    return environments_ == 1 ? actions[0] : actions_.data();
}

void TeamGraphLearner::DeliverActions(float* const* actions) const noexcept
{
    if (environments_ == 1)
    {
        return;
    }
    std::size_t const teamValues = capacity_ * actionSize_;
    for (std::size_t environment = 0; environment < environments_; ++environment)
    {
        std::copy_n(actions_.data() + environment * teamValues, teamValues, actions[environment]);
    }
}

void TeamGraphLearner::ActMeans(float const* const* observations, std::uint8_t const* const* available,
    float* const* actions)
{
    if (!trainer_.AtUpdateBoundary())
    {
        throw std::logic_error("PPOKit team learner: deterministic actions only between two rollouts");
    }
    for (std::size_t environment = 0; environment < environments_; ++environment)
    {
        for (std::size_t agent = 0; agent < capacity_; ++agent)
        {
            observationRows_[environment * capacity_ + agent] = available[environment][agent] != 0
                ? observations[environment] + agent * observationSize_
                : nullptr;
        }
    }
    if (stateSize_ != 0)
    {
        PlayWithMemory(ActionStorage(actions));
    }
    else
    {
        try
        {
            trainer_.ChooseDeterministicActions(observationRows_.data(), ActionStorage(actions));
        }
        catch (RefusedRow const& refused)
        {
            RefuseAgent(refused);
        }
    }
    DeliverActions(actions);
}

void TeamGraphLearner::ReserveMemory(std::size_t stepsPerEnvironment, std::size_t sequenceLength)
{
    actorState_.assign(rows_ * stateSize_, 0.F);
    nextState_.assign(rows_ * stateSize_, 0.F);
    playState_.assign(rows_ * stateSize_, 0.F);
    playing_.assign(rows_, 0);
    rolloutStates_.assign(stepsPerEnvironment * rows_ * stateSize_, 0.F);
    stateRows_.assign(rows_, nullptr);
    playRows_.assign(rows_, nullptr);
    for (std::size_t row = 0; row < rows_; ++row)
    {
        stateRows_[row] = actorState_.data() + row * stateSize_;
        playRows_[row] = playState_.data() + row * stateSize_;
    }
    trainer_.UseActorSequences(sequenceLength, rolloutStates_.data(), stateSize_);
}

void TeamGraphLearner::AdvanceMemory() noexcept
{
    std::size_t const stepRows = rows_ * stateSize_;
    std::copy_n(actorState_.data(), stepRows, rolloutStates_.data() + trainer_.CollectedTeamSteps() * stepRows);
    for (std::size_t row = 0; row < rows_; ++row)
    {
        float* const state = actorState_.data() + row * stateSize_;
        if (alive_[row])
        {
            std::copy_n(nextState_.data() + row * stateSize_, stateSize_, state);
        }
        else
        {
            std::fill_n(state, stateSize_, 0.F);
        }
    }
}

void TeamGraphLearner::PlayWithMemory(float* actions)
{
    for (std::size_t row = 0; row < rows_; ++row)
    {
        bool const present = observationRows_[row] != nullptr;
        if (present && playing_[row] == 0)
        {
            std::fill_n(playState_.data() + row * stateSize_, stateSize_, 0.F);
        }
        playing_[row] = present ? 1 : 0;
    }
    try
    {
        models_.ActorMeansFromStates(observationRows_.data(), playRows_.data(), rows_, means_.data(),
            nextState_.data());
    }
    catch (RefusedRow const& refused)
    {
        RefuseAgent(refused);
    }
    for (std::size_t row = 0; row < rows_; ++row)
    {
        if (observationRows_[row] != nullptr)
        {
            std::copy_n(nextState_.data() + row * stateSize_, stateSize_, playState_.data() + row * stateSize_);
        }
    }
    trainer_.ChooseDeterministicActionsFromMeans(observationRows_.data(), means_.data(), actions);
}

void TeamGraphLearner::ClearMemory() noexcept
{
    std::fill(actorState_.begin(), actorState_.end(), 0.F);
    trainer_.ClearCriticMemory();
    StartEpisodes();
}

void TeamGraphLearner::AdaptActorLearningRate()
{
    runtime::TeamUpdateStatistics const& statistics = trainer_.LastUpdate();
    lastOptimization_ = models_.Optimization();
    if (schedule_.learningRateSchedule != core::LearningRateSchedule::KlAdaptive || statistics.learnableRows == 0)
    {
        return;
    }
    models_.SetActorLearningRate(core::AdaptLearningRate(lastOptimization_.actorLearningRate,
        static_cast<double>(statistics.approximateKl) + static_cast<double>(statistics.normalizationKl),
        schedule_.targetKl, schedule_.minimumActorLearningRate,
        schedule_.maximumActorLearningRate));
}

} // namespace ppokit::graph
