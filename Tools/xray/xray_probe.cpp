// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The decision X-ray probe: shadow learners of the graph backends and their records.
 */
#include "xray_probe.hpp"

#include "ppokit/abi/step_end.h"
#include "ppokit/artifacts/artifact.hpp"
#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/graph/graph_learner.hpp"
#include "ppokit/graph/team_graph_learner.hpp"
#include "ppokit/network/network_abi.h"
#include "ppokit/schema/project.hpp"

#include <algorithm>
#include <cstring>
#include <exception>
#include <optional>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace ppokit::tools {

std::filesystem::path TrainingArtifactFor(schema::Project const& project, std::filesystem::path const& policyFile)
{
    std::filesystem::path const sibling = policyFile.parent_path() / "training.ppokit";
    std::error_code error;
    if (std::filesystem::is_regular_file(sibling, error)) return sibling;
    if (error && error != std::errc::no_such_file_or_directory) return {};
    std::filesystem::path const latest = project.LatestCheckpoint();
    if (std::filesystem::is_regular_file(latest, error)) return latest;
    return {};
}

namespace {

/** @brief Backend name of a graph network DLL built for one task (ppokit_add_network_library). */
constexpr std::string_view FixedGraphBackend = "graph";
/** @brief Team steps of the shadow's rollout: it never samples, as the DLL's team policy. */
constexpr std::size_t ShadowTeamSteps = 1;

constexpr char NoTrainingArtifact[] =
    "no training artifact was given: a policy artifact holds the actor alone";
constexpr char NoCritic[] = "DQN trains no critic: the action values are the outputs of the actor";
constexpr char NoCriticToCopy[] = "imitation trains no critic: a copy needs no value";
constexpr char CriticOfActions[] =
    "SAC trains critics that value an action in a state: there is no value of the state alone";
constexpr char CriticWithMemory[] =
    "the critic has a memory (GRU or LSTM): its value is not computed by X-ray version 1";
constexpr char TeamWithMemory[] =
    "the actor of the team has a memory (GRU or LSTM): its critic input and value are not computed by X-ray version 1";

/** @brief Every value of a graph's parameters, one tensor after the other. */
std::vector<float> ParameterValues(std::vector<graph::Parameter*> const& parameters)
{
    std::vector<float> values;
    for (graph::Parameter const* const parameter : parameters)
    {
        values.insert(values.end(), parameter->value.begin(), parameter->value.end());
    }
    return values;
}

bool SameBits(std::vector<float> const& left, std::vector<float> const& right) noexcept
{
    return left.size() == right.size()
        && (left.empty() || std::memcmp(left.data(), right.data(), left.size() * sizeof(float)) == 0);
}

bool Present(std::uint8_t const* available, std::size_t agent) noexcept
{
    return available == nullptr || available[agent] != 0;
}

/** @brief The shadow of one kind of learner: what the probe asks of it. */
class Shadow
{
public:
    virtual ~Shadow() = default;
    /** @brief True when the networks have a memory. */
    virtual bool Recurrent() const noexcept = 0;
    /** @brief Why this architecture gives no value in version 1; null when it does. */
    virtual char const* ValueLimit() const noexcept = 0;
    /** @brief True when Decide fills the critic input of the rows. */
    virtual bool FillsCriticInput() const noexcept = 0;
    /** @brief Loads a training artifact; its header, read with the bytes loaded. */
    virtual artifacts::ArtifactHeader LoadTraining(
        std::filesystem::path const& file, artifacts::ArtifactIdentity const& identity) = 0;
    /** @brief Loads the actor of a policy file; its header, read with the bytes loaded. */
    virtual artifacts::ArtifactHeader LoadPolicy(
        std::filesystem::path const& file, artifacts::ArtifactIdentity const& identity) = 0;
    /** @brief The actor's parameters, to tell whether two files hold the same actor. */
    virtual std::vector<float> ActorParameters() = 0;
    virtual void StartEpisode() = 0;
    /**
     * @brief Runs the shadow on one state.
     * @param valued True when the value field is to be filled.
     * @param actions Receives the deterministic action of every agent row.
     * @param rows The rows of the record: receives the distribution, value and critic input
     *        fields of the agents concerned; the other fields are the probe's.
     */
    virtual void Decide(float const* observations, std::uint8_t const* available, bool valued, float* actions,
        float* rows) = 0;
    /** @brief Value (and critic input) of the state an episode was truncated in, into `rows`. */
    virtual void ValueFinal(float const* observations, std::uint8_t const* available, float* rows) = 0;
};

/** @brief Shadow of the single-agent graph policy (ppokit_policy_act). */
class SingleShadow final : public Shadow
{
public:
    SingleShadow(XrayProbeSetup const& setup, view::XrayLayout const& layout)
        : layout_(layout),
          learner_(schema::BuildGraph(setup.graphs->actor), schema::BuildGraph(setup.graphs->critic),
              schema::MakePolicyLayout(*setup.graphs, *setup.task), core::InferenceSettings(setup.settings),
              setup.task->observation.size, setup.task->actionSize)
    {
        learner_.SetSequenceLength(setup.sequenceLength);
        // Handing out the critic graph only makes Value evaluate it at every call: same values.
        criticMemory_ = learner_.Critic().StateSize() != 0;
    }

    bool Recurrent() const noexcept override { return learner_.Recurrent(); }
    char const* ValueLimit() const noexcept override
    {
        return learner_.CriticReadsAction() ? CriticOfActions : criticMemory_ ? CriticWithMemory : nullptr;
    }
    bool FillsCriticInput() const noexcept override { return false; }

    artifacts::ArtifactHeader LoadTraining(
        std::filesystem::path const& file, artifacts::ArtifactIdentity const& identity) override
    {
        return learner_.LoadTraining(file, identity);
    }

    artifacts::ArtifactHeader LoadPolicy(
        std::filesystem::path const& file, artifacts::ArtifactIdentity const& identity) override
    {
        return learner_.LoadPolicy(file, identity);
    }

    std::vector<float> ActorParameters() override { return ParameterValues(learner_.Actor().Parameters()); }
    void StartEpisode() override { learner_.StartEpisodes(); }

    void Decide(float const* observations, std::uint8_t const*, bool valued, float* actions, float* rows) override
    {
        // The call of ppokit_policy_act in deterministic play; the distribution stays bound to it.
        learner_.Mean(observations, actions);
        heads::HeadOutputs const& outputs = learner_.Distribution().Outputs();
        if (layout_.gaussianSize != 0)
        {
            std::copy_n(outputs.gaussianMeans, layout_.gaussianSize, rows + layout_.GaussianMean());
            std::copy_n(outputs.gaussianLogStd, layout_.gaussianSize, rows + layout_.GaussianLogStd());
        }
        if (layout_.bernoulliSize != 0)
        {
            std::copy_n(outputs.bernoulliLogits, layout_.bernoulliSize, rows + layout_.BernoulliLogit());
        }
        if (layout_.categoricalLogits != 0)
        {
            std::copy_n(outputs.categoricalLogits, layout_.categoricalLogits, rows + layout_.CategoricalLogit());
        }
        if (valued)
        {
            rows[layout_.Value()] = static_cast<float>(learner_.Value(observations));
        }
    }

    void ValueFinal(float const* observations, std::uint8_t const*, float* rows) override
    {
        rows[layout_.Value()] = static_cast<float>(learner_.Value(observations));
    }

private:
    view::XrayLayout layout_;
    graph::GraphLearnerCore learner_;
    bool criticMemory_ = false;
};

/** @brief Shadow of the team graph policy (ppokit_team_policy_act) and of its centralized critic. */
class TeamShadow final : public Shadow
{
public:
    TeamShadow(XrayProbeSetup const& setup, view::XrayLayout const& layout)
        : layout_(layout),
          learner_(*setup.task, *setup.graphs, core::InferenceSettings(setup.settings), ShadowTeamSteps, 1,
              setup.sequenceLength),
          members_(layout.agents, 0), values_(layout.agents, 0.F), critics_(layout.agents * layout.criticSize, 0.F)
    {
    }

    bool Recurrent() const noexcept override { return learner_.Recurrent(); }
    char const* ValueLimit() const noexcept override
    {
        return learner_.Recurrent() ? TeamWithMemory : learner_.CriticRecurrent() ? CriticWithMemory : nullptr;
    }
    bool FillsCriticInput() const noexcept override { return !learner_.Recurrent(); }

    artifacts::ArtifactHeader LoadTraining(
        std::filesystem::path const& file, artifacts::ArtifactIdentity const& identity) override
    {
        return learner_.LoadTraining(file, identity);
    }

    artifacts::ArtifactHeader LoadPolicy(
        std::filesystem::path const& file, artifacts::ArtifactIdentity const& identity) override
    {
        return learner_.LoadPolicy(file, identity);
    }

    std::vector<float> ActorParameters() override { return ParameterValues(learner_.Models().Actor().Parameters()); }

    void StartEpisode() override
    {
        learner_.StartEpisodes();
        std::fill(members_.begin(), members_.end(), std::uint8_t{0});
    }

    void Decide(float const* observations, std::uint8_t const* available, bool valued, float* actions,
        float* rows) override
    {
        JoinTeam(available);
        // The call of ppokit_team_policy_act; an actor with memory leaves its outputs in Means().
        learner_.Act(observations, available, actions, true);
        if (!learner_.Recurrent())
        {
            // The same actor pass, kept this time, with the critic input and value of each member.
            PeekCritic(observations, available, valued, rows);
        }
        std::size_t const outputs = learner_.Models().OutputSize();
        for (std::size_t agent = 0; agent < layout_.agents; ++agent)
        {
            if (available[agent] != 0)
            {
                CopyDistribution(learner_.Means() + agent * outputs, rows + agent * layout_.RowFloats());
            }
        }
    }

    void ValueFinal(float const* observations, std::uint8_t const* available, float* rows) override
    {
        if (!learner_.Recurrent())
        {
            JoinTeam(available);
            PeekCritic(observations, available, true, rows);
        }
    }

private:
    /** @brief The team of an episode: the agents seen available since its start. */
    void JoinTeam(std::uint8_t const* available) noexcept
    {
        for (std::size_t agent = 0; agent < layout_.agents; ++agent)
        {
            members_[agent] = (members_[agent] != 0 || available[agent] != 0) ? 1 : 0;
        }
    }

    /** @brief Critic input, and value when `valued`, of every member into its row. */
    void PeekCritic(float const* observations, std::uint8_t const* available, bool valued, float* rows)
    {
        learner_.PeekCritic(observations, available, members_.data(), values_.data(), critics_.data());
        for (std::size_t agent = 0; agent < layout_.agents; ++agent)
        {
            float* const row = rows + agent * layout_.RowFloats();
            std::copy_n(critics_.data() + agent * layout_.criticSize, layout_.criticSize, row + layout_.CriticInput());
            if (valued)
            {
                row[layout_.Value()] = values_[agent];
            }
        }
    }

    /** @brief One actor row (means, Bernoulli logits, categorical logits) and the learned log-std. */
    void CopyDistribution(float const* outputs, float* row)
    {
        std::copy_n(outputs, layout_.gaussianSize, row + layout_.GaussianMean());
        for (std::size_t component = 0; component < layout_.gaussianSize; ++component)
        {
            row[layout_.GaussianLogStd() + component] = learner_.Models().LogStd(component);
        }
        std::copy_n(outputs + layout_.gaussianSize, layout_.bernoulliSize, row + layout_.BernoulliLogit());
        std::copy_n(outputs + layout_.gaussianSize + layout_.bernoulliSize, layout_.categoricalLogits,
            row + layout_.CategoricalLogit());
    }

    view::XrayLayout layout_;
    graph::TeamGraphLearner learner_;
    std::vector<std::uint8_t> members_;
    std::vector<float> values_;
    std::vector<float> critics_;
};

std::vector<view::XrayGroup> GroupsOf(schema::InputLayout const& layout)
{
    std::vector<view::XrayGroup> groups;
    for (schema::ObservationGroup const& group : layout.groups)
    {
        groups.push_back({group.name, group.offset, group.features, group.capacity, group.featureNames});
    }
    return groups;
}

view::XrayHeads HeadsOf(schema::TaskSchema const& task)
{
    heads::ActionHeads const heads = schema::MakeActionHeads(task);
    view::XrayHeads described;
    described.gaussianAxes = heads.gaussianAxes;
    described.bernoulliAxes = heads.bernoulliAxes;
    for (heads::CategoricalComponent const& component : heads.categorical)
    {
        described.categorical.push_back({component.axis, component.categories, component.maskOffset});
    }
    return described;
}

/** @brief The part of the header the task and the settings give; the flags come with the shadow. */
view::XrayHeader DescribeTask(XrayProbeSetup const& setup)
{
    schema::TaskSchema const& task = *setup.task;
    view::XrayHeader header;
    header.taskContract = task.contract;
    header.gamma = setup.settings.gamma;
    header.lambda = setup.settings.lambda;
    header.agentCapacity = static_cast<std::uint32_t>(task.maximumAgents);
    header.observationGroups = GroupsOf(task.observation);
    for (schema::ActionGroup const& group : task.actions)
    {
        header.action.insert(header.action.end(), group.componentNames.begin(), group.componentNames.end());
    }
    header.heads = HeadsOf(task);
    for (schema::RewardChannel const& channel : task.rewards)
    {
        header.rewardChannels.push_back(channel.name);
    }
    if (task.maximumAgents > 1 && task.critic)
    {
        header.criticGroups = GroupsOf(*task.critic);
    }
    return header;
}

std::unique_ptr<Shadow> MakeShadow(XrayProbeSetup const& setup, view::XrayLayout const& layout)
{
    if (setup.task->maximumAgents > 1)
    {
        return std::make_unique<TeamShadow>(setup, layout);
    }
    return std::make_unique<SingleShadow>(setup, layout);
}

/**
 * @brief Whether a training artifact and a policy file are of one generation: written at the
 *        same update of the same run (their headers, the identity of the networks being
 *        checked by the loads), with the same actor.
 * @details The actor alone does not tell: an update that does not move the actor (every step
 * refused by the KL guard, a frozen actor), or a policy loaded over another training, leaves
 * the same actor beside a critic and statistics of another update or run.
 */
bool SameGeneration(artifacts::ArtifactHeader const& training, std::vector<float> const& trainedActor,
    artifacts::ArtifactHeader const& policy, std::vector<float> const& policyActor) noexcept
{
    return training.updates == policy.updates && training.seed == policy.seed && SameBits(trainedActor, policyActor);
}

/** @brief What loading a shadow tells: the header of the policy file and why there is no value. */
struct LoadedShadow final
{
    artifacts::ArtifactHeader policy;
    /** @brief Why the shadow gives no value, in words; empty when its critic is the policy's. */
    std::string valueNote;
};

/** @brief Loads the training artifact when there is one, then the policy file over it. */
LoadedShadow LoadShadow(Shadow& shadow, XrayProbeSetup const& setup, artifacts::ArtifactIdentity const& identity)
{
    LoadedShadow loaded;
    std::optional<artifacts::ArtifactHeader> training;
    std::vector<float> trainedActor;
    if (!setup.trainsCritic)
    {
        loaded.valueNote = setup.imitates ? NoCriticToCopy : NoCritic;
    }
    else if (shadow.ValueLimit() != nullptr)
    {
        loaded.valueNote = shadow.ValueLimit();
    }
    else if (setup.trainingFile.empty())
    {
        loaded.valueNote = NoTrainingArtifact;
    }
    else
    {
        try
        {
            // The header comes with the bytes loaded: a second reading could see the next publication.
            artifacts::ArtifactHeader header = shadow.LoadTraining(setup.trainingFile, identity);
            trainedActor = shadow.ActorParameters();
            training = std::move(header);
        }
        catch (std::exception const& failure)
        {
            loaded.valueNote = std::string("the training artifact does not load: ") + failure.what();
        }
    }
    // The actor is always the policy file's: the shadow then acts as the DLL whatever the critic.
    loaded.policy = shadow.LoadPolicy(setup.policyFile, identity);
    if (training && !SameGeneration(*training, trainedActor, loaded.policy, shadow.ActorParameters()))
    {
        loaded.valueNote = XrayOtherGenerationNote;
    }
    return loaded;
}

std::uint32_t EndCode(runtime::StepEnd end) noexcept
{
    switch (end)
    {
    case runtime::StepEnd::Terminated:
        return PPOKIT_STEP_TERMINATED;
    case runtime::StepEnd::Truncated:
        return PPOKIT_STEP_TRUNCATED;
    case runtime::StepEnd::Running:
        break;
    }
    return PPOKIT_STEP_RUNNING;
}

XrayProbeSetup const& RequireSetup(XrayProbeSetup const& setup)
{
    if (setup.task == nullptr || setup.graphs == nullptr)
    {
        throw std::invalid_argument("X-ray probe: a task and its networks are required");
    }
    return setup;
}

} // namespace

bool XrayBackendSupported(std::string_view backend) noexcept
{
    return backend == FixedGraphBackend || backend == std::string_view(PPOKIT_GRAPH_DYNAMIC_BACKEND);
}

/** @brief The shadow, the rows of the step in progress and the counts of the self-check. */
class XrayProbe::State final
{
public:
    explicit State(XrayProbeSetup const& setup)
        : header_(DescribeTask(RequireSetup(setup))), layout_(view::XrayLayoutOf(header_)),
          shadow_(MakeShadow(setup, layout_)), rows_(layout_.RecordFloats(), 0.F),
          shadowActions_(layout_.agents * layout_.actionSize, 0.F)
    {
        LoadedShadow loaded = LoadShadow(*shadow_, setup, schema::ArtifactIdentityOf(*setup.task, *setup.graphs));
        valueNote_ = std::move(loaded.valueNote);
        header_.policySha256 = artifacts::Sha256OfFile(setup.policyFile);
        header_.update = loaded.policy.updates;
        header_.hasValue = valueNote_.empty();
        header_.recurrent = shadow_->Recurrent();
        header_.hasCriticInput = layout_.criticSize != 0 && shadow_->FillsCriticInput();
    }

    void StartEpisode(std::uint32_t episode)
    {
        RequireClosed("StartEpisode");
        shadow_->StartEpisode();
        episode_ = episode;
        step_ = 0;
        started_ = true;
    }

    void Decide(float const* observations, std::uint8_t const* available, float const* actionTaken)
    {
        RequireClosed("Decide");
        if (!started_)
        {
            throw std::logic_error("X-ray probe: Decide needs StartEpisode first");
        }
        FillStates(observations, available, rows_);
        for (std::size_t agent = 0; agent < layout_.agents; ++agent)
        {
            std::copy_n(actionTaken + agent * layout_.actionSize, layout_.actionSize,
                rows_.data() + agent * layout_.RowFloats() + layout_.Action());
        }
        shadow_->Decide(observations, availability_.data(), header_.hasValue, shadowActions_.data(), rows_.data());
        ++decisions_;
        if (std::memcmp(shadowActions_.data(), actionTaken, shadowActions_.size() * sizeof(float)) != 0)
        {
            ++mismatches_;
        }
        pending_ = true;
    }

    void Close(double const* rewards, double const* channels, runtime::StepEnd end, float const* finalObservations,
        std::uint8_t const* finalAvailable)
    {
        if (!pending_)
        {
            throw std::logic_error("X-ray probe: Close needs Decide first");
        }
        for (std::size_t agent = 0; agent < layout_.agents; ++agent)
        {
            float* const row = rows_.data() + agent * layout_.RowFloats();
            row[layout_.Reward()] = static_cast<float>(rewards[agent]);
            for (std::size_t channel = 0; channel < layout_.rewardChannels; ++channel)
            {
                row[layout_.Channels() + channel] =
                    channels == nullptr ? 0.F : static_cast<float>(channels[agent * layout_.rewardChannels + channel]);
            }
        }
        pending_ = false;
        Write(EndCode(end), false, rows_.data());
        ++step_;
        if (runtime::EndsEpisode(end))
        {
            CloseEpisode(end, finalObservations, finalAvailable);
        }
    }

    bool Finish() { return writer_ != nullptr && writer_->Finish(Verified()); }
    bool Verified() const noexcept { return decisions_ != 0 && mismatches_ == 0; }

    view::XrayHeader header_;
    view::XrayLayout layout_;
    std::unique_ptr<Shadow> shadow_;
    std::string valueNote_;
    view::XrayWriter* writer_ = nullptr;
    /** @brief The rows of the last decision: complete once its step is closed. */
    std::vector<float> rows_;
    /** @brief The rows of the terminal record of the last episode. */
    std::vector<float> finalRows_;
    std::vector<float> shadowActions_;
    std::vector<std::uint8_t> availability_;
    std::uint64_t decisions_ = 0;
    std::uint64_t mismatches_ = 0;

private:
    void RequireClosed(char const* call) const
    {
        if (pending_)
        {
            throw std::logic_error(std::string("X-ray probe: ") + call + " needs the Close of the previous Decide");
        }
    }

    /** @brief Clears `rows`, then writes the availability and observation of every agent row. */
    void FillStates(float const* observations, std::uint8_t const* available, std::vector<float>& rows)
    {
        std::fill(rows.begin(), rows.end(), 0.F);
        availability_.assign(layout_.agents, 0);
        for (std::size_t agent = 0; agent < layout_.agents; ++agent)
        {
            float* const row = rows.data() + agent * layout_.RowFloats();
            availability_[agent] = Present(available, agent) ? 1 : 0;
            row[view::XrayLayout::Available] = availability_[agent] != 0 ? 1.F : 0.F;
            std::copy_n(observations + agent * layout_.observationSize, layout_.observationSize,
                row + view::XrayLayout::Observation);
        }
    }

    /** @brief The terminal record: the state the episode ended in and, when truncated, its value. */
    void CloseEpisode(runtime::StepEnd end, float const* finalObservations, std::uint8_t const* finalAvailable)
    {
        finalRows_.assign(layout_.RecordFloats(), 0.F);
        if (finalObservations != nullptr)
        {
            FillStates(finalObservations, finalAvailable, finalRows_);
            if (end == runtime::StepEnd::Truncated && header_.hasValue)
            {
                shadow_->ValueFinal(finalObservations, availability_.data(), finalRows_.data());
            }
        }
        Write(EndCode(end), true, finalRows_.data());
        started_ = false;
    }

    void Write(std::uint32_t end, bool terminal, float const* rows)
    {
        if (writer_ != nullptr && !writer_->Write(episode_, step_, end, terminal, rows))
        {
            throw std::runtime_error("the X-ray file can no longer be written");
        }
    }

    std::uint32_t episode_ = 0;
    std::uint32_t step_ = 0;
    bool started_ = false;
    bool pending_ = false;
};

XrayProbe::XrayProbe(XrayProbeSetup const& setup) : state_(std::make_unique<State>(setup)) {}
XrayProbe::~XrayProbe() = default;

view::XrayHeader const& XrayProbe::Header() const noexcept
{
    return state_->header_;
}

view::XrayLayout const& XrayProbe::Layout() const noexcept
{
    return state_->layout_;
}

std::string const& XrayProbe::ValueNote() const noexcept
{
    return state_->valueNote_;
}

void XrayProbe::RecordTo(view::XrayWriter* writer) noexcept
{
    state_->writer_ = writer;
}

void XrayProbe::StartEpisode(std::uint32_t episode)
{
    state_->StartEpisode(episode);
}

void XrayProbe::Decide(float const* observations, std::uint8_t const* available, float const* actionTaken)
{
    state_->Decide(observations, available, actionTaken);
}

void XrayProbe::Close(double const* rewards, double const* channels, runtime::StepEnd end,
    float const* finalObservations, std::uint8_t const* finalAvailable)
{
    state_->Close(rewards, channels, end, finalObservations, finalAvailable);
}

bool XrayProbe::Verified() const noexcept
{
    return state_->Verified();
}

std::uint64_t XrayProbe::Decisions() const noexcept
{
    return state_->decisions_;
}

std::uint64_t XrayProbe::Mismatches() const noexcept
{
    return state_->mismatches_;
}

bool XrayProbe::Finish()
{
    return state_->Finish();
}

float const* XrayProbe::Rows() const noexcept
{
    return state_->rows_.data();
}

float const* XrayProbe::FinalRows() const noexcept
{
    return state_->finalRows_.data();
}

float const* XrayProbe::ShadowActions() const noexcept
{
    return state_->shadowActions_.data();
}

} // namespace ppokit::tools
