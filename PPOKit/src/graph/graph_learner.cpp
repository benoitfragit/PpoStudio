// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief PPO learner on block graphs: its construction, the checks of the networks, its storage and the shared blocks.
 */
#include "ppokit/graph/graph_learner.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace ppokit::graph {

GraphLearnerCore::GraphLearnerCore(Graph actor, Graph critic, PolicyLayout layout, core::PpoSettings const& settings,
    std::size_t observationSize, std::size_t actionSize)
    : observationSize_(RequirePositive(observationSize)), actionSize_(RequirePositive(actionSize)),
      settings_(core::ValidatePpoSettings(settings)), actor_(std::move(actor)), critic_(std::move(critic)),
      distribution_(std::move(layout.heads), actionSize_, observationSize_),
      actorInputs_(std::move(layout.actorInputs), observationSize_), criticReadsAction_(layout.CriticReadsAction()),
      criticInputs_(std::move(layout.criticInputs), observationSize_ + (criticReadsAction_ ? actionSize_ : 0)), rng_(settings.seed),
      valueNormalizer_(settings.valueNormalization), actorLearningRate_(settings.actorLearningRate),
      entropyCoefficient_(settings.entropyCoefficient),
      observationNormalizer_(std::move(layout.observationNormalization))
{
    if (observationNormalizer_.Enabled() && observationNormalizer_.Size() != observationSize_)
    {
        throw std::invalid_argument("PPOKit graph learner: the observation normalization covers "
            + std::to_string(observationNormalizer_.Size()) + " values, the observation has "
            + std::to_string(observationSize_));
    }
    normalizedObservation_.assign(observationNormalizer_.Enabled() ? observationSize_ : 0, 0.F);
    actorStateSize_ = actor_.StateSize();
    criticStateSize_ = criticReadsAction_ ? 0 : critic_.StateSize();
    recurrent_ = actorStateSize_ != 0 || criticStateSize_ != 0;
    ReserveEnvironments(1);
    CheckLayout();
    TieSharedBlocks(layout.sharedBlocks);
    if (Joint() && settings_.learningRateSchedule == core::LearningRateSchedule::KlAdaptive)
    {
        throw std::invalid_argument("PPOKit graph learner: learning_rate_schedule \"kl_adaptive\" changes the "
                                    "actor's rate alone, and a critic that shares actor blocks is optimized with "
                                    "the actor (one Adam): use \"constant\"");
    }
    Initialize();
    randomAtLastUpdate_ = rng_;
    ReserveBatch(std::min(actor_.ConvolutionPassRows(DefaultBatchRows), critic_.ConvolutionPassRows(DefaultBatchRows)));
    if (Joint())
    {
        jointOptimizer_ =
            std::make_unique<Adam>(JointParameters(), AdamFor(settings_, settings_.actorLearningRate));
        return;
    }
    actorOptimizer_ = std::make_unique<Adam>(actor_.Parameters(), AdamFor(settings_, settings_.actorLearningRate));
    criticOptimizer_ =
        std::make_unique<Adam>(critic_.Parameters(), AdamFor(settings_, settings_.criticLearningRate));
}

void GraphLearnerCore::ReserveEnvironments(std::size_t environments)
{
    if (environments == 0)
    {
        throw std::invalid_argument("PPOKit graph learner: at least one environment is required");
    }
    valuedObservation_.assign(environments * observationSize_, 0.F);
    knownValue_.assign(environments, 0.0);
    valueKnown_.assign(environments, 0);
    actorState_.assign(environments * actorStateSize_, 0.F);
    decisionActorState_.assign(environments * actorStateSize_, 0.F);
    criticState_.assign(environments * criticStateSize_, 0.F);
    decisionCriticState_.assign(environments * criticStateSize_, 0.F);
    keptCriticState_.assign(environments * criticStateSize_, 0.F);
    if (environmentRandom_.Enabled())
    {
        DrawPerEnvironment();
    }
}

void GraphLearnerCore::SetSequenceLength(std::size_t steps)
{
    if (steps == 0)
    {
        throw std::invalid_argument("PPOKit graph learner: a sequence holds at least one step");
    }
    sequenceLength_ = steps;
    if (recurrent_)
    {
        ReserveBatch(batchRows_);
    }
}

void GraphLearnerCore::ReserveRollout(std::size_t rows)
{
    rolloutActorStates_.assign(rows * actorStateSize_, 0.F);
    rolloutCriticStates_.assign(rows * criticStateSize_, 0.F);
    rolloutRows_ = rows;
    recordedSteps_ = 0;
}

void GraphLearnerCore::ReserveBatch(std::size_t rows)
{
    if (recurrent_)
    {
        // A pass holds whole sequences: at least one must fit.
        rows = std::max(rows, sequenceLength_);
    }
    ForgetKeptValues();
    // An update reads the gradients of the parameters only.
    actor_.SkipInputGradients();
    critic_.SkipInputGradients();
    actor_.Reserve(rows);
    critic_.Reserve(rows);
    actorInputs_.Reserve(rows);
    criticInputs_.Reserve(rows);
    batchRows_ = rows;
    batchIndices_.assign(rows, 0);
    batchObservations_.assign(rows, nullptr);
    networkObservations_.assign(rows, nullptr);
    normalizedBatch_.assign(observationNormalizer_.Enabled() ? rows * observationSize_ : 0, 0.F);
    rowLogProbabilities_.assign(2 * rows, 0.0);
    gaussianGradient_.assign(rows * distribution_.GaussianSize(), 0.F);
    bernoulliGradient_.assign(rows * distribution_.BernoulliSize(), 0.F);
    categoricalGradient_.assign(rows * distribution_.CategoricalLogits(), 0.F);
    valueGradient_.assign(rows, 0.F);
    actorStateRows_.assign(rows, nullptr);
    criticStateRows_.assign(rows, nullptr);
    PointOutputGradients();
}

void GraphLearnerCore::SetProbes(GraphProbes* actor, GraphProbes* critic) noexcept
{
    actorProbes_ = actor;
    criticProbes_ = critic;
}

void GraphLearnerCore::HoldActor(std::uint64_t updates)
{
    if (updates != 0 && Joint())
    {
        throw std::invalid_argument("PPOKit graph learner: the critic shares blocks with the actor (network.json \"share\"), so "
                                    "it cannot learn alone first: remove the sharing, or write \"critic_updates\": 0 in \"improve\" of training.json");
    }
    heldUpdates_ = updates;
}

Graph& GraphLearnerCore::Critic() noexcept
{
    keepsValue_ = false;
    ForgetKeptValues();
    return critic_;
}

std::size_t GraphLearnerCore::RequirePositive(std::size_t dimension)
{
    if (dimension == 0)
    {
        throw std::invalid_argument("PPOKit graph learner: dimensions must be positive");
    }
    return dimension;
}

void GraphLearnerCore::CheckLayout()
{
    bool const gaussian = distribution_.GaussianSize() != 0;
    bool const bernoulli = distribution_.BernoulliSize() != 0;
    bool const categorical = distribution_.CategoricalLogits() != 0;
    std::size_t const expectedOutputs = (gaussian ? 1 : 0) + (bernoulli ? 1 : 0) + (categorical ? 1 : 0);
    if (actor_.OutputCount() != expectedOutputs)
    {
        throw std::invalid_argument("PPOKit graph learner: the actor needs one output per head kind, Gaussian "
                                    "first, then Bernoulli, then categorical");
    }
    std::size_t output = 0;
    if (gaussian)
    {
        gaussianHead_ = RequireHead(output, HeadKind::Gaussian, distribution_.GaussianSize(), "Gaussian");
        ++output;
    }
    if (bernoulli)
    {
        bernoulliOutput_ = output;
        RequireHead(output, HeadKind::Bernoulli, distribution_.BernoulliSize(), "Bernoulli");
        ++output;
    }
    if (categorical)
    {
        categoricalOutput_ = output;
        RequireHead(output, HeadKind::Categorical, distribution_.CategoricalLogits(), "categorical");
    }
    RequireInputs(actor_, actorInputs_, "actor");
    RequireInputs(critic_, criticInputs_, "critic");
    if (critic_.OutputCount() != 1 || critic_.OutputShape() != Shape::Vector(1))
    {
        throw std::invalid_argument("PPOKit graph learner: the critic outputs one value");
    }
}

HeadNode* GraphLearnerCore::RequireHead(std::size_t output, HeadKind kind, std::size_t outputs, char const* name)
{
    HeadNode* const head = dynamic_cast<HeadNode*>(&actor_.At(actor_.OutputId(output)));
    if (head == nullptr || head->Kind() != kind || head->OutputShape() != Shape::Vector(outputs))
    {
        throw std::invalid_argument(std::string("PPOKit graph learner: the ") + name + " head must give "
            + std::to_string(outputs) + " output(s)");
    }
    return head;
}

void GraphLearnerCore::RequireInputs(Graph const& network, InputBinder const& inputs, char const* name)
{
    bool matches = network.InputCount() == inputs.Slices().size();
    for (std::size_t input = 0; matches && input < inputs.Slices().size(); ++input)
    {
        matches = network.InputShape(input) == inputs.Slices()[input].shape;
    }
    if (!matches)
    {
        throw std::invalid_argument(std::string("PPOKit graph learner: the ") + name
            + " inputs differ from its layout slices");
    }
}

void GraphLearnerCore::Initialize()
{
    actor_.Initialize(rng_);
    critic_.Initialize(rng_);
    CopySharedValues();
    if (gaussianHead_ != nullptr && !gaussianHead_->StateDependentLogStd())
    {
        std::vector<float>& logStd = gaussianHead_->LogStd().value;
        std::fill(logStd.begin(), logStd.end(), static_cast<float>(settings_.initialLogStd));
    }
}

void GraphLearnerCore::PointOutputGradients()
{
    outputGradients_.assign(actor_.OutputCount(), nullptr);
    if (!gaussianGradient_.empty())
    {
        outputGradients_[0] = gaussianGradient_.data();
    }
    if (!bernoulliGradient_.empty())
    {
        outputGradients_[bernoulliOutput_] = bernoulliGradient_.data();
    }
    if (!categoricalGradient_.empty())
    {
        outputGradients_[categoricalOutput_] = categoricalGradient_.data();
    }
}

std::vector<Parameter*> GraphLearnerCore::BlockParameters(Graph& network, std::string const& name)
{
    std::vector<Parameter*> parameters;
    network.At(network.Find(name)).CollectParameters(parameters);
    return parameters;
}

void GraphLearnerCore::TieSharedBlocks(std::vector<SharedBlock> const& shared)
{
    for (SharedBlock const& block : shared)
    {
        std::vector<Parameter*> const critic = BlockParameters(critic_, block.critic);
        std::vector<Parameter*> const actor = BlockParameters(actor_, block.actor);
        bool same = critic.size() == actor.size() && !critic.empty();
        for (std::size_t index = 0; same && index < critic.size(); ++index)
        {
            same = critic[index]->value.size() == actor[index]->value.size();
        }
        if (!same)
        {
            throw std::invalid_argument("PPOKit graph learner: critic block '" + block.critic
                + "' cannot share the parameters of actor block '" + block.actor + "' (other tensors)");
        }
        for (std::size_t index = 0; index < critic.size(); ++index)
        {
            ties_.emplace_back(actor[index], critic[index]);
        }
    }
    if (!ties_.empty() && settings_.criticLearningRate != settings_.actorLearningRate)
    {
        throw std::invalid_argument("PPOKit graph learner: a critic that shares actor blocks is optimized with "
                                    "the actor (one Adam): set critic_learning_rate to actor_learning_rate");
    }
}

std::vector<Parameter*> GraphLearnerCore::JointParameters()
{
    std::vector<Parameter*> parameters = actor_.Parameters();
    for (Parameter* parameter : critic_.Parameters())
    {
        bool const shared = std::any_of(ties_.begin(), ties_.end(),
            [parameter](std::pair<Parameter*, Parameter*> const& tie) { return tie.second == parameter; });
        if (!shared)
        {
            parameters.push_back(parameter);
        }
    }
    return parameters;
}

void GraphLearnerCore::CopySharedValues()
{
    for (auto const& [actorParameter, criticParameter] : ties_)
    {
        criticParameter->value = actorParameter->value;
    }
}

} // namespace ppokit::graph
