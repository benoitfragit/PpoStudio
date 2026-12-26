// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/graph/adam.hpp
 * @brief Adam optimiser over the parameter tensors of a PPOKit graph.
 * @details Moments are allocated once for the tensors given at construction; Step never
 * allocates. The tensor list must stay the same between steps (Graph::Parameters returns
 * it in a stable order).
 */
#pragma once

#include "ppokit/core/ppo_settings.hpp"
#include "ppokit/graph/blocks.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ppokit::graph {

/** @brief Adam hyper-parameters (Kingma and Ba, 2015). */
struct AdamSettings final
{
    float learningRate = 3e-4F;
    float beta1 = 0.9F;
    float beta2 = 0.999F;
    float epsilon = 1e-8F;
    /** @brief Order of the floating-point operations of a step (see core::AdamArithmetic). */
    core::AdamArithmetic arithmetic = core::AdamArithmetic::Reference;
};

/** @brief Adam of a learner: `learningRate`, and the arithmetic and epsilon of its settings. */
inline AdamSettings AdamFor(core::PpoSettings const& settings, double learningRate) noexcept
{
    AdamSettings adam;
    adam.learningRate = static_cast<float>(learningRate);
    adam.epsilon = static_cast<float>(settings.adamEpsilon);
    adam.arithmetic = settings.adamArithmetic;
    return adam;
}

/** @brief Adam with bias correction; descends the accumulated gradients. */
class Adam final
{
public:
    /** @brief Added to the norm before dividing, as torch's clip_grad_norm_. */
    static constexpr double ClipNormEpsilon = 1e-6;

    Adam(std::vector<Parameter*> parameters, AdamSettings settings)
        : parameters_(std::move(parameters)), settings_(settings)
    {
        for (Parameter const* parameter : parameters_)
        {
            firstMoments_.emplace_back(parameter->value.size(), 0.F);
            secondMoments_.emplace_back(parameter->value.size(), 0.F);
            next_.emplace_back(parameter->value.size());
        }
    }

    std::size_t StepCount() const noexcept { return steps_; }

    /** @brief Moments and step count, everything a resumed training needs. */
    struct State final
    {
        std::size_t steps = 0;
        std::vector<std::vector<float>> first;
        std::vector<std::vector<float>> second;
    };
    State Save() const { return {steps_, firstMoments_, secondMoments_}; }

    /** @brief Reusable in-memory copy of one optimizer and its weights at the start of a PPO update. */
    class UpdateBackup final
    {
    public:
        /** @brief Capture before the first minibatch; subsequent updates reuse the same buffers. */
        void Capture(Adam& optimizer)
        {
            weights_.resize(optimizer.parameters_.size());
            for (std::size_t index = 0; index < weights_.size(); ++index)
            {
                weights_[index] = optimizer.parameters_[index]->value;
            }
            state_.first = optimizer.firstMoments_;
            state_.second = optimizer.secondMoments_;
            state_.steps = optimizer.steps_;
            optimizer_ = &optimizer;
        }

        /** @brief Restore the captured optimizer once, without allocation or checkpoint I/O. */
        void Restore() noexcept
        {
            if (optimizer_ == nullptr)
            {
                return;
            }
            for (std::size_t index = 0; index < weights_.size(); ++index)
            {
                auto& values = optimizer_->parameters_[index]->value;
                std::copy(weights_[index].begin(), weights_[index].end(), values.begin());
            }
            optimizer_->firstMoments_.swap(state_.first);
            optimizer_->secondMoments_.swap(state_.second);
            optimizer_->steps_ = state_.steps;
            optimizer_ = nullptr;
        }

    private:
        Adam* optimizer_ = nullptr;
        State state_;
        std::vector<std::vector<float>> weights_;
    };

    /**
     * @brief Restores a saved state.
     * @throws std::invalid_argument when its tensors do not match this optimizer's.
     */
    void ValidateState(State const& state) const
    {
        if (state.steps == std::numeric_limits<std::size_t>::max() || state.first.size() != parameters_.size()
            || state.second.size() != parameters_.size())
        {
            throw std::invalid_argument("PPOKit Adam: invalid step count or tensor count");
        }
        for (std::size_t tensor = 0; tensor < parameters_.size(); ++tensor)
        {
            auto const& first = state.first[tensor];
            auto const& second = state.second[tensor];
            if (first.size() != firstMoments_[tensor].size() || second.size() != secondMoments_[tensor].size()
                || !std::all_of(first.begin(), first.end(), [](float m) { return std::isfinite(m); })
                || !std::all_of(second.begin(), second.end(), [](float v) { return std::isfinite(v) && v >= 0.F; }))
            {
                throw std::invalid_argument("PPOKit Adam: invalid moment tensor " + std::to_string(tensor));
            }
        }
    }

    /** @brief Installs both sets of moments only once the entire state passes validation. */
    void Restore(State state)
    {
        ValidateState(state);
        steps_ = state.steps;
        firstMoments_ = std::move(state.first);
        secondMoments_ = std::move(state.second);
    }

    /**
     * @brief Scales the gradients of this optimizer's tensors so that their global L2 norm
     *        is at most `maximumNorm`, as torch::nn::utils::clip_grad_norm_ (factor
     *        maximumNorm / (norm + 1e-6), applied only below 1).
     * @return The norm before clipping.
     */
    double ClipGradientNorm(double maximumNorm)
    {
        double const norm = GradientNorm();
        if (!std::isfinite(norm) || !std::isfinite(maximumNorm) || maximumNorm < 0.0)
        {
            throw std::runtime_error("PPOKit Adam: invalid gradient norm");
        }
        double const factor = maximumNorm / (norm + ClipNormEpsilon);
        if (factor >= 1.0)
        {
            return norm;
        }
        float const scale = static_cast<float>(factor);
        for (Parameter* parameter : parameters_)
        {
            for (float& gradient : parameter->gradient)
            {
                gradient *= scale;
            }
        }
        return norm;
    }

    /** @brief Global L2 norm of the gradients of this optimizer's tensors, summed in double. */
    double GradientNorm() const noexcept
    {
        double squares = 0.0;
        for (Parameter const* parameter : parameters_)
        {
            for (float const gradient : parameter->gradient)
            {
                squares += static_cast<double>(gradient) * static_cast<double>(gradient);
            }
        }
        return std::sqrt(squares);
    }

    /** @brief Step size of the following steps (a learning rate schedule); the moments are kept. */
    void SetLearningRate(double learningRate) noexcept { settings_.learningRate = static_cast<float>(learningRate); }
    double LearningRate() const noexcept { return settings_.learningRate; }

    /** @brief One update of every parameter from its gradient; gradients are left untouched. */
    void Step()
    {
        if (steps_ == std::numeric_limits<std::size_t>::max())
        {
            throw std::overflow_error("PPOKit Adam: exhausted step counter");
        }
        float const age = static_cast<float>(steps_ + 1);
        float const firstCorrection = 1.F - std::pow(settings_.beta1, age);
        float const secondCorrection = 1.F - std::pow(settings_.beta2, age);
        kernels::AdamNumbers const numbers{settings_.beta1, settings_.beta2, settings_.learningRate, settings_.epsilon,
            firstCorrection, secondCorrection, 1.F / firstCorrection, 1.F / secondCorrection,
            settings_.arithmetic == core::AdamArithmetic::RlTools};
        // Stage the whole optimizer step. A late overflow cannot publish an earlier tensor.
        for (std::size_t tensor = 0; tensor < parameters_.size(); ++tensor)
        {
            Parameter const& parameter = *parameters_[tensor];
            std::size_t const count = next_[tensor].value.size();
            if (parameter.gradient.size() != count || parameter.value.size() != count)
            {
                throw std::runtime_error("PPOKit Adam: parameter or gradient changed shape");
            }
            Candidate& next = next_[tensor];
            if (!kernels::Active().adamStage({parameter.gradient.data(), parameter.value.data(),
                                                 firstMoments_[tensor].data(), secondMoments_[tensor].data(),
                                                 next.value.data(), next.first.data(), next.second.data(), count},
                    numbers))
            {
                throw std::runtime_error("PPOKit Adam: non-finite optimizer step");
            }
        }
        for (std::size_t tensor = 0; tensor < parameters_.size(); ++tensor)
        {
            Candidate& next = next_[tensor];
            firstMoments_[tensor].swap(next.first);
            secondMoments_[tensor].swap(next.second);
            std::copy(next.value.begin(), next.value.end(), parameters_[tensor]->value.begin());
        }
        ++steps_;
    }

private:
    /** @brief The next values and moments of one tensor. */
    struct Candidate final
    {
        explicit Candidate(std::size_t size) : value(size), first(size), second(size) {}

        std::vector<float> value;
        std::vector<float> first;
        std::vector<float> second;
    };

    std::vector<Candidate> next_;
    std::vector<Parameter*> parameters_;
    AdamSettings settings_;
    std::vector<std::vector<float>> firstMoments_;
    std::vector<std::vector<float>> secondMoments_;
    std::size_t steps_ = 0;
};

} // namespace ppokit::graph
