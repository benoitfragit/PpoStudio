// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/compute/plan.hpp
 * @brief A computation ready to run: compiled once, shared, then run without allocating.
 */
#pragma once

#include "ppokit/compute/policy_actor.hpp"
#include "ppokit/compute/recipe.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace ppokit::compute {

class Runner;

/** @brief One step of a plan, on registers. */
struct Instruction final
{
    enum class Code : std::uint8_t
    {
        /** @brief out = operation(a, b, c) */
        Compute,
        /** @brief out = a */
        Copy,
        /** @brief Skips `out` instructions. */
        Jump,
        /** @brief Skips `out` instructions when a is 0. */
        JumpIfZero,
        /** @brief Writes all outputs of policy a, starting at register out. */
        Policy
    };
    Code code = Code::Compute;
    Operation operation = Operation::Negate;
    bool single = false;
    std::uint32_t out = 0;
    std::uint32_t a = 0;
    std::uint32_t b = 0;
    std::uint32_t c = 0;
};

/**
 * @brief Never changes once compiled: every environment and every thread reads the same one.
 * @details The same operation on the same values is done once, and what only one side of a choice reads is skipped
 * when the other side is chosen. Neither changes a bit of a result.
 */
class Plan final
{
public:
    static std::shared_ptr<Plan const> Compile(Recipe recipe, std::filesystem::path const& project = {});

    /** @brief Values of the signals, in the order of Recipe::signals. */
    std::size_t SignalSize() const noexcept { return signalSize_; }
    std::size_t OutputSize() const noexcept { return outputs_.size(); }
    /** @brief Values of Recipe::kept: those of the input schema::MemorySignal, which is the last one. */
    std::size_t KeptSize() const noexcept { return kept_.size(); }
    /** @brief The signals to read, in the order Run expects them. */
    std::vector<std::string> SignalNames() const;
    std::size_t InstructionCount() const noexcept { return code_.size(); }
    Recipe const& Source() const noexcept { return recipe_; }

private:
    friend class Runner;
    Plan() = default;

    /** @brief Why output `output` is not finite: the block it comes from, and the signals that block depends on. */
    std::string Explain(double const* signals, Output const& wanted, Runner const& runner) const;

    struct Policy final
    {
        std::shared_ptr<PolicyActor const> initial;
        std::vector<std::uint32_t> inputs;
    };
    std::vector<Policy> policies_;
    Recipe recipe_;
    std::size_t signalSize_ = 0;
    /** @brief The signals, then the constants, then one register per value. */
    std::vector<double> registers_;
    std::vector<Instruction> code_;
    std::vector<std::uint32_t> outputs_;
    std::vector<std::uint32_t> kept_;
};

/**
 * @brief The registers of one environment. Used by one thread at a time.
 * @details It owns its frozen policies, their memories and their clocks. What the other blocks remember is given back in `kept`.
 */
class Runner final
{
public:
    explicit Runner(std::shared_ptr<Plan const> plan);

    /**
     * @brief Computes one state.
     * @param signals Plan::SignalSize() values.
     * @param advance False previews a transition without updating the memory or the clock.
     * @param out Receives Plan::OutputSize() values, rounded to `float`; untouched on failure.
     * @param kept Receives Plan::KeptSize() values, for the input schema::MemorySignal of the next step.
     * @throws std::runtime_error when a value is not finite, naming the block and the signals it comes from.
     */
    void Run(double const* signals, float* out, double* kept = nullptr, bool advance = true);
    /** @brief The same, for values kept in double precision: the rewards. */
    void Run(double const* signals, double* out, double* kept = nullptr);
    /** @brief Start a new episode. The first state always makes a decision. */
    void Reset();
    std::size_t OutputSize() const noexcept { return plan_->OutputSize(); }
    std::size_t KeptSize() const noexcept { return plan_->KeptSize(); }
    /** @brief The actual values of a policy, for diagnostics without a second inference. */
    float PolicyValue(Term const& term) const { return policies_[term.signal].output[term.component]; }
    /** @brief The values of every policy, one after the other, as Evaluate reads them. */
    std::vector<double> PolicyValues() const;
    bool Evaluated(std::size_t call) const { return policies_[call].evaluated; }

private:
    struct State final
    {
        std::unique_ptr<PolicyActor> actor;
        std::vector<float> input;
        std::vector<float> output;
        std::uint32_t remaining = 0;
        bool evaluated = false;
    };
    void Decide(std::uint32_t call, std::uint32_t out);
    /** @brief Computes the registers, then hands over the outputs. */
    template<typename Real>
    void RunAs(double const* signals, Real* out, double* kept, bool advance);

    std::vector<State> policies_;
    std::shared_ptr<Plan const> plan_;
    std::vector<double> registers_;
};

} // namespace ppokit::compute
