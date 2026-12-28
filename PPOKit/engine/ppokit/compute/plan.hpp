// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/compute/plan.hpp
 * @brief A computation ready to run: compiled once, shared, then run without allocating.
 */
#pragma once

#include "ppokit/compute/recipe.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ppokit::compute {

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
        JumpIfZero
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
    static std::shared_ptr<Plan const> Compile(Recipe recipe);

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
    std::string Explain(double const* signals, std::size_t output) const;

    Recipe recipe_;
    std::size_t signalSize_ = 0;
    /** @brief The signals, then the constants, then one register per value. */
    std::vector<double> registers_;
    std::vector<Instruction> code_;
    std::vector<std::uint32_t> outputs_;
    std::vector<std::uint32_t> kept_;
};

/** @brief The registers of one environment. Used by one thread at a time; it remembers nothing from one run to the next: `kept` does. */
class Runner final
{
public:
    explicit Runner(std::shared_ptr<Plan const> plan);

    /**
     * @brief Computes one state.
     * @param signals Plan::SignalSize() values.
     * @param out Receives Plan::OutputSize() values, rounded to `float`; untouched on failure.
     * @param kept Receives Plan::KeptSize() values, for the input schema::MemorySignal of the next step.
     * @throws std::runtime_error when a value is not finite, naming the block and the signals it comes from.
     */
    void Run(double const* signals, float* out, double* kept = nullptr);
    /** @brief The same, for values kept in double precision: the rewards. */
    void Run(double const* signals, double* out, double* kept = nullptr);
    std::size_t OutputSize() const noexcept { return plan_->OutputSize(); }
    std::size_t KeptSize() const noexcept { return plan_->KeptSize(); }

private:
    /** @brief Computes the registers, then hands over the outputs. */
    template<typename Real>
    void RunAs(double const* signals, Real* out, double* kept);

    std::shared_ptr<Plan const> plan_;
    std::vector<double> registers_;
};

} // namespace ppokit::compute
