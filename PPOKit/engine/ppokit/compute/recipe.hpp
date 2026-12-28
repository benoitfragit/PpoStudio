// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/compute/recipe.hpp
 * @brief A computation written out in elementary operations, before any optimisation, and its hash.
 * @details A block of compute.json is a recipe: which operations, in which order, with which constants. The recipe
 * of a published block never changes, for the operations it is made of give the bits a trained model has learned on.
 */
#pragma once

#include "ppokit/compute/operations.hpp"
#include "ppokit/schema/compute_schema.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::compute {

enum class TermKind : std::uint8_t
{
    Signal,
    Constant,
    Operation,
    Policy
};

/** @brief What InputComparison follows of a term: a computation writes some choices that its author did not. */
enum class Watch : std::uint8_t
{
    /** @brief The sides of a choice, of a comparison or of a bound. */
    Sides,
    /** @brief Whether there is an entity at a place; whether there is one in the set. */
    Place,
    Filled,
    /** @brief An entity against the best of those before it. */
    Best,
    Nothing
};

/** @brief One value of a computation. */
struct Term final
{
    TermKind kind = TermKind::Constant;
    Operation operation = Operation::Negate;
    /** @brief The operation is in single precision: its arguments hold `float` values. */
    bool single = false;
    /** @brief Terms before this one; only those the operation reads mean something. */
    std::array<std::uint32_t, 3> arguments{0, 0, 0};
    double constant = 0.0;
    /** @brief Position in Recipe::signals or Recipe::policies, and which of its values. */
    std::uint32_t signal = 0;
    std::uint32_t component = 0;
    /** @brief The block it was written for: a position in Recipe::blocks. */
    std::uint32_t block = 0;
    Watch watch = Watch::Sides;
    /** @brief The term that does the same for the first entity of the set; itself when it is that one, or outside a set. */
    std::uint32_t first = 0;
};

struct Output final
{
    /** @brief "group.value", or the name of a reward, for the messages. */
    std::string name;
    std::uint32_t term = 0;
    std::uint32_t block = 0;
    /** @brief In a set. */
    std::optional<std::uint32_t> entity;
};

/** @brief One group of the observation: the outputs it takes, or none when the game writes it. */
struct OutputGroup final
{
    std::string name;
    bool native = false;
    std::size_t outputs = 0;
    /** @brief For a set, its places; the outputs are those of each entity, one after the other. */
    std::size_t capacity = 0;
};

/** @brief One call per policy block, shared by every term that reads one of its outputs. */
struct PolicyCall final
{
    schema::PolicySpec spec;
    /** @brief Terms in the order of the model's observation. */
    std::vector<std::uint32_t> inputs;
};

struct Recipe final
{
    /** @brief What its outputs are, for the messages. */
    std::string purpose = "observation";
    std::vector<schema::SignalSpec> signals;
    std::vector<std::string> blocks;
    /** @brief The terms that hold the values of each block, in the order of `blocks`. */
    std::vector<std::vector<std::uint32_t>> values;
    std::vector<Term> terms;
    /** @brief The values computed, in the order of the observation, without those the game writes. */
    std::vector<Output> outputs;
    std::vector<OutputGroup> groups;
    /**
     * @brief For blocks that remember, what the input schema::MemorySignal holds at the next step, in its order.
     * @details It is all zeros at the first step; the first value kept is then 1. Empty when no block remembers.
     */
    std::vector<std::uint32_t> kept;
    std::vector<PolicyCall> policies;

    std::uint32_t AddSignal(std::uint32_t signal, std::uint32_t component, std::uint32_t block);
    std::uint32_t AddConstant(double value, std::uint32_t block);
    std::uint32_t Add(Operation operation, bool single, std::uint32_t block, std::uint32_t a, std::uint32_t b = 0, std::uint32_t c = 0);
};

/** @brief Writes out every block of the observation. */
Recipe Expand(schema::ComputeSchema const& compute);
/** @brief Writes out every block of the rewards: one output per computed channel. */
Recipe ExpandRewards(schema::ComputeRewards const& rewards);
/** @brief Writes out every block of the actions: one output per command. */
Recipe ExpandActions(schema::ComputeActions const& actions);

/**
 * @brief Every term of a recipe, computed one after the other as it is written: slow, for messages and recordings.
 * @param signals The values of Recipe::signals, one signal after the other.
 */
std::vector<double> Evaluate(Recipe const& recipe, double const* signals, std::vector<double> const& policies = {});

/**
 * @brief The identity of what is computed; nothing when every group is written by the game.
 * @details Taken on the recipe: a faster plan keeps it. It holds the operations in their order, their precision, the
 * bits of the constants, the signals read (name, kind, size, unit, names, whether the team shares it) and the place of each value. The names and
 * the places of the blocks, a block written twice and the help of the signals do not count.
 */
std::optional<std::uint64_t> ComputationHash(Recipe const& recipe);
/** @brief The same with what is computed of the actions; the rewards do not count, for no agent needs them to play. */
std::optional<std::uint64_t> ComputationHash(schema::ComputeSchema const& compute);

} // namespace ppokit::compute
