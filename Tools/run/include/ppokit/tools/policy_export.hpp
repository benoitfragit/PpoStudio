// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/tools/policy_export.hpp
 * @brief "Ship your agent": a trained actor written as one self-contained C99 header.
 * @details `ppokit-run export` turns the policy file of a project into a single header in the
 * style of the stb libraries: the declarations always, the implementation under
 * `#define PREFIX_IMPLEMENTATION` in exactly one source file. The header depends on
 * the standard headers of C99 alone, allocates nothing, and plays the deterministic action
 * of the actor (the mode of the action distribution: what `ppokit-run play` and a
 * deterministic evaluation play, what `ppokit_policy_act(..., 1)` returns):
 *
 * @code{.c}
 * #define REACH_IMPLEMENTATION
 * #include "reach_policy.h"
 *
 * reach_state brain;
 * reach_reset(&brain);                               // at the start of every episode
 * float observation[REACH_OBSERVATION_SIZE], action[REACH_ACTION_SIZE];
 * for (;;) {
 *     read_my_game(observation);                     // the features named in the header
 *     reach_act(&brain, observation, action);        // the trained actor decides
 *     apply_to_my_game(action);
 * }
 * @endcode
 *
 * What the header holds: the sizes of the observation and of the action, a comment naming
 * every observation feature and every action component of task.json, the identity of the
 * model (task, policy SHA-256, update), the observation normalization of the model baked
 * in as constants (ppokit/core/observation_normalizer.hpp: the same double arithmetic, in
 * the same order), and every weight as a decimal literal of nine significant digits, which
 * reads back as the same float.
 *
 * Arithmetic: the generated code repeats the operations of the blocks
 * (ppokit/graph/blocks.hpp, blocks_extra.hpp) in the same order, in float: a dense sum from
 * its bias then in input order, a convolution channel after channel then kernel row after
 * kernel row, an attention softmax shifted by the largest score with `expf`, over the
 * present entities (or every entity, an absent one with its mask fill added), the residual
 * last. The contraction of a multiply and an add into one FMA is switched off by pragmas as
 * in this build. Compiled for the same processor family and C library (libm's expf, tanhf,
 * expm1f, erff), without -ffast-math, its actions equal those of the network library bit for
 * bit; a compiler the pragmas do not reach needs -ffp-contract=off (tests/policy_export_tests.cpp
 * proves the equality for every exported block and for the BluePatrol attention actor).
 *
 * Exported: the actor of graphs made of input (a vector group or a set, whose entities are
 * present where their mask feature is above 0.5, as at run time), dense, mlp, concat, select,
 * layer_norm, add, embedding, gru, lstm, conv1d, conv2d, pool2d, concat_sets, entity_encoder,
 * masked_attention, masked_pool, set_attention, and the gaussian, bernoulli and categorical
 * heads (action masks and activity rules read from the observation, as at run time), with
 * the activations tanh, relu, identity, elu, leaky_relu, gelu and sigmoid. Not exported:
 * component DLLs, whose arithmetic is their own; such a project is refused with the name of
 * the block (PolicyExportError). The critic is never exported: a team exports the actor one
 * agent runs, with one state per agent.
 *
 * A project that computes its observation (compute.json) exports the computation too: `<prefix>_observe` turns
 * the signals of the game, named in the header, into the observation `<prefix>_act` takes. It repeats the
 * operations of ppokit/compute/operations.hpp in their order and their precision, and leaves alone the groups the
 * game writes itself. When compute.json changes the actions, `<prefix>_command` turns the action of `<prefix>_act`
 * into what the game must receive. The state of the agent then keeps the last command, for a filter.
 *
 * Refusals: `<prefix>_act` refuses what the training refuses and returns why: an observation value
 * that is not finite, a value of an embedding that is not the number of a category, a mask that
 * allows no category (`_BAD_INPUT`), a head output that is not finite (`_BAD_OUTPUT`). The action
 * is then neutral and the memory unchanged. A continuous action of a group with `"map": "clip"` is
 * clipped to its bounds, as the environment and ppokit::host::Agent clip it; with `"map": "tanh"` it is the
 * command the environment receives (ppokit/schema/action_commands.hpp).
 *
 * Embedded targets: the code follows MISRA C:2012 with the deviations of PolicyExportDeviations,
 * checked by the tests with the MISRA addon of cppcheck, which does not cover every rule. An export
 * also gives a test to run on the target and a report of the memory and of the operations
 * (PolicyExportFiles). None of this is a certification.
 */
#pragma once

#include "ppokit/compute/recipe.hpp"
#include "ppokit/core/observation_normalizer.hpp"
#include "ppokit/core/ppo_settings.hpp"
#include "ppokit/graph/graph.hpp"
#include "ppokit/graph/policy_layout.hpp"
#include "ppokit/heads/action_distribution.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ppokit::tools {

/** @brief An export that cannot be made: an unsupported block, a bad prefix, a non-finite weight. */
class PolicyExportError final : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

/** @brief Prefix of the generated names when none is given: `policy_act`, `POLICY_IMPLEMENTATION`. */
inline constexpr char DefaultPolicyExportPrefix[] = "policy";

/**
 * @brief Whether `prefix` can start the names of a header: a C identifier in lower case
 *        (letters, digits, '_', not starting with a digit).
 */
bool IsPolicyExportPrefix(std::string_view prefix) noexcept;

/**
 * @brief The blocks of an actor the C export does not write (component DLLs), each as
 *        `'name' (type)`, in graph order; empty when the actor can be exported.
 */
std::vector<std::string> UnsupportedExportBlocks(schema::BlockNetworkSpec const& actor);

/** @brief What a header computes besides the network, from compute.json. */
struct PolicyExportComputation final
{
    /** @brief The computed values of the observation; without outputs, the game writes all of it. */
    compute::Recipe observation;
    /** @brief What each signal of the recipe is; a signal of the game for those that are not listed. */
    std::vector<schema::ZoneInput> observationInputs;
    /** @brief One output per command; without outputs, the game receives the actions as they are decided. */
    compute::Recipe actions;
    std::vector<schema::ZoneInput> actionInputs;
    /** @brief The component of the action each output of `actions` takes the place of. */
    std::vector<std::size_t> commands;
};

PolicyExportComputation ExportedComputation(schema::ComputeSchema const& compute);
/** @brief Refuses a frozen policy before anything is read or written. */
void RequireExportableObservation(PolicyExportComputation const* computation);

/** @brief A loaded actor and what surrounds it: everything the generated header is made from. */
struct PolicyExportModel final
{
    /** @brief task.json: sizes and names of the observation and of the action. */
    schema::TaskSchema const* task = nullptr;
    /** @brief The actor's blocks, in topological order. */
    schema::BlockNetworkSpec const* actor = nullptr;
    /** @brief The graph built from `actor`, holding the weights of the policy. */
    graph::Graph* graph = nullptr;
    /** @brief Observation slice of each graph input, in graph input order. */
    std::vector<graph::InputSlice> inputs;
    /** @brief Action component of each head output. */
    heads::ActionHeads heads;
    /** @brief The normalization of the model, with its published statistics; null: none. */
    core::ObservationNormalizer const* normalizer = nullptr;
    /** @brief What compute.json computes; null: the game writes its observation and takes the actions as they are. */
    PolicyExportComputation const* computation = nullptr;
    /** @brief Identity written in the header: SHA-256 of the policy file and its update. */
    std::string policySha256;
    std::uint64_t update = 0;
    /** @brief Prefix of every generated name (IsPolicyExportPrefix). */
    std::string prefix = DefaultPolicyExportPrefix;
};

/**
 * @brief The text of the header for a loaded actor.
 * @details The same model gives the same text, byte for byte: nothing of the moment (a date,
 * a path) is written.
 * @throws PolicyExportError for an unsupported block (named), a prefix that is not an
 *         identifier, or a weight that is not a finite number.
 * @throws std::invalid_argument for a model without task, actor or graph.
 */
std::string GeneratePolicyHeader(PolicyExportModel const& model);

/** @brief Floating-point operations of one block for one decision, each branch at its most expensive. */
struct PolicyExportOperations final
{
    /** @brief Additions and subtractions, multiplications, divisions, all in float. */
    std::uint64_t additions = 0;
    std::uint64_t multiplications = 0;
    std::uint64_t divisions = 0;
    /** @brief Calls of the C mathematical library, by name (`tanhf`, `expf`...). */
    std::map<std::string, std::uint64_t> functions;
};

/** @brief What the generated code needs, sizes counted for a 32-bit processor. */
struct PolicyExportCost final
{
    struct Block final
    {
        /** @brief `'name' (type)`. */
        std::string name;
        std::uint64_t parameters = 0;
        PolicyExportOperations operations;
    };

    std::vector<Block> blocks;
    /** @brief Operations in double: those of the observation normalization. */
    std::uint64_t doubleOperations = 0;
    /** @brief The computation of the observation, in `<prefix>_observe`: in double too. */
    PolicyExportOperations observation;
    /** @brief The computation of the commands, in `<prefix>_command`. */
    PolicyExportOperations commands;
    /** @brief Constant tables (they can stay in flash), the state of one agent, the arrays of one decision. */
    std::uint64_t constantBytes = 0;
    std::uint64_t stateBytes = 0;
    std::uint64_t stackBytes = 0;

    /** @brief The operations of every block together. */
    PolicyExportOperations Total() const;
};

/** @brief The three files of an export. */
struct PolicyExportFiles final
{
    /** @brief The C99 header (GeneratePolicyHeader). */
    std::string header;
    /**
     * @brief A C99 program that replays decisions of the training library with the header, for the
     *        target board: `<prefix>_self_test` counts the checks that fail.
     */
    std::string test;
    /** @brief Decisions `test` replays; 0: no observation drawn gave one to compare. */
    std::size_t testDecisions = 0;
    /** @brief Markdown: memory, operations, MISRA C deviations, what stays to check. */
    std::string report;
    PolicyExportCost cost;
};

/** @brief A rule of MISRA C:2012 the generated code departs from, and why. */
struct MisraDeviation final
{
    char const* rule;
    char const* reason;
};

/**
 * @brief The accepted deviations of the generated header and test: they are written in the report, and
 *        the tests refuse any other finding of the MISRA addon of cppcheck.
 */
std::vector<MisraDeviation> const& PolicyExportDeviations();

/** @brief A project and one of its policy files: what `ppokit-run export` exports. */
struct PolicyExportSetup final
{
    /** @brief What the networks read and network.json; must outlive the call only. */
    schema::TaskSchema const* task = nullptr;
    schema::BlockGraphSchema const* graphs = nullptr;
    /** @brief compute.json of the project; null without one. */
    PolicyExportComputation const* computation = nullptr;
    /** @brief PPO settings of training.json (defaults without one), as the network DLL reads them. */
    core::PpoSettings settings;
    /** @brief training.json "sequence_length"; used to build a team learner with memory. */
    std::size_t sequenceLength = DefaultSequenceLength;
    /** @brief The policy artifact to export (checkpoints/policy.ppokit, a BEST...). */
    std::filesystem::path policyFile;
    /** @brief Prefix of every generated name. */
    std::string prefix = DefaultPolicyExportPrefix;

    /** @brief graph::GraphLearnerCore::DefaultSequenceLength. */
    static constexpr std::size_t DefaultSequenceLength = 16;
};

/**
 * @brief Rebuilds the learner of the project host-side (as the decision X-ray does), loads
 *        the policy file into it and generates the header of its actor, its test and its report.
 * @param headerName The file name of the header, which the test includes.
 * @throws PolicyExportError as GeneratePolicyHeader (the blocks are checked before the
 *         policy file is read); std::runtime_error, artifacts::ArtifactMismatch or schema
 *         errors when the policy file does not fit the project.
 */
PolicyExportFiles ExportPolicy(PolicyExportSetup const& setup, std::string const& headerName);

/** @brief The header of ExportPolicy alone. */
std::string ExportPolicyHeader(PolicyExportSetup const& setup);

} // namespace ppokit::tools
