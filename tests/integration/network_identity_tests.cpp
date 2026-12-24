// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/network_identity_tests.cpp
 * @brief Regression: the fixture networks keep their identity and their arithmetic.
 * @details For every `ppokit.graph/2` network of the repository (tests/fixtures, the reach
 * scaffold, games/pong) the graph hash of its artifact identity is compared with the value
 * recorded before the blocks of ppokit/graph/blocks_extra.hpp were added: a checkpoint of
 * an existing project must still load. On the platform the values were recorded on (Linux,
 * x86-64, libstdc++: the initial weights depend on the standard library's distributions and
 * the outputs on libm) a fingerprint of the numbers is compared too: initial parameters,
 * outputs of a batch and accumulated parameter gradients of the actor and of the critic,
 * bit for bit.
 *
 * To record a new network: run the test with `--print` and paste its line in Golden.
 */
#include "ppokit/component/native_module.hpp"
#include "ppokit/schema/block_graph_schema.hpp"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace ppokit;

struct Golden final
{
    char const* task;
    char const* network;
    std::uint64_t graphHash;
    /** @brief Fingerprint of the numbers of both networks (see Fingerprint). */
    std::uint64_t numbers;
};

/** @brief Recorded at the commit before the first new block (c10db77), paths relative to the repository. */
constexpr Golden Goldens[] = {
    {"games/pong/task.json", "games/pong/network.json", 0x650ba4ab30a095bbULL, 0xd55455edcbe16bcULL},
    {"tests/scaffold/reach/task.json", "tests/scaffold/reach/network.json", 0xfd9dae50e0c4af25ULL, 0x3d8ccec9670b1120ULL},
    {"tests/fixtures/blue_patrol/task.json", "tests/fixtures/blue_attention/graph.json", 0x7cfe7cf96f5316e9ULL, 0x8f0dc146d62037e5ULL},
    {"tests/fixtures/blue_patrol/task.json", "tests/fixtures/blue_patrol/graph_blocks.json", 0xb59d4878de182ff3ULL, 0x995cf233cd1964a0ULL},
    {"tests/fixtures/corridor/task.json", "tests/fixtures/corridor/graph_blocks.json", 0x4fc14f188cd51495ULL, 0xac2849d259338a65ULL},
    {"tests/fixtures/switch/task.json", "tests/fixtures/switch/graph.json", 0x254bb6c71f3e89d7ULL, 0x305bb89563e83c65ULL},
    {"tests/fixtures/switch/task.json", "tests/fixtures/switch/shared_graph.json", 0x5a3e93269e7c09cfULL, 0xa5e04b5fe05ddea1ULL},
    {"tests/fixtures/team_graph/task.json", "tests/fixtures/team_graph/network.json", 0x57c5ca5f22e72c62ULL, 0xd8b8e5e587ca8d86ULL},
    {"tests/fixtures/team_line_graph/task.json", "tests/fixtures/team_line_graph/network.json", 0x57c5ca5f22e72c62ULL, 0xd8b8e5e587ca8d86ULL},
    {"tests/fixtures/team_reach/task.json", "tests/fixtures/team_reach/graph.json", 0x1104e4d56ecf7124ULL, 0x60936fba4e4af5d5ULL},
};

std::uint64_t Fnv(std::uint64_t hash, void const* data, std::size_t size) noexcept
{
    auto const* const bytes = static_cast<unsigned char const*>(data);
    for (std::size_t index = 0; index < size; ++index)
    {
        hash = (hash ^ bytes[index]) * 1099511628211ULL;
    }
    return hash;
}

std::uint64_t Fnv(std::uint64_t hash, std::vector<float> const& values) noexcept
{
    return Fnv(hash, values.data(), values.size() * sizeof(float));
}

/**
 * @brief Initializes a network from a fixed seed, runs a batch of fixed inputs forward and
 *        backward, and hashes the bits of its parameters, outputs and parameter gradients.
 */
std::uint64_t Fingerprint(std::uint64_t hash, schema::BlockNetworkSpec const& network)
{
    constexpr std::size_t Rows = 3;
    graph::Graph built = schema::BuildGraph(network);
    built.Reserve(Rows);
    std::mt19937 rng(20240611U);
    built.Initialize(rng);
    for (graph::Parameter* const parameter : built.Parameters())
    {
        hash = Fnv(hash, parameter->value);
    }
    std::vector<std::vector<float>> values(built.InputCount());
    std::vector<std::vector<std::uint8_t>> masks(built.InputCount());
    std::vector<graph::Signal> signals;
    std::uint32_t counter = 1;
    for (std::size_t input = 0; input < built.InputCount(); ++input)
    {
        graph::Shape const shape = built.InputShape(input);
        values[input].resize(Rows * shape.Size());
        for (float& value : values[input])
        {
            // Small integers over 16: exact in float, in [-1, 1).
            counter = counter * 1664525U + 1013904223U;
            value = static_cast<float>(static_cast<int>((counter >> 24) & 31U) - 16) / 16.F;
        }
        graph::Signal signal{values[input].data(), nullptr};
        if (shape.kind == graph::SignalKind::Set)
        {
            masks[input].resize(Rows * shape.capacity);
            for (std::size_t entity = 0; entity < masks[input].size(); ++entity)
            {
                // The last row of every set is empty; the others miss one entity out of three.
                bool const emptyRow = entity / shape.capacity == Rows - 1;
                masks[input][entity] = !emptyRow && entity % 3 != 2 ? 1 : 0;
            }
            signal.mask = masks[input].data();
        }
        signals.push_back(signal);
    }
    built.ZeroGradients();
    built.Forward(signals, Rows);
    std::vector<std::vector<float>> seeds(built.OutputCount());
    std::vector<float const*> seedPointers;
    for (std::size_t output = 0; output < built.OutputCount(); ++output)
    {
        std::size_t const size = Rows * built.OutputShape(output).Size();
        hash = Fnv(hash, built.Output(output).values, size * sizeof(float));
        seeds[output].resize(size);
        for (std::size_t index = 0; index < size; ++index)
        {
            seeds[output][index] = 0.25F * static_cast<float>(index % 5) - 0.5F;
        }
        seedPointers.push_back(seeds[output].data());
    }
    built.Backward(seedPointers.data(), seedPointers.size());
    for (graph::Parameter* const parameter : built.Parameters())
    {
        hash = Fnv(hash, parameter->gradient);
    }
    return hash;
}

} // namespace

int main(int argc, char** argv)
{
    bool const print = argc > 1 && std::strcmp(argv[1], "--print") == 0;
    // games/pong/network.json names the Visualiseur of its observers; it is part of no identity.
    ppokit::component::SetKnownModules({PPOKIT_PONG_VISUALISER});
#if defined(__linux__) && defined(__x86_64__) && defined(__GLIBCXX__)
    bool const compareNumbers = true;
#else
    bool const compareNumbers = false;
#endif
    char const* const Networks[][2] = {
        {"games/pong/task.json", "games/pong/network.json"},
        {"tests/scaffold/reach/task.json", "tests/scaffold/reach/network.json"},
        {"tests/fixtures/blue_patrol/task.json", "tests/fixtures/blue_attention/graph.json"},
        {"tests/fixtures/blue_patrol/task.json", "tests/fixtures/blue_patrol/graph_blocks.json"},
        {"tests/fixtures/corridor/task.json", "tests/fixtures/corridor/graph_blocks.json"},
        {"tests/fixtures/switch/task.json", "tests/fixtures/switch/graph.json"},
        {"tests/fixtures/switch/task.json", "tests/fixtures/switch/shared_graph.json"},
        {"tests/fixtures/team_graph/task.json", "tests/fixtures/team_graph/network.json"},
        {"tests/fixtures/team_line_graph/task.json", "tests/fixtures/team_line_graph/network.json"},
        {"tests/fixtures/team_reach/task.json", "tests/fixtures/team_reach/graph.json"},
    };
    int failures = 0;
    std::string const root = std::string(PPOKIT_SOURCE_DIR) + "/";
    for (auto const& [taskPath, networkPath] : Networks)
    {
        try
        {
            schema::TaskSchema const task = schema::LoadTaskSchema(root + taskPath);
            schema::BlockGraphSchema const graphs = schema::LoadBlockGraph(root + networkPath, task);
            std::uint64_t const graphHash = schema::ArtifactIdentityOf(task, graphs).graphHash;
            std::uint64_t numbers = 14695981039346656037ULL;
            numbers = Fingerprint(numbers, graphs.actor);
            numbers = Fingerprint(numbers, graphs.critic);
            if (print)
            {
                std::cout << "    {\"" << taskPath << "\", \"" << networkPath << "\", 0x" << std::hex << graphHash
                          << "ULL, 0x" << numbers << std::dec << "ULL},\n";
                continue;
            }
            Golden const* golden = nullptr;
            for (Golden const& candidate : Goldens)
            {
                if (std::strcmp(candidate.network, networkPath) == 0 && std::strcmp(candidate.task, taskPath) == 0)
                {
                    golden = &candidate;
                }
            }
            if (golden == nullptr)
            {
                std::cerr << "FAILED: " << networkPath << " has no recorded identity (run with --print)\n";
                ++failures;
                continue;
            }
            if (golden->graphHash != graphHash)
            {
                std::cerr << "FAILED: " << networkPath << ": the identity of the network changed (graph hash 0x"
                          << std::hex << graphHash << ", recorded 0x" << golden->graphHash << std::dec
                          << "): its checkpoints would no longer load\n";
                ++failures;
            }
            if (compareNumbers && golden->numbers != numbers)
            {
                std::cerr << "FAILED: " << networkPath
                          << ": initial weights, outputs or gradients are no longer bit-identical\n";
                ++failures;
            }
        }
        catch (std::exception const& error)
        {
            std::cerr << "FAILED: " << networkPath << ": " << error.what() << '\n';
            ++failures;
        }
    }
    if (failures != 0)
    {
        std::cerr << failures << " network identity check(s) failed\n";
        return 1;
    }
    if (!print)
    {
        std::cout << "PPOKit network identity tests passed (" << std::size(Goldens) << " networks"
                  << (compareNumbers ? ", numbers compared" : ", identities only") << ")\n";
    }
    return 0;
}
