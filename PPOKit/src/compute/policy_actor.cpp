// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/compute/policy_actor.cpp
 * @brief The actor side of a saved graph policy. No critic, optimizer or training state.
 */
#include "ppokit/compute/policy_actor.hpp"

#include "../schema/json_validation.hpp"
#include "ppokit/artifacts/artifact.hpp"
#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/compute/project_task.hpp"
#include "ppokit/graph/checkpoint_io.hpp"
#include "ppokit/graph/policy_layout.hpp"
#include "ppokit/schema/block_graph_schema.hpp"

#include <algorithm>
#include <cmath>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ppokit::compute {
namespace {

namespace fs = std::filesystem;
namespace checkpoint = graph::checkpoint;
using Pins = std::map<std::string, std::string>;

/** @brief Hash and parse the same bytes, even if a model file is replaced during loading. */
struct PinnedFiles final
{
    fs::path const& folder;
    Pins const& pins;

    std::string Read(char const* name) const
    {
        fs::path const file = folder / name;
        if (!fs::is_regular_file(fs::symlink_status(file)))
            throw std::runtime_error("policy: missing file or not a regular file: " + file.string());
        auto const found = pins.find(name);
        if (found == pins.end()) throw std::runtime_error("policy: unpinned file " + file.string());
        std::string const bytes = schema::detail::ReadTextFile(file);
        if (artifacts::Sha256Hex(bytes) != found->second)
            throw std::runtime_error("policy: SHA-256 mismatch for " + file.string() + ": restore the pinned file");
        return bytes;
    }
};

/** @brief The block takes the effective observation in group order. Its compute file identifies this layout. */
schema::TaskSchema ReadTask(PinnedFiles const& files)
{
    std::string const text = files.Read("task.json");
    auto task = schema::ParseTaskSchema(text, "task.json");
    if (task.maximumAgents > 1)
        throw std::runtime_error("policy: task.json describes a team, expected a single agent");
    if (files.pins.count("compute.json") != 0 || fs::exists(fs::symlink_status(files.folder / "compute.json")))
    {
        std::string const source = files.Read("compute.json");
        // Look first, even if the nested block is incomplete. Never resolve a second directory.
        auto const root = schema::detail::ParseRootObject(source, schema::detail::ErrorReporter("compute.json"));
        if (root.contains("observation") && root.at("observation").contains("nodes"))
            for (auto const& node : root.at("observation").at("nodes"))
                if (node.contains("type") && node.at("type") == "policy")
                    throw std::runtime_error("policy: nested policy blocks are not supported in the model's compute.json");
        task = EffectiveTask(text, "compute.json", schema::ParseCompute(source, "compute.json", task));
    }
    if (task.observation.groups.empty())
        throw std::runtime_error("policy: task.json has no observation groups, check the model's compute.json");
    for (auto const& group : task.observation.groups)
        if (group.isSet) throw std::runtime_error("policy: observation group '" + group.name + "' is a set of entities");
    return task;
}

struct Model final
{
    explicit Model(PinnedFiles const& files) : task(ReadTask(files))
    {
        std::string const text = files.Read("network.json");
        auto const root = schema::detail::ParseRootObject(text, schema::detail::ErrorReporter("network.json"));
        // ParseBlockGraph opens component libraries. No external code is pinned by this model.
        if (root.contains("components") && !root.at("components").empty())
            throw std::runtime_error("policy: external component libraries in network.json are not supported");
        auto graphs = schema::ParseBlockGraph(text, "network.json", task, files.folder);
        identity = schema::ArtifactIdentityOf(task, graphs);
        layout = schema::MakePolicyLayout(graphs, task);
        normalizer = core::ObservationNormalizer(std::move(layout.observationNormalization));
        actor = std::move(graphs.actor);
    }

    void Load(PinnedFiles const& files, std::vector<graph::Parameter*> const& parameters)
    {
        std::string const source = "policy.ppokit";
        std::istringstream in(files.Read("policy.ppokit"));
        in.imbue(std::locale::classic());
        auto const header = artifacts::ReadCompatibleHeader(in, identity, source, false);
        if (header.kind != artifacts::ArtifactKind::Policy)
            throw std::runtime_error(source + ": expected a policy, got a training checkpoint");
        auto const tensors = checkpoint::ReadTensors(in, "actor", checkpoint::SizesOf(parameters), source);
        if (normalizer.Running())
            normalizer.Restore(checkpoint::ReadStatistics(in, "observation_statistics", normalizer.Moments().size(), source));
        artifacts::RequirePayloadEnd(in, source);
        checkpoint::Apply(tensors, parameters);
    }

    schema::TaskSchema task;
    artifacts::ArtifactIdentity identity;
    schema::BlockNetworkSpec actor;
    graph::PolicyLayout layout;
    core::ObservationNormalizer normalizer;
};

} // namespace

struct PolicyActor::Impl final
{
    explicit Impl(std::shared_ptr<Model const> source)
        : model(std::move(source)), actor(schema::BuildGraph(model->actor)), parameters(actor.Parameters()),
          inputs(model->layout.actorInputs, model->task.observation.size),
          distribution(model->layout.heads, model->task.actionSize, model->task.observation.size),
          normalized(model->normalizer.Enabled() ? model->task.observation.size : 0), state(actor.StateSize())
    {
        actor.BindStates(&stateRow);
    }

    std::shared_ptr<Model const> model;
    graph::Graph actor;
    std::vector<graph::Parameter*> parameters;
    graph::InputBinder inputs;
    heads::ActionDistribution<double> distribution;
    std::vector<float> normalized;
    std::vector<float> state;
    float const* stateRow = state.data();
};

PolicyActor::PolicyActor(fs::path const& folder, Pins const& expectedPins)
{
    PinnedFiles const files{folder, expectedPins};
    auto model = std::make_shared<Model>(files);
    impl_ = std::make_unique<Impl>(model);
    model->Load(files, impl_->parameters);
}

PolicyActor::PolicyActor(PolicyActor const& other) : impl_(std::make_unique<Impl>(other.impl_->model))
{
    // Each graph owns both its parameters and its forward buffers. Only copy the former.
    for (std::size_t i = 0; i < impl_->parameters.size(); ++i)
        impl_->parameters[i]->value = other.impl_->parameters[i]->value;
}

PolicyActor::~PolicyActor() = default;

schema::TaskSchema const& PolicyActor::Task() const noexcept { return impl_->model->task; }

void PolicyActor::Reset() noexcept
{
    std::fill(impl_->state.begin(), impl_->state.end(), 0.F);
}

void PolicyActor::Decide(float const* observation, float* actions)
{
    Impl& game = *impl_;
    float const* input = observation;
    if (game.model->normalizer.Enabled())
    {
        game.model->normalizer.Normalize(observation, game.normalized.data());
        input = game.normalized.data();
    }
    game.actor.Forward(game.inputs.Bind(input));
    // Same head order and decision as GraphLearnerCore::Mean. Masks and activities read the raw observation.
    auto& distribution = game.distribution;
    std::size_t output = 0;
    auto const head = [&](std::size_t size) -> float const* {
        if (size == 0) return nullptr;
        float const* values = game.actor.Output(output++).values;
        for (std::size_t i = 0; i < size; ++i)
            if (!std::isfinite(values[i])) throw std::runtime_error("policy: non-finite actor output");
        return values;
    };
    heads::HeadOutputs outputs;
    outputs.gaussianMeans = head(distribution.GaussianSize());
    outputs.bernoulliLogits = head(distribution.BernoulliSize());
    outputs.categoricalLogits = head(distribution.CategoricalLogits());
    distribution.Bind(outputs, observation);
    distribution.Mode(actions);
}

void PolicyActor::Advance() noexcept
{
    impl_->actor.ReadStates(0, impl_->state.data());
}

} // namespace ppokit::compute
