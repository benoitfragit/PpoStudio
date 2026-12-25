// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file agent.cpp
 * @brief ppokit::host::Agent over the C functions of ppokit_graph_network (agent_engine.cpp).
 */
#include "ppokit/host/agent.hpp"

#include "agent_abi.h"

#include <cstring>
#include <new>
#include <stdexcept>

namespace ppokit::host {
namespace {

/** @brief Throws what the engine reported: its exceptions do not cross the library. */
void Check(int status)
{
    switch (status)
    {
    case PPOKIT_HOST_OK: return;
    case PPOKIT_HOST_INVALID_ARGUMENT: throw std::invalid_argument(ppokit_host_error());
    case PPOKIT_HOST_LOGIC_ERROR: throw std::logic_error(ppokit_host_error());
    case PPOKIT_HOST_NO_MEMORY: throw std::bad_alloc();
    default: throw std::runtime_error(ppokit_host_error());
    }
}

} // namespace

std::string ControlArgument(int argc, char const* const* argv)
{
    for (int index = 1; index < argc; ++index)
    {
        if (std::strcmp(argv[index], "--control") != 0)
        {
            continue;
        }
        if (index + 1 == argc)
        {
            throw std::invalid_argument("--control needs the address the Studio gives");
        }
        return argv[index + 1];
    }
    return {};
}

struct Agent::Impl final
{
    explicit Impl(AgentOptions const& options)
    {
        std::string const project = options.project.u8string();
        PpokitHostOptions const given{project.c_str(), options.control.c_str(), options.updates, options.saveEvery,
            options.learn ? 1 : 0, options.resume ? 1 : 0};
        PpokitHostAgent* opened = nullptr;
        Check(ppokit_host_open(&given, &opened, &sizes));
        agent.reset(opened);
        weights.resize(sizes.rewards);
        ReadWeights();
    }

    void ReadWeights() noexcept { ppokit_host_weights(agent.get(), weights.data()); }

    struct Close
    {
        void operator()(PpokitHostAgent* opened) const noexcept { ppokit_host_close(opened); }
    };

    PpokitHostSizes sizes{};
    std::unique_ptr<PpokitHostAgent, Close> agent;
    /** @brief Those in force: Learn alone changes them. */
    std::vector<double> weights;
};

Agent::Agent(AgentOptions const& options) : impl_(std::make_unique<Impl>(options)) {}
Agent::~Agent() = default;

std::size_t Agent::ObservationSize() const noexcept { return impl_->sizes.observation; }
std::size_t Agent::ActionSize() const noexcept { return impl_->sizes.action; }
std::size_t Agent::RewardCount() const noexcept { return impl_->sizes.rewards; }
void Agent::Act(float const* observation, float* action)
{
    Check(ppokit_host_act(impl_->agent.get(), observation, action));
}
bool Agent::Learn(double const* rewards, StepEnd end, float const* nextObservation)
{
    std::int32_t updated = 0;
    int const status = ppokit_host_learn(
        impl_->agent.get(), rewards, static_cast<std::int32_t>(end), nextObservation, &updated);
    impl_->ReadWeights();
    Check(status);
    return updated != 0;
}
bool Agent::Learning() const noexcept { return ppokit_host_learning(impl_->agent.get()) != 0; }
bool Agent::Paused() const noexcept { return ppokit_host_paused(impl_->agent.get()) != 0; }
std::uint64_t Agent::Updates() const noexcept { return ppokit_host_updates(impl_->agent.get()); }
std::vector<double> const& Agent::RewardWeights() const noexcept { return impl_->weights; }
void Agent::Save() { Check(ppokit_host_save(impl_->agent.get())); }
void Agent::Finish() { Check(ppokit_host_finish(impl_->agent.get())); }

} // namespace ppokit::host
