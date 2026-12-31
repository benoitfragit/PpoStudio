// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/collection_computers.hpp
 * @brief `train --computers`: the environments of a training shared with other computers.
 * @details RemotePlayer plays a span through `ppokit-run serve-collection` on one computer. TrainingComputers finds the computers,
 * measures them, shares the environments, and says who does what: to the user, and to Studio (checkpoints/computers.json).
 */
#pragma once

#include "campaign_helpers.hpp"
#include "collection.hpp"
#include "collection_training.hpp"
#include "computers_session.hpp"
#include "shared_campaigns.hpp"
#include "ppokit/distributed/computers.hpp"
#include "ppokit/distributed/progress_listener.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::tools {

struct CollectionMessageHead;

/** @brief A span of environments played by another computer. */
class RemotePlayer final : public RolloutPlayer
{
public:
    /**
     * @param threads Of that computer: they give the spans it plays apart (SpansOf).
     * @param opponents Folder of the frozen policies on this computer: those the other one lacks are sent before a rollout.
     * @param silence Without a word for so long, it is lost (ProgramSilence).
     * @param stopping Whether the user asked to stop: what is loaded or measured there is then not waited for.
     */
    RemotePlayer(RunSetup const& setup, std::shared_ptr<distributed::RemoteProgram> program, std::size_t threads,
        std::filesystem::path opponents, std::chrono::milliseconds silence, std::function<bool()> stopping = {});

    CollectionState Prepare(CollectionStart const& start) override;
    CollectionState State() const override { return state_; }
    std::size_t Threads() const override { return std::min(threads_, state_.states.size()); }
    std::vector<EnvironmentSpan> Spans() const override { return spans_; }
    CollectionState ApplyStage(StageToPlay const& stage) override;
    CollectionState SetWeights(std::vector<double> const& weights) override;
    std::vector<CollectedSpan> Collect(CollectionOrder const& order, std::atomic<bool> const& abandoned) override;
    PlayingSpeed Measure(CollectionOrder const& order, std::chrono::milliseconds limit) override;
    /** @brief What a byte takes to come here: the least that a Measure saw. */
    double SecondsPerByte() const noexcept { return secondsPerByte_; }
    std::shared_ptr<distributed::RemoteProgram> const& Program() const noexcept { return program_; }

private:
    /** @brief Sends what `encode` makes of the number of a new order. @return This number. */
    template<typename EncodeOrder>
    std::uint64_t Order(EncodeOrder&& encode);
    /** @brief The next answer to `number`; nothing once `abandoned`. @throws OrderFailed, PlayerLost */
    std::optional<distributed::Bytes> Answer(std::uint64_t number, std::chrono::milliseconds silence, std::atomic<bool> const* abandoned);
    /** @brief An order that State answers. */
    template<typename EncodeOrder>
    CollectionState Change(EncodeOrder&& encode, std::size_t environments);
    void SendPolicies(std::vector<std::string> const& pool);

    LogShape shape_;
    std::shared_ptr<distributed::RemoteProgram> program_;
    std::size_t threads_;
    std::filesystem::path opponents_;
    std::chrono::milliseconds silence_;
    std::function<bool()> stopping_;
    std::uint64_t number_ = 0;
    std::vector<EnvironmentSpan> spans_;
    CollectionState state_;
    /** @brief Digests of the policies it has. */
    std::vector<std::string> sent_;
    double secondsPerByte_ = std::numeric_limits<double>::infinity();
};

/** @brief What this computer and the others are expected to do for a project. */
struct ComputersForecast final
{
    struct Computer final
    {
        std::string id;
        std::string name;
        bool here = false;
        std::size_t environments = 0;
    };
    std::vector<Computer> computers;
    /** @brief The collection of a rollout by this computer alone, and by all of them: from the measure, then from the last rollout. */
    double aloneSeconds = 0.0;
    double sharedSeconds = 0.0;
};

/** @brief The computers that help one training. */
class TrainingComputers final : public RolloutHelpers
{
public:
    /**
     * @param threads Of this computer, for the collection.
     * @param status File written after each update (`ppokit.computers-status/1`); none when empty.
     */
    TrainingComputers(RunSetup const& setup, std::size_t threads, std::filesystem::path status, distributed::ProgressListener listener);
    ~TrainingComputers() override;

    /** @brief Uses at most this many computers beside this one from the next sharing on. */
    void LimitTo(std::size_t helpers) noexcept { limit_ = helpers; }
    /** @brief Computers that are ready, whether they have environments or not. */
    std::size_t Ready() const noexcept { return helpers_.size(); }
    ComputersForecast const& Forecast() const noexcept { return forecast_; }
    /** @brief Bytes exchanged with every computer since the start. */
    distributed::TrafficReport Traffic() const;

    std::vector<Share> ShareEnvironments(RolloutPlayer& here, std::size_t environments, Measure const& measure) override;
    std::string Lose(RolloutPlayer& player, std::string const& reason) override;
    std::string LookForLost() override;
    void Report(UpdateWork const& work) override;
    CampaignHelpers* Campaigns() override;

private:
    struct Known;

    /** @brief Starts the program of each of `present` that has none. @return Their names. */
    std::vector<std::string> Welcome(std::vector<Helper> const& present);
    /** @brief The computer of this player; null for the player of this one. */
    Known* Of(RolloutPlayer const* player) const;
    /** @brief Whether a computer that was added does not help. */
    bool SomeoneMissing() const;
    /** @brief Measures every computer again as soon as the speed of one is not known: two times taken apart do not compare. */
    void MeasureAll(RolloutPlayer& here, std::size_t environments, Measure const& measure);
    /** @brief What the last rollout says of the speed of each computer. */
    void Learn(UpdateWork const& work);
    /** @brief Environments for this computer, then for each of the others. */
    std::vector<std::size_t> Counts(std::size_t environments);
    void WriteStatus(UpdateWork const& work);

    RunSetup const& setup_;
    std::size_t threads_;
    std::filesystem::path status_;
    distributed::ProgressListener listener_;
    ComputersSession session_;
    std::vector<std::unique_ptr<Known>> helpers_;
    /** @brief Names and identities of those that went away. */
    std::vector<distributed::ComputerDescription> lost_;
    /** @brief Those whose work was no good stay out, until they connect again: a connection that ended is not kept. */
    std::vector<std::weak_ptr<distributed::Computer>> excluded_;
    /** @brief Seconds this computer takes for one environment and one rollout, on one thread. */
    double hereSeconds_ = 0.0;
    std::size_t limit_;
    bool gathered_ = false;
    /** @brief The training ends: nobody is waited for any more. */
    std::atomic<bool> closing_{false};
    ComputersForecast forecast_;
    std::unique_ptr<SharedCampaigns> campaigns_;
    std::string message_;
    /** @brief The tests share without measuring: PPOKIT_COMPUTERS_EVEN_SHARES. */
    bool even_;
    /** @brief Waits for the missing computers while the training goes on; alone to use the session meanwhile. Last: it ends first. */
    std::future<std::vector<Helper>> looking_;
};

} // namespace ppokit::tools
