// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/collection_training.hpp
 * @brief The rollouts of a training, played step by step with its learner or apart from it, and what reads their steps.
 * @details Without a generator per environment the learner decides at each step (PlayWithLearner). With it the rollout is
 * played by RolloutPlayers, merged, then read back in the order a single program would have played it (MergedRollouts):
 * the result does not depend on who played what.
 */
#pragma once

#include "campaign_helpers.hpp"
#include "collection.hpp"
#include "trainee.hpp"
#include "training_environments.hpp"
#include "ppokit/runtime/curriculum.hpp"
#include "ppokit/runtime/observers.hpp"
#include "ppokit/runtime/reward_ledger.hpp"
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::tools {

/**
 * @brief Where the wall time of one update went. A team learner optimizes inside the Record
 *        of its last step, unless its rollout is merged: its record time then holds its update.
 */
struct CollectionTimes final
{
    std::chrono::steady_clock::duration decide{};
    std::chrono::steady_clock::duration environment{};
    std::chrono::steady_clock::duration record{};
    std::chrono::steady_clock::duration collection{};
    std::chrono::steady_clock::duration update{};
    std::uint64_t environmentSteps = 0;
};

/** @brief What the steps of a rollout are read into, and who looks at them. */
struct RolloutReaders final
{
    RunSetup const& setup;
    Trainee& trainee;
    runtime::RewardLedger& ledger;
    /** @brief Null without a curriculum. */
    runtime::CurriculumEngine* curriculum;
    /** @brief The observers, and the environment they watch: `follow` may change both, between two steps. */
    std::unique_ptr<runtime::ObserverSet>& observers;
    std::size_t& observed;
    std::function<void()> follow;
    /** @brief After each step: the place of a pause. */
    std::function<void()> stepped;
    /** @brief An episode decided a promotion. */
    std::function<void(runtime::CurriculumDecision const&)> promoted;
};

/**
 * @brief Where task.json declares the flag whose episodes promote a stage; "won" and "won.rate" both name the flag "won".
 * @throws std::runtime_error naming the stage, when the metric is not declared or is not a flag.
 */
std::size_t PromotionFlag(schema::TaskSchema const& task, std::string const& stage, std::string metric);

/** @brief One rollout for which the learner decides at each step: every environment steps, then everything reads them in turn. */
void PlayWithLearner(TrainingEnvironments& environments, RolloutReaders const& readers, CollectionTimes& times);

/** @brief What a player did in the last rollout: its threads took turns, so that each worked about as long as the others. */
struct PlayerWork final
{
    RolloutPlayer const* player = nullptr;
    std::size_t environments = 0;
    std::size_t threads = 1;
    /** @brief The time of a thread. */
    double decideSeconds = 0.0;
    double environmentSeconds = 0.0;
    double recordSeconds = 0.0;
    /** @brief From the order to its last answer. */
    double answerSeconds = 0.0;

    double PlaySeconds() const noexcept { return decideSeconds + environmentSeconds + recordSeconds; }
};

struct UpdateWork final
{
    std::uint64_t update = 0;
    std::vector<PlayerWork> players;
    /** @brief The whole collection: that of the last player to answer. */
    double collectionSeconds = 0.0;
    double updateSeconds = 0.0;
};

/** @brief The players a training has beside its own threads: other computers. */
class RolloutHelpers
{
public:
    struct Share final
    {
        RolloutPlayer* player = nullptr;
        EnvironmentSpan span;
    };
    /** @brief What a player answered to a measure. */
    struct Measured final
    {
        /** @brief One step of one environment, on one thread. */
        double secondsPerStep = 0.0;
        /** @brief Why it is lost, if it is. */
        std::optional<std::string> lost;
    };
    /** @brief Measures the players while all of them play their share, at most one environment for each thread. */
    using Measure = std::function<std::vector<Measured>(std::vector<Share> const&)>;

    RolloutHelpers() = default;
    RolloutHelpers(RolloutHelpers const&) = delete;
    RolloutHelpers& operator=(RolloutHelpers const&) = delete;
    virtual ~RolloutHelpers() = default;

    /** @brief Shares the environments between `here` and those that are there; each environment once, in order. */
    virtual std::vector<Share> ShareEnvironments(RolloutPlayer& here, std::size_t environments, Measure const& measure) = 0;
    /** @brief This player is no longer used. @return What happened and what is done about it, in a sentence for the user. */
    virtual std::string Lose(RolloutPlayer& player, std::string const& reason) = 0;
    /** @brief Looks for the computers that are missing. @return What to tell the user when one came back; empty otherwise. */
    virtual std::string LookForLost() = 0;
    virtual void Report(UpdateWork const& work) = 0;
    /** @brief Who plays the evaluations of the training with this program; null when nobody helps. */
    virtual CampaignHelpers* Campaigns() = 0;
};

/** @brief The environments of a training whose rollouts are played apart from the learner (training.json "random"). */
class MergedRollouts final : public TrainedEnvironments
{
public:
    /**
     * @param start Every environment of the training; its seed is that of the present update.
     * @param seedAt Seed of the environments that start again at an update, as a resumed training does.
     * @param threads Of this program.
     * @param opponents Folder of the frozen policies.
     * @param helpers May be null.
     */
    MergedRollouts(RunSetup const& setup, Trainee& trainee, CollectionStart start, std::function<std::uint64_t(std::uint64_t)> seedAt,
        std::size_t threads, std::filesystem::path opponents, RolloutHelpers* helpers);

    /**
     * @brief Makes the environments, after `competition` is set.
     * @param weights Weights to start with; empty for those of the environment library.
     * @return Those in force.
     */
    std::vector<double> Prepare(std::vector<double> const& weights);

    std::size_t Count() const noexcept override { return start_.span.count; }
    std::vector<std::string> TrainingStates() const override { return states_; }
    void SetWeights(std::vector<double> const& weights, std::vector<double> const& previous) override;
    void ApplyStage(std::string const& name, std::string const& payload) override;
    void AbandonEpisodes(runtime::RewardLedger& ledger) override;

    /**
     * @brief Plays a rollout, gives it to the learner, then reads it.
     * @details A player that is lost ends the collection: nothing of it was read. The environments are shared again and start new episodes.
     * @return Whether an episode decided another stage: the caller applies it after the update.
     */
    bool Play(RolloutReaders const& readers, CollectionTimes& times);
    /** @brief The learner made its update. */
    void Learned(std::uint64_t update, std::chrono::steady_clock::duration time);
    /** @brief After a save: the place where a player that came back is taken again. */
    void Saved();
    /** @brief What happened to the players since the last call, for the user and the journal. */
    std::vector<std::string> TakeNews() { return std::exchange(news_, {}); }
    /** @brief Who did what in the last rollout. */
    UpdateWork const& Work() const noexcept { return work_; }
    /** @brief Whether this is the work of this program, not that of a helper. */
    bool IsHere(PlayerWork const& work) const noexcept { return work.player == &local_; }
    /** @brief Threads of this program that play. */
    std::size_t Threads() const { return local_.Threads(); }

private:
    CollectionOrder OrderFor(RolloutPlayer const& player);
    std::vector<RolloutHelpers::Measured> Measure(std::vector<RolloutHelpers::Share> const& shares);
    /** @brief Shares the environments and makes them from `start_`, until every player is ready. */
    void Distribute();
    void Lose(RolloutPlayer& player, std::string const& reason);
    /** @brief The environments start again from the last completed update. */
    void StartAgain();
    /** @brief One try: the parts in the order of the environments, or nothing when a player was lost. */
    std::vector<CollectedSpan> Collect(RolloutReaders const& readers);
    bool Merge(std::vector<CollectedSpan> const& parts);
    bool Read(std::vector<CollectedSpan> const& parts, RolloutReaders const& readers);
    /** @brief `change` on every player, whose answers become the state. */
    void Change(std::function<CollectionState(RolloutPlayer&)> const& change);

    RunSetup const& setup_;
    Trainee& trainee_;
    CollectionStart start_;
    std::function<std::uint64_t(std::uint64_t)> seedAt_;
    LocalPlayer local_;
    RolloutHelpers* helpers_;
    std::vector<RolloutHelpers::Share> shares_;
    std::vector<std::string> states_;
    /** @brief Per agent of each environment: it acted in the episode in progress. */
    std::vector<std::uint8_t> acted_;
    /** @brief The episodes in progress are over: the learner and the ledger do not know yet. */
    bool abandoned_ = false;
    std::vector<std::string> news_;
    UpdateWork work_;
};

} // namespace ppokit::tools
