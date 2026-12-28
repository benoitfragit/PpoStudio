// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/fuzz/learner_targets.cpp
 * @brief Learners given damaged training files, and networks nobody drew.
 */
#include "fuzz_target.hpp"

#include "ppokit/algorithms/registry.hpp"
#include "ppokit/compute/project_task.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "ppokit/schema/train_schema.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <random>
#include <stdexcept>
#include <string_view>

namespace ppokit::fuzz {
namespace {

namespace fs = std::filesystem;

/** @brief An example and settings so small that an update takes no time. */
struct Lesson final
{
    char const* name;
    char const* example;
    char const* plan;
    bool team;
};

constexpr Lesson Ppo{"ppo", "cart", R"({"schema":"ppokit.train/1","ppo":{"rollout_steps":64,"minibatch":32,"epochs":2}})", false};
constexpr Lesson Lstm{"lstm", "storm", R"({"schema":"ppokit.train/1","ppo":{"rollout_steps":64,"minibatch":32,"epochs":2,"sequence_length":16}})", false};
constexpr Lesson Dqn{"dqn", "catch", R"({"schema":"ppokit.train/1","algorithm":"dqn","dqn":{"rollout_steps":32,"minibatch":16,"replay_steps":256}})", false};
constexpr Lesson Sac{"sac", "tanks",
    R"({"schema":"ppokit.train/1","algorithm":"sac","sac":{"environments":2,"rollout_steps":32,"gradient_steps":2,"random_steps":32,"replay_steps":256,"minibatch":16}})",
    false};
constexpr Lesson Imitation{"imitation", "tanks", R"({"schema":"ppokit.train/1","algorithm":"imitation","imitation":{"minibatch":8}})", false};
constexpr Lesson Mappo{"mappo", "starteam", R"({"schema":"ppokit.train/1","ppo":{"rollout_steps":32,"minibatch":16,"epochs":2}})", true};

/** @brief The same network with layers of a few units. */
std::string Small(std::string const& network)
{
    nlohmann::json graphs = nlohmann::json::parse(WithoutLibraries(network));
    for (char const* side : {"actor", "critic"})
    {
        if (!graphs.contains(side) || !graphs.at(side).contains("nodes")) continue;
        for (nlohmann::json& node : graphs.at(side).at("nodes"))
        {
            if (node.contains("width")) node["width"] = std::min(node.at("width").get<int>(), 4);
            if (node.contains("layers")) node["layers"] = 1;
        }
    }
    return graphs.dump();
}

/** @brief A learner of one agent or of a team, seen from what a user expects of it. */
class Learner
{
public:
    Learner() = default;
    Learner(Learner const&) = delete;
    Learner& operator=(Learner const&) = delete;
    virtual ~Learner() = default;
    /** @brief Plays at random what the learner decides, for this number of updates. */
    virtual void Learn(int updates, std::uint32_t seed) = 0;
    /** @brief The actions of the policy from the start of an episode, always on the same observations. */
    virtual std::vector<float> Plays() = 0;
    virtual std::uint64_t Updates() const = 0;
    virtual void Save(fs::path const& file) = 0;
    virtual void Load(fs::path const& file) = 0;
};

void RequireFinite(std::vector<float> const& actions, char const* promise)
{
    for (float const action : actions)
        if (!std::isfinite(action)) Broken(promise);
}

class OneAgent final : public Learner
{
public:
    OneAgent(algorithms::AlgorithmSetup const& setup)
        : algorithm_(algorithms::MakeSingleAgent(setup)), identity_(schema::ArtifactIdentityOf(setup.task, setup.graphs)),
          observationSize_(setup.task.observation.size), actionSize_(setup.task.actionSize), imitates_(setup.plan.Imitates())
    {
    }

    void Learn(int updates, std::uint32_t seed) override
    {
        std::mt19937 draw(seed);
        auto const unit = [&draw] { return static_cast<float>(draw() % 2001) / 1000.F - 1.F; };
        std::vector<float> observation(observationSize_);
        std::vector<float> next(observationSize_);
        std::vector<float> action(actionSize_);
        for (int update = 0; update < updates; ++update)
        {
            // A copy learns from what it was shown: it does not play.
            while (!imitates_ && !algorithm_->Full())
            {
                for (std::size_t environment = 0; environment < algorithm_->Environments(); ++environment)
                {
                    std::generate(observation.begin(), observation.end(), unit);
                    std::generate(next.begin(), next.end(), unit);
                    algorithms::AlgorithmStep step;
                    algorithm_->Decide(observation.data(), action.data(), step.logProbability, step.value, environment);
                    RequireFinite(action, "a learner decides finite actions");
                    step.observation = observation.data();
                    step.action = action.data();
                    step.reward = unit();
                    step.end = draw() % 16 == 0 ? runtime::StepEnd::Terminated : runtime::StepEnd::Running;
                    if (step.end != runtime::StepEnd::Terminated) step.nextValue = algorithm_->Value(next.data(), environment);
                    algorithm_->Append(step, environment);
                }
            }
            algorithm_->Update();
        }
    }

    std::vector<float> Plays() override
    {
        if (algorithm_->Recurrent()) algorithm_->StartEpisodes();
        std::vector<float> actions(2 * actionSize_);
        for (std::size_t step = 0; step < 2; ++step)
        {
            std::vector<float> const observation(observationSize_, step == 0 ? 0.3F : -0.6F);
            algorithm_->Best(observation.data(), actions.data() + step * actionSize_);
        }
        return actions;
    }

    std::uint64_t Updates() const override { return algorithm_->Updates(); }
    void Save(fs::path const& file) override { algorithm_->SaveTraining(file, identity_); }
    void Load(fs::path const& file) override { algorithm_->LoadTraining(file, identity_); }

private:
    std::unique_ptr<algorithms::SingleAgentAlgorithm> algorithm_;
    artifacts::ArtifactIdentity identity_;
    std::size_t observationSize_;
    std::size_t actionSize_;
    bool imitates_;
};

class ATeam final : public Learner
{
public:
    ATeam(algorithms::AlgorithmSetup const& setup)
        : algorithm_(algorithms::MakeTeam(setup)), identity_(schema::ArtifactIdentityOf(setup.task, setup.graphs)),
          agents_(setup.task.maximumAgents), observations_(agents_ * setup.task.observation.size), actions_(agents_ * setup.task.actionSize),
          available_(agents_, 1)
    {
    }

    void Learn(int updates, std::uint32_t seed) override
    {
        std::mt19937 draw(seed);
        std::size_t const environments = algorithm_->Environments();
        auto const unit = [&draw] { return static_cast<float>(draw() % 2001) / 1000.F - 1.F; };
        std::vector<double> rewards(agents_);
        for (std::uint64_t const last = algorithm_->Updates() + static_cast<std::uint64_t>(updates); algorithm_->Updates() < last;)
        {
            std::generate(observations_.begin(), observations_.end(), unit);
            std::vector<std::vector<float>> actions(environments, actions_);
            std::vector<float const*> const seen(environments, observations_.data());
            std::vector<std::uint8_t const*> const present(environments, available_.data());
            std::vector<float*> decided;
            for (std::vector<float>& each : actions) decided.push_back(each.data());
            algorithm_->Act(seen.data(), present.data(), decided.data(), false);
            for (std::vector<float> const& each : actions) RequireFinite(each, "a team decides finite actions");
            std::generate(observations_.begin(), observations_.end(), unit);
            std::generate(rewards.begin(), rewards.end(), unit);
            std::vector<double const*> const paid(environments, rewards.data());
            std::vector<runtime::StepEnd> const ends(environments, draw() % 16 == 0 ? runtime::StepEnd::Terminated : runtime::StepEnd::Running);
            algorithm_->Observe(seen.data(), present.data(), paid.data(), ends.data());
        }
    }

    std::vector<float> Plays() override
    {
        algorithm_->RestartEpisode();
        std::fill(observations_.begin(), observations_.end(), 0.3F);
        std::size_t const environments = algorithm_->Environments();
        std::vector<float> actions(environments * actions_.size());
        std::vector<float const*> const seen(environments, observations_.data());
        std::vector<std::uint8_t const*> const present(environments, available_.data());
        std::vector<float*> decided;
        for (std::size_t environment = 0; environment < environments; ++environment) decided.push_back(actions.data() + environment * actions_.size());
        algorithm_->Act(seen.data(), present.data(), decided.data(), true);
        return actions;
    }

    std::uint64_t Updates() const override { return algorithm_->Updates(); }
    void Save(fs::path const& file) override { algorithm_->SaveTraining(file, identity_); }
    void Load(fs::path const& file) override { algorithm_->LoadTraining(file, identity_); }

private:
    std::unique_ptr<algorithms::TeamAlgorithm> algorithm_;
    artifacts::ArtifactIdentity identity_;
    std::size_t agents_;
    std::vector<float> observations_;
    std::vector<float> actions_;
    std::vector<std::uint8_t> available_;
};

std::unique_ptr<Learner> MakeLearner(Lesson const& lesson, std::string const& network)
{
    schema::TaskSchema const task = compute::LoadEffectiveTask(Sources() / "examples" / lesson.example);
    schema::BlockGraphSchema const graphs = schema::ParseBlockGraph(network, "network.json", task);
    schema::TrainingPlan const plan = schema::ParseTrainingPlan(lesson.plan, "training.json");
    algorithms::AlgorithmSetup const setup{task, graphs, plan, Scratch()};
    if (lesson.team) return std::make_unique<ATeam>(setup);
    if (plan.Imitates())
    {
        fs::create_directories(Scratch() / "demonstrations");
        WriteFile(Scratch() / "demonstrations/shown.csv", ShownTanks(',', '.'));
    }
    return std::make_unique<OneAgent>(setup);
}

std::string NetworkOf(Lesson const& lesson) { return Small(ReadFile(Sources() / "examples" / lesson.example / "network.json")); }

/** @brief Bit for bit: a number that is not one equals itself. */
bool Same(std::vector<float> const& a, std::vector<float> const& b)
{
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

fs::path SoundFile(Lesson const& lesson) { return Scratch() / (std::string(lesson.name) + "-sound.ppokit"); }

/** @brief The learner of a lesson after three updates, saved in SoundFile. */
Learner& Trained(Lesson const& lesson)
{
    static std::vector<std::pair<std::string, std::unique_ptr<Learner>>> trained;
    for (auto const& [name, learner] : trained)
        if (name == lesson.name) return *learner;
    std::unique_ptr<Learner> learner = MakeLearner(lesson, NetworkOf(lesson));
    learner->Learn(3, 1);
    learner->Save(SoundFile(lesson));
    learner->Load(SoundFile(lesson));
    trained.emplace_back(lesson.name, std::move(learner));
    return *trained.back().second;
}

/** @brief `file` with the date of its save replaced: the same training gives the same content. */
std::string WithoutDate(std::string file)
{
    constexpr std::string_view Created = "\"created\":\"";
    std::size_t const date = file.find(Created);
    if (date != std::string::npos) file.replace(date + Created.size(), 19, "2026-01-01T00:00:00");
    return file;
}

/** @brief All a learner holds, its optimizers and its draws included. */
std::string StateOf(Learner& learner)
{
    fs::path const file = Scratch() / "state.ppokit";
    learner.Save(file);
    return WithoutDate(ReadFile(file));
}

/** @brief A refused file changes nothing; an accepted one plays, and is saved as it was read. */
template<Lesson const& Taught>
void ResumeTraining(std::string const& content)
{
    Learner& learner = Trained(Taught);
    // Each try ends in this state: a refused file changes nothing, and the sound one is read again after an accepted one.
    static std::string const before = StateOf(learner);
    try
    {
        learner.Load(WriteFile(Scratch() / "damaged.ppokit", content));
    }
    catch (std::exception const&)
    {
        if (StateOf(learner) != before) Broken("a refused training file leaves the learner as it was");
        throw;
    }
    std::vector<float> const loaded = learner.Plays();
    RequireFinite(loaded, "an accepted training file plays finite actions");
    learner.Save(Scratch() / "again.ppokit");
    learner.Load(Scratch() / "again.ppokit");
    if (!Same(learner.Plays(), loaded)) Broken("a training saved and read again plays the same");
    learner.Load(SoundFile(Taught));
}

template<Lesson const& Taught>
std::vector<std::string> TrainingFiles()
{
    (void)Trained(Taught);
    // The date of the save would make other damages each day.
    return {WithoutDate(ReadFile(SoundFile(Taught)))};
}

/** @brief Whether a network is small enough to be learned many times a second. */
bool Quick(std::string const& network)
{
    constexpr std::size_t Largest = 64;
    std::size_t value = 0;
    char previous = ' ';
    for (char const letter : network)
    {
        bool const digit = std::isdigit(static_cast<unsigned char>(letter)) != 0;
        if (!digit && (letter == 'e' || letter == 'E') && std::isdigit(static_cast<unsigned char>(previous)) != 0) return false;
        value = digit ? value * 10 + static_cast<std::size_t>(letter - '0') : 0;
        if (value > Largest) return false;
        previous = letter;
    }
    return true;
}

/** @brief A network that is accepted learns, is saved, and plays the same once read again. */
template<Lesson const& Taught>
void LearnNetwork(std::string const& content)
{
    if (!Quick(content)) throw std::runtime_error("too large to be learned here");
    std::unique_ptr<Learner> const learner = MakeLearner(Taught, content);
    try
    {
        learner->Learn(1, 3);
        learner->Save(Scratch() / "learned.ppokit");
    }
    catch (std::exception const& error)
    {
        Broken(std::string("a network that is accepted learns: ") + error.what());
    }
    std::unique_ptr<Learner> const again = MakeLearner(Taught, content);
    try
    {
        again->Load(Scratch() / "learned.ppokit");
    }
    catch (std::exception const& error)
    {
        Broken(std::string("a learner reads the file it wrote: ") + error.what());
    }
    if (!Same(learner->Plays(), again->Plays())) Broken("a learner read again plays the same");
}

template<Lesson const& Taught>
std::vector<std::string> ItsNetwork()
{
    return {NetworkOf(Taught)};
}

/** @brief All the others, for their blocks. */
std::vector<std::string> SmallNetworks()
{
    std::vector<std::string> networks = Networks();
    std::transform(networks.begin(), networks.end(), networks.begin(), Small);
    return networks;
}

} // namespace

std::vector<Target> LearnerTargets()
{
    return {
        {"resume_ppo", ResumeTraining<Ppo>, TrainingFiles<Ppo>, 400},
        {"resume_lstm", ResumeTraining<Lstm>, TrainingFiles<Lstm>, 400},
        {"resume_dqn", ResumeTraining<Dqn>, TrainingFiles<Dqn>, 400},
        {"resume_sac", ResumeTraining<Sac>, TrainingFiles<Sac>, 400},
        {"resume_imitation", ResumeTraining<Imitation>, TrainingFiles<Imitation>, 400},
        {"resume_mappo", ResumeTraining<Mappo>, TrainingFiles<Mappo>, 400},
        {"learn_ppo", LearnNetwork<Ppo>, ItsNetwork<Ppo>, 3000, SmallNetworks, true},
        {"learn_lstm", LearnNetwork<Lstm>, ItsNetwork<Lstm>, 3000, SmallNetworks, true},
        {"learn_dqn", LearnNetwork<Dqn>, ItsNetwork<Dqn>, 3000, SmallNetworks, true},
        {"learn_sac", LearnNetwork<Sac>, ItsNetwork<Sac>, 3000, SmallNetworks, true},
        {"learn_mappo", LearnNetwork<Mappo>, ItsNetwork<Mappo>, 3000, SmallNetworks, true},
    };
}

} // namespace ppokit::fuzz
