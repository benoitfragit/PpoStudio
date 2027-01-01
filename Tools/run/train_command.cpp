// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Opens every part of a training, lets each one refuse it, then archives the former run and starts the loop (training_run.hpp).
 */
#include "train_command.hpp"

#include "campaign.hpp"
#include "collection_training.hpp"
#include "eval_command.hpp"
#include "improve_tools.hpp"
#include "opponents.hpp"
#include "reward_weights.hpp"
#include "stop_request.hpp"
#include "trainee.hpp"
#include "training_checks.hpp"
#include "training_curriculum.hpp"
#include "training_environments.hpp"
#include "training_messages.hpp"
#include "training_publication.hpp"
#include "training_run.hpp"
#include "training_start.hpp"
#include "training_state.hpp"
#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/editor/run_training_state.hpp"
#include "ppokit/environment/environment_library.hpp"
#include "ppokit/eval/best_store.hpp"
#include "ppokit/eval/evaluation.hpp"
#include "ppokit/network/network_library.hpp"
#include "ppokit/runtime/competition.hpp"
#include "ppokit/runtime/curriculum.hpp"
#include "ppokit/runtime/observers.hpp"
#include "ppokit/runtime/publication.hpp"
#include "ppokit/runtime/reward_ledger.hpp"
#include "ppokit/runtime/run_files.hpp"
#include "ppokit/runtime/run_log.hpp"
#include "ppokit/runtime/run_state.hpp"
#include "ppokit/runtime/writer_lock.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "ppokit/schema/train_schema.hpp"

#if PPOSTUDIO_DISTRIBUTED
#include "collection_computers.hpp"
#include "ppokit/distributed/progress_listener.hpp"
#endif

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace ppokit::tools {

namespace fs = std::filesystem;
using runtime::HoldTraining;

namespace {

/**
 * @brief The weights a training run starts with: every environment gets the requested ones
 *        (EffectiveWeights), and they all answer the same.
 * @return The weights in force, as environment 0 reports them.
 */
std::vector<double> EffectiveTrainingWeights(TrainingEnvironments& environments, std::size_t channels,
    std::vector<double> const& requested)
{
    std::vector<double> const weights = EffectiveWeights(environments.At(0).environment, channels, requested);
    for (std::size_t index = 1; index < environments.Count(); ++index)
    {
        if (EffectiveWeights(environments.At(index).environment, channels, requested) != weights)
            throw std::runtime_error("the environments of the run do not report the same reward weights");
    }
    return weights;
}

/**
 * @brief The former run of a project while a run that does not resume takes its place.
 * @details Such a run starts from nothing of an earlier one: Archive() moves the former
 * run's files to checkpoints/archive/run-..., never overwriting them. It is the point of no
 * return of a fresh start, so Train reaches it only after everything that can refuse the
 * new run has been checked. Until Keep(), leaving the scope (the new run could not open its
 * first file) puts the former run back: a run that did not start leaves the project as it
 * found it.
 */
class FormerRunArchive final
{
public:
    explicit FormerRunArchive(RunSetup const& setup)
        : checkpoints_(setup.project.Checkpoints()), files_(runtime::RunFiles(setup.project, setup.suites))
    {
    }
    FormerRunArchive(FormerRunArchive const&) = delete;
    FormerRunArchive& operator=(FormerRunArchive const&) = delete;

    ~FormerRunArchive()
    {
        if (!folder_) return;
        try
        {
            runtime::RestoreArchivedRun(checkpoints_, *folder_, files_);
            std::cerr << "The new run did not start: the former run is back in place.\n";
        }
        catch (std::exception const& error)
        {
            std::cerr << error.what() << '\n';
        }
    }

    /** @brief Archives the former run, if there is one; a move that fails is undone by ArchiveRun. */
    void Archive()
    {
        folder_ = runtime::ArchiveRun(checkpoints_, files_);
        if (folder_) std::cout << "The former run is archived in " << folder_->string() << ".\n";
    }

    /** @brief The new run has started: the former one stays in its archive. */
    void Keep() noexcept { folder_.reset(); }

private:
    fs::path checkpoints_;
    std::vector<fs::path> files_;
    /** @brief Where the former run was moved; empty before Archive, after Keep and without a former run. */
    std::optional<fs::path> folder_;
};

/** @brief Whether `report` says what the present teacher gets on the present suite, in the game as it is trained. */
bool ScoresTeacher(RunSetup const& setup, fs::path const& report, std::string const& teacher, eval::EvaluationSuite const& suite)
{
    std::ifstream in(report, std::ios::binary);
    auto const read = in ? nlohmann::json::parse(in, nullptr, false) : nlohmann::json();
    auto const scenario = setup.project.SettingsFile();
    return read.is_object() && read.value("policy_sha256", std::string()) == teacher
        && read.value("evaluation_suite_sha256", std::string()) == eval::SuiteSha256(suite)
        && !read.contains("curriculum")
        && read.value("scenario_sha256", std::string()) == (scenario ? artifacts::Sha256OfFile(*scenario) : std::string());
}

/**
 * @brief Plays the teacher, when the environment has one, on the suites that follow the training: the score its copy is
 *        compared with.
 * @details A resumed training keeps a report that still holds; a new one always plays the teacher, since a game may read
 * files this program does not know. A teacher that fails stops nothing: the agent learns from the files.
 */
void ScoreTeacher(RunSetup const& setup, bool resume, ipc::Worker* control)
{
    if (!setup.environment->HasTeacher())
    {
        // The score of a teacher that is gone is no longer one to reach.
        Options former;
        former.teacher = true;
        std::error_code ignored;
        for (eval::EvaluationSuite const& suite : setup.suites) fs::remove(ReportPath(setup, former, suite.name), ignored);
        return;
    }
    std::string const digest = artifacts::Sha256OfFile(setup.environment->Path());
    Options asked;
    asked.teacher = true;
    for (eval::EvaluationSuite const& suite : setup.suites)
    {
        if (suite.everyUpdates == 0) continue;
        fs::path const report = ReportPath(setup, asked, suite.name);
        if (resume && ScoresTeacher(setup, report, digest, suite)) continue;
        asked.suite = suite.name;
        std::cout << "The teacher plays the test first: its score is the one to reach.\n";
        try
        {
            (void)Evaluate(setup, asked, control);
        }
        catch (std::exception const& failure)
        {
            std::error_code ignored;
            fs::remove(report, ignored);
            std::cerr << "The teacher could not play the test, so there is no score to compare the agent with: " << failure.what() << '\n';
        }
    }
}

/** @brief Refuses the options that the project cannot train with. */
void RequireTrainOptions(RunSetup const& setup, Options const& options)
{
    if (!options.teamEvery && (!options.teamRoles.empty() || !options.teamIdentities.empty()))
        throw UsageError("Team labels require --team-diagnostics-every N.");
    if (options.teamEvery && setup.task.maximumAgents < 2)
        throw UsageError("--team-diagnostics-every requires a MAPPO team.");
    if (options.computers)
        if (std::string const reason = WhyNotShared(setup); !reason.empty()) throw UsageError("--computers: " + reason + ".");
    if (options.probeEvery != 0 && setup.task.maximumAgents > 1)
        throw UsageError("--probe-every is for a single agent and this project is a team. Remove the option and set "
                         "\"probes\": { \"every\": 10 } in training.json.");
    if (options.probeEvery != 0 && !setup.network->SupportsSingleAgentProbes())
        throw UsageError("--probe-every: this network library cannot measure the blocks of a single agent. Remove the "
                         "option (the train command of project.json may hold it). Teams use \"probes\" in training.json.");
}

/** @brief What the options ask of a training that starts at update `startUpdate`, else what the profile of its environment says. */
TrainingBudget BudgetOf(RunSetup const& setup, Options const& options, std::uint64_t startUpdate)
{
    constexpr std::uint64_t defaultAdditionalUpdates = 100;
    constexpr std::uint64_t defaultSaveInterval = 10;
    auto absoluteLimit = options.untilUpdate;
    if (!options.untilCurriculum && !absoluteLimit && !options.updates && setup.profile)
        absoluteLimit = setup.profile->maxUpdates;
    std::uint64_t const additional = options.updates.value_or(defaultAdditionalUpdates);
    if (!absoluteLimit && additional > std::numeric_limits<std::uint64_t>::max() - startUpdate)
        throw UsageError("requested training update would overflow");
    TrainingBudget budget;
    // Without a number of updates, a training that goes on until its curriculum is completed has no last update.
    budget.unlimited = options.untilCurriculum && !absoluteLimit && !options.updates;
    budget.target = budget.unlimited ? std::numeric_limits<std::uint64_t>::max()
        : (absoluteLimit ? *absoluteLimit : startUpdate + additional);
    // More updates than the run makes ask for no evaluation: a sweep trains so, whatever the suites of the project.
    if (options.evaluateEvery != 0 && options.evaluateEvery <= budget.target
        && std::none_of(setup.suites.begin(), setup.suites.end(), [](eval::EvaluationSuite const& suite) { return suite.everyUpdates != 0; }))
        throw UsageError("--evaluate-every requires a suite that runs during training: give one of "
            + setup.project.Evaluations().string() + " \"during_training\": {\"every_updates\": N}");
    budget.saveEvery = options.saveEvery.value_or(setup.profile ? setup.profile->checkpointEvery : defaultSaveInterval);
    return budget;
}

#if PPOSTUDIO_DISTRIBUTED
/**
 * @brief The computers that share a training (--computers).
 * @param stopSignals Installed here, before they are waited for: that can be stopped too.
 */
std::unique_ptr<RolloutHelpers> OpenComputers(RunSetup const& setup, Options const& options, ipc::Worker* control,
    std::optional<tools::StopSignals>& stopSignals)
{
    if (setup.environment->Info().parallelInstances == 0)
        std::cout << "The environment library " << setup.environment->Path().filename().string()
                  << " does not declare parallel instances: one thread plays on each computer. Should its environments share something "
                     "that changes, such as one random generator, the result depends on who plays them.\n";
    stopSignals.emplace(tools::TrainingStopNotice);
    return std::make_unique<TrainingComputers>(setup, CollectionThreads(setup, options), setup.project.Checkpoints() / "computers.json",
        distributed::ProgressListener{[](std::string const& line) { std::cout << line << std::endl; },
            [control] { return tools::StopGate<ipc::Worker>(control).Stopping(); }});
}
#endif

/**
 * @brief The environments of a training whose learner decides at each step, as they start.
 * @param saved What they were at; nothing for those that keep the state they read themselves.
 */
std::unique_ptr<TrainingEnvironments> OpenSteppedEnvironments(RunSetup const& setup, Options const& options, std::uint64_t seed,
    bool resumed, std::optional<TrainingStateEnvelope> const& saved, runtime::CurriculumEngine const* curriculum)
{
    // "auto" (nothing, or 0) leaves the choice to the run: it takes the threads only if they pay.
    auto environments = std::make_unique<TrainingEnvironments>(setup, seed, setup.environments, CollectionThreads(setup, options),
        options.threads.value_or(0) == 0);
    environments->SetLearning(true);
    if (saved) environments->RestoreTrainingStates(*saved);
    // A fresh run: what the environments may have read of an earlier one (a curriculum) goes.
    // The former run is still in place here (it is archived later): the empty state is
    // what makes an environment forget it, as the environment ABI says.
    else if (!resumed) environments->ForgetTrainingStates();
    if (curriculum) environments->ApplyStage(curriculum->ActiveStageName(), curriculum->StagePayload());
    return environments;
}

/**
 * @brief Refuses a self-play whose script the game does not know.
 * @details Asked of a disposable instance, so neither the training episodes nor the match draws advance.
 */
void RequireScript(RunSetup const& setup, std::string const& script, std::uint64_t environmentSeed, runtime::CurriculumEngine const* curriculum)
{
    environment::Environment probe(setup.environment, setup.project.root, environmentSeed);
    probe.SetLearning(true);
    probe.RestoreTrainingState({});
    if (curriculum) probe.ApplyCurriculumStage(curriculum->ActiveStageName(), curriculum->StagePayload());
    tools::Opponent opponent(*setup.environment, setup.network, setup.project.root);
    opponent.Begin(probe, environmentSeed, script);
}

/**
 * @brief The opponents of a self-play training (--competition), as the checkpoint left them; null without self-play.
 * @throws UsageError when the agent trained with self-play and goes on without, or the reverse.
 */
std::unique_ptr<tools::Competition> OpenCompetition(RunSetup const& setup, Options const& options, TrainingStart const& start,
    std::uint64_t environmentSeed, runtime::CurriculumEngine const* curriculum)
{
    nlohmann::json matches;
    if (start.generation)
    {
        auto const state = nlohmann::json::parse(start.generation->state, nullptr, false);
        // A legacy single-environment state is opaque, even when it happens to contain this key.
        if (state.contains("competition") && state.contains("schema")
            && state.at("schema") == editor::RunTrainingStateSchema)
        {
            if (options.competition.empty())
                throw UsageError("this agent trains with self-play: turn it on (--competition FILE) or start from scratch (--fresh)");
            matches = state.at("competition");
        }
    }
    if (options.competition.empty()) return nullptr;
    if (setup.plan.Imitates()) throw UsageError("self-play requires a learner that collects episodes");
    if (start.resume && matches.is_null())
        throw UsageError("this agent trained without self-play: start from scratch (--fresh)");
    auto const plan = runtime::LoadCompetition(setup.project.root / options.competition);
    auto competition = std::make_unique<tools::Competition>(setup.project, *setup.environment, setup.network,
        setup.environments, plan, setup.settings.seed, matches, start.update,
        tools::SparePoliciesWithin(tools::SpareMemory, setup.graphs));
    // A script name belongs to the game: checked before the previous run is archived.
    if (!start.resume && plan.scripted > 0) RequireScript(setup, plan.script, environmentSeed, curriculum);
    return competition;
}

/**
 * @brief The reward weights a training asks its environments for: the former ones, but for those --reward-weights names.
 * @param former Empty for those of the environment library.
 * @param stepped The environments of the run, null when they are played apart from the learner.
 */
std::vector<double> AskedWeights(RunSetup const& setup, Options const& options, std::vector<double> former,
    TrainingEnvironments* stepped, std::uint64_t environmentSeed)
{
    if (options.rewardWeights.empty()) return former;
    if (former.empty() && stepped) former = LibraryWeights(setup, stepped->At(0).environment);
    else if (former.empty())
    {
        environment::Environment probe(setup.environment, setup.project.root, environmentSeed);
        former = LibraryWeights(setup, probe);
    }
    return RequestedWeights(setup, std::move(former), options.rewardWeights);
}

/**
 * @brief Opens the journal of a training that everything has accepted.
 * @details A run that does not resume now takes the place of the former one, which is put back if the journal
 * cannot be opened.
 * @param competition The opponents of a self-play, whose first one is the untrained policy; null without.
 */
runtime::RunLogWriter OpenJournal(RunSetup const& setup, TrainingStart const& start, runtime::RunHeader const& header,
    runtime::RewardLedger& ledger, Trainee& trainee, tools::Competition* competition)
{
    FormerRunArchive formerRun(setup);
    if (!start.resume) formerRun.Archive();
    fs::path const file = setup.project.Journal();
    runtime::RunLogWriter journal = start.resume ? runtime::RunLogWriter::Resume(file, header, start.update, &ledger)
                                                 : runtime::RunLogWriter(file, header);
    if (competition && !start.resume) competition->Start([&](fs::path const& path) { trainee.Save({}, path); });
    formerRun.Keep();
    if (auto const& kept = journal.Kept())
        std::cerr << "The journal of the run could not be continued (" << kept->reason << "): it is kept in "
                  << kept->file.string() << " and a new one starts.\n";
    return journal;
}

/** @brief The first line of the journal: the reward channels with their weights, then what the run trains with. */
runtime::RunHeader JournalHeader(RunSetup const& setup, Trainee const& trainee, std::vector<double> const& weights,
    std::uint64_t environmentSeed, std::uint64_t saveEvery)
{
    runtime::RunHeader header;
    header.task = setup.task.name;
    for (std::size_t channel = 0; channel < setup.task.rewards.size(); ++channel)
        header.channels.push_back({setup.task.rewards[channel].name, setup.task.rewards[channel].label, weights[channel]});
    header.settings = trainee.SettingsValues(setup.plan);
    header.settings.emplace_back("environment_seed", static_cast<double>(environmentSeed));
    header.settings.emplace_back("checkpoint_every", static_cast<double>(saveEvery));
    // A run of one environment keeps the journal it always wrote.
    if (setup.environments > 1) header.settings.emplace_back("environments", static_cast<double>(setup.environments));
    return header;
}

/**
 * @brief The discount the learner trains with (a team library may own its settings): the ledger's
 *        discounted sums and the potential shaping must use it.
 * @param settings Those of the learner, as the journal records them.
 */
double TrainedDiscount(RunSetup const& setup, runtime::NamedValues const& settings)
{
    double discount = setup.settings.gamma;
    for (auto const& [name, value] : settings)
    {
        if (name == "gamma") discount = value;
    }
    return discount;
}

/** @brief Refuses "potential" reward channels, shaped with the discount of training.json, when the learner trains with another. */
void RequireSameDiscount(RunSetup const& setup, double trained)
{
    bool const potentials = std::any_of(setup.task.rewards.begin(), setup.task.rewards.end(),
        [](schema::RewardChannel const& channel) { return channel.potential; });
    if (potentials && std::abs(trained - setup.settings.gamma) > 1e-6)
        throw std::runtime_error("\"potential\" reward channels are shaped with training.json's gamma "
            + std::to_string(setup.settings.gamma) + ", but the learner trains with " + std::to_string(trained)
            + ": set the same discount");
}

} // namespace

int Train(RunSetup const& setup, Options const& options, ipc::Worker* control)
{
    schema::Project const& project = setup.project;
    // Reject unsupported probes before even creating a lock file or recovering an interrupted publication.
    RequireTrainOptions(setup, options);
    runtime::WriterLock const writer = HoldTraining(project);
    fs::path const checkpoints = project.Checkpoints();
    fs::create_directories(checkpoints);
    runtime::RecoverPublication(project);
    eval::RemoveAbandonedBestFiles(checkpoints);
    bool const resume = ResumesTraining(setup, options);
    // From here to the journal nothing of a former run is moved or written: a run that is
    // refused (learner, curriculum, options, environment, observers) leaves the project as it is.
    if (setup.plan.Imitates()) AnnounceImitation(setup, options);
    std::unique_ptr<Trainee> const trainee = CreateTrainee(setup, {options.probeEvery, options.teamEvery, options.teamRoles, options.teamIdentities});
    RequireEnvironments(setup, *trainee);
    if (setup.plan.randomPerEnvironment) RequireCollectionApart(setup);
    (void)GiveUpdateThreads(*trainee, options);
    TrainingStart const start = LoadStart(setup, *trainee, resume);
    StartedCurriculum started = StartCurriculum(setup, options, start);
    // Null when no curriculum runs, and when none waits to be switched on again.
    runtime::CurriculumEngine* const curriculum = started.engine ? &*started.engine : nullptr;
    PausedCurriculum const* const paused = started.paused ? &*started.paused : nullptr;
    TrainingBudget const budget = BudgetOf(setup, options, start.update);
    // One stop decision for the Studio (control channel) and the terminal (Ctrl+C, SIGTERM). Waiting for the computers can be stopped too.
    std::optional<tools::StopSignals> stopSignals;
    std::unique_ptr<RolloutHelpers> helpers;
    std::error_code noStatus;
    fs::remove(checkpoints / "computers.json", noStatus);
#if PPOSTUDIO_DISTRIBUTED
    if (options.computers) helpers = OpenComputers(setup, options, control, stopSignals);
#endif
    std::uint64_t const environmentSeed = EnvironmentSeedAt(setup, start.update);
    std::optional<TrainingStateEnvelope> savedStates = start.state;
    if (resume && !start.generation) savedStates = StatesBesideCheckpoint(checkpoints, start.update);
    // With a generator per environment the rollouts are played apart from the learner; otherwise it decides at each step.
    std::unique_ptr<TrainingEnvironments> stepped;
    std::unique_ptr<MergedRollouts> merged;
    if (setup.plan.randomPerEnvironment)
        merged = std::make_unique<MergedRollouts>(setup, *trainee,
            StartOfEnvironments(setup, environmentSeed, resume, savedStates, curriculum),
            [&setup](std::uint64_t update) { return EnvironmentSeedAt(setup, update); }, CollectionThreads(setup, options),
            checkpoints / "opponents", helpers.get());
    else stepped = OpenSteppedEnvironments(setup, options, environmentSeed, resume, savedStates, curriculum);
    TrainedEnvironments& environments = merged ? static_cast<TrainedEnvironments&>(*merged) : *stepped;
    environments.competition = OpenCompetition(setup, options, start, environmentSeed, curriculum);
    // A resumed run keeps the weights it was trained with, but for those --reward-weights names; its journal
    // then records the change (RunLogWriter::Resume).
    std::vector<double> const formerWeights = FormerWeights(setup, start);
    std::vector<double> const askedWeights = AskedWeights(setup, options, formerWeights, stepped.get(), environmentSeed);
    std::vector<double> const weights =
        merged ? merged->Prepare(askedWeights) : EffectiveTrainingWeights(*stepped, setup.task.rewards.size(), askedWeights);
    if (setup.plan.improvement.demonstrations) tools::CheckDemonstratedWeights(project, setup.task, weights, resume);

    runtime::RunHeader const header = JournalHeader(setup, *trainee, weights, environmentSeed, budget.saveEvery);
    std::size_t const agents = setup.environment->Info().agentCapacity;
    runtime::RewardLedger ledger(weights, agents * environments.Count());
    double const discount = TrainedDiscount(setup, header.settings);
    ledger.SetDiscount(discount);
    RequireSameDiscount(setup, discount);
    auto observers = std::make_unique<runtime::ObserverSet>(setup.task, setup.graphs.observers, agents,
        setup.settings.seed);
    if (control) control->SetObservableEnvironments(static_cast<std::uint32_t>(environments.Count()));
    // Before the files of the former run move: a stop during this test leaves the project as it is.
    if (setup.plan.Imitates() || setup.plan.improvement.Asked()) ScoreTeacher(setup, resume, control);
    // Everything that can refuse the run has accepted it.
    runtime::RunLogWriter journal = OpenJournal(setup, start, header, ledger, *trainee, environments.competition.get());
    // The Studio reads where the curriculum stands from its status: it is written when the run
    // starts (a new run, a curriculum that starts again) and at each stage it reaches, not only
    // with a checkpoint.
    if (curriculum) WriteCurriculumStatus(project, curriculum->StatusJson());
    TrainingRun run{setup, options, control, budget, *trainee, curriculum, paused, helpers.get(), environments, merged.get(),
        stepped.get(), ledger, observers, journal};
    // JSBSim resumes at a new episode. An environment's reset waits until a transition actually
    // needs it (TrainedEnvironment::needsReset), so a boundary checkpoint retains the stream
    // for the next start.
    if (resume) run.published = start.update;
    std::vector<std::string> const pending = start.generation ? start.generation->pendingCampaigns : std::vector<std::string>();
    // The new weights belong to the checkpoint from now on: a run killed before its next save keeps them.
    if (resume && !options.rewardWeights.empty() && askedWeights != formerWeights) run.Save(pending);
    run.StartHistory(resume);
    run.started = run.stageStarted = std::chrono::steady_clock::now();
    run.Announce(environmentSeed, started.file);
    if (!stopSignals) stopSignals.emplace(tools::TrainingStopNotice);
    if (!pending.empty())
        if (std::optional<int> const code = run.FinishCampaigns(pending)) return *code;
    while (run.GoesOn())
        if (std::optional<int> const code = run.MakeUpdate()) return *code;
    return run.End();
}

} // namespace ppokit::tools
