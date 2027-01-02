// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Several environments, teams, networks with memory, threads: the same results whatever plays them.
 */
#include "integration/ppokit_run/support.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "ppokit/artifacts/artifact.hpp"
#include "ppokit/runtime/run_log.hpp"
#include "ppokit/runtime/team_diagnostics.hpp"

namespace run_tests {

namespace {

/** @brief First word and update count of a team_line state file. */
std::pair<std::string, std::uint64_t> ReadTeamState(fs::path const& file)
{
    std::ifstream in(file);
    std::string tag;
    double gain = 0.0;
    std::uint64_t updates = 0;
    in >> tag >> gain >> updates;
    return {tag, updates};
}

} // namespace

/** @brief ppokit-run with a team: training (saves between rollouts only), resume, campaigns, eval, play. */
void Team(fs::path const& root)
{
    fs::path const project = MakeTeamProject(root / "team", 3);
    std::string const at = " --project \"" + project.string() + "\"";

    Outcome const trained = Run("train --updates 3 --fresh" + at);
    Check(trained.code == 0 && Contains(trained.output, "update 3/3")
            && Contains(trained.output, "evaluation 'line' at update 2: 4 episodes, passed"),
        "ppokit-run trains a team and runs its campaigns: " + trained.output);
    if (trained.code != 0) return;
    auto const [trainingTag, trainingUpdates] = ReadTeamState(project / "checkpoints" / "latest.ppokit");
    auto const [policyTag, policyUpdates] = ReadTeamState(project / "checkpoints" / "policy.ppokit");
    Check(trainingTag == "team_line_training" && trainingUpdates == 3 && policyTag == "team_line_policy"
            && policyUpdates == 3,
        "the team DLL saved its training state and policy in its own format at update 3");
    ppokit::runtime::RunLog const log = ppokit::runtime::LoadRunLog(project / "checkpoints" / "metrics.jsonl");
    std::size_t episodes = 0;
    bool sawBoundedReturn = false;
    for (auto const& update : log.updates)
    {
        episodes += update.rewards.episodes;
        if (update.rewards.episodes && update.rewards.channels.size() == 2)
        {
            auto const channelSum = update.rewards.channels[0].episodeMean + update.rewards.channels[1].episodeMean;
            sawBoundedReturn = sawBoundedReturn || std::abs(channelSum - update.rewards.episodeReturnMean) > 1e-6;
        }
    }
    Check(sawBoundedReturn, "the CLI journals the bounded team-line reward fed to the learner");
    Check(log.updates.size() == 3 && log.header.channels.size() == 2 && episodes > 0 && log.evaluations.size() == 2
            && log.evaluations[0].promoted,
        "the journal has the team's updates, episodes and campaigns, the first one the BEST");
    bool teamMetrics = false;
    for (auto const& [name, value] : log.updates[0].ppo)
    {
        teamMetrics = teamMetrics || (name == "learnable_rows" && value == 16.0);
    }
    bool teamSettings = false;
    for (auto const& [name, value] : log.header.settings)
    {
        teamSettings = teamSettings || (name == "gamma" && value == 0.5);
    }
    Check(teamMetrics && teamSettings, "the journal has the team learner's own metrics and settings");
    Check(log.probes.size() == 2 && log.probes[0].update == 2 && log.probes[0].network == "actor"
            && log.probes[1].network == "critic" && log.probes[0].blocks.size() == 1,
        "the journal has the probes of the updates the team learner probed");

    Outcome const resumed = Run("train --resume --updates 1" + at);
    Check(resumed.code == 0 && Contains(resumed.output, "Resuming from") && Contains(resumed.output, "update 4/4"),
        "a team's training resumes: " + resumed.output);
    Outcome const until = Run("train --until-update 5" + at);
    Check(until.code == 0 && Contains(until.output, "update 5/5") && !Contains(until.output, "update 6"),
        "--until-update trains up to an absolute update: " + until.output);
    Outcome const reached = Run("train --until-update 5" + at);
    Check(reached.code == 0 && !Contains(reached.output, "update 6"), "--until-update past the target trains no more");

    Outcome const evaluated = Run("eval" + at);
    Check(evaluated.code == 0 && Contains(evaluated.output, "evaluation 'line' at update 5: 4 episodes, passed")
            && fs::exists(project / "checkpoints" / "evaluation_line.json"),
        "eval plays the team policy, whose file is the DLL's own: " + evaluated.output);

    Outcome const played = Run("play --episodes 2 --best" + at);
    Check(played.code == 0 && Contains(played.output, "BEST of 'line'") && Contains(played.output, "episode 2:"),
        "play --best plays the team's BEST policy: " + played.output);

    // A policy file of the project's own, e.g. a production policy kept apart.
    fs::copy_file(project / "checkpoints" / "policy.ppokit", project / "production_policy.txt");
    Outcome const production = Run("eval --policy production_policy.txt" + at);
    Check(production.code == 0 && Contains(production.output, "evaluation 'line': 4 episodes"),
        "eval --policy evaluates a policy file named relative to the project: " + production.output);
    Outcome const both = Run("play --best --policy production_policy.txt" + at);
    Check(both.code == 2 && Contains(both.output, "select one of"), "--best and --policy together are refused");

    fs::path const changed = MakeTeamProject(root / "team_contract", 3);
    Json changedTask = ReadJson(changed / "task.json");
    changedTask["actions"]["move"]["bounds"] = {-0.5, 1.0};
    WriteJson(changed / "task.json", changedTask);
    Outcome const wrongContract = Run("train --updates 1 --project \"" + changed.string() + "\"");
    Check(wrongContract.code == 1 && Contains(wrongContract.output, "compiled task contract differs")
        && !fs::exists(changed / "checkpoints"), "same-sized incompatible task is refused before training");

    fs::path const mismatch = MakeTeamProject(root / "team_mismatch", 2);
    Outcome const refused = Run("train --updates 1 --project \"" + mismatch.string() + "\"");
    Check(refused.code == 1 && Contains(refused.output, "same sizes or agents"),
        "a task.json with another number of agents than the DLLs is refused: " + refused.output);
}

namespace {

/** @brief A request the loaded network cannot honour must fail before --fresh archives the existing run. */
void RefuseUnsupportedProbes(fs::path const& project)
{
    auto const before = Fingerprint(project);
    auto const result = Run("train --fresh --updates 1 --probe-every 1 --project \"" + project.string() + "\"");
    Check(result.code > 0 && Contains(result.output, "--probe-every") && !before.empty()
            && Fingerprint(project) == before && Archives(project).empty(),
        "unsupported probe request preserves " + project.filename().string() + ": " + result.output);
}

/** @brief The trained episodes each environment of the published state counts (the reach test environment's state). */
std::vector<unsigned long long> PublishedEpisodes(fs::path const& project)
{
    Json const state = PublishedState(project);
    std::vector<unsigned long long> episodes{std::stoull(state.at("environment").get<std::string>())};
    if (state.contains("other_environments"))
    {
        for (Json const& other : state.at("other_environments"))
            episodes.push_back(std::stoull(other.get<std::string>()));
    }
    return episodes;
}

} // namespace

/**
 * @brief Several environments stepped together: the threads change nothing, an environment
 *        library that does not declare parallel instances takes turns, and a rollout the
 *        environments cannot share equally is refused before anything runs.
 */
void SeveralEnvironmentsThreads(fs::path const& root)
{
    fs::path const oneThread = MakeEnvironmentsProject(root / "environments-1-thread", 4);
    fs::path const threads = MakeEnvironmentsProject(root / "environments-3-threads", 4);
    fs::path const serial =
        MakeEnvironmentsProject(root / "environments-serial", 4, PPOKIT_REACH_SERIAL_ENVIRONMENT);
    Outcome const first = Run("train --updates 6 --fresh --threads 1 --project \"" + oneThread.string() + "\"");
    Outcome const second = Run("train --updates 6 --fresh --threads 3 --project \"" + threads.string() + "\"");
    Outcome const third = Run("train --updates 6 --fresh --threads 3 --project \"" + serial.string() + "\"");
    Check(first.code == 0 && Contains(first.output, "Collecting from 4 environments on 1 thread.")
            && Contains(first.output, "update 6/6"),
        "four environments on one thread train: " + first.output);
    Check(second.code == 0 && Contains(second.output, "Collecting from 4 environments on 3 threads."),
        "four environments on three threads train: " + second.output);
    Check(third.code == 0 && Contains(third.output, "Collecting from 4 environments on 1 thread.")
            && Contains(third.output, "does not declare parallel instances"),
        "environments that do not declare parallel instances step one after the other: " + third.output);
    if (first.code != 0 || second.code != 0 || third.code != 0) return;
    Check(SameRun(oneThread, threads), "the number of threads changes no weight, state or journal value");
    Check(SameRun(oneThread, serial), "environments that take turns give the same run as on threads");
    auto const log = ppokit::runtime::LoadRunLog(oneThread / "checkpoints" / "metrics.jsonl");
    bool journaled = false;
    for (auto const& [name, value] : log.header.settings)
    {
        journaled = journaled || (name == "environments" && value == 4.0);
    }
    Check(journaled && log.updates.size() == 6 && log.updates.front().rewards.steps == 512,
        "the journal says how many environments collected, and an update still has the rollout's steps");
    auto const episodes = PublishedEpisodes(oneThread);
    Check(episodes.size() == 4 && std::all_of(episodes.begin(), episodes.end(), [](auto count) { return count > 0; }),
        "the published state keeps the training state of every environment");

    // "auto" needs no option: it times the first steps and takes threads only when they pay.
    // (A machine of one processor has nothing to choose: one thread from the start.)
    fs::path const automatic = MakeEnvironmentsProject(root / "environments-auto", 4);
    Outcome const fourth = Run("train --updates 6 --fresh --threads auto --project \"" + automatic.string() + "\"");
    Check(fourth.code == 0 && SameRun(oneThread, automatic), "--threads auto gives the same run: " + fourth.output);
    bool const oneProcessor = Contains(fourth.output, "Collecting from 4 environments on 1 thread.\n");
    Check(oneProcessor || Contains(fourth.output, "Collection stays on one thread"),
        "steps that cost next to nothing stay on one thread: " + fourth.output);
    fs::path const slow = MakeEnvironmentsProject(root / "environments-auto-slow", 4);
    fs::path const slowOneThread = MakeEnvironmentsProject(root / "environments-slow-1-thread", 4);
    for (fs::path const& project : {slow, slowOneThread}) std::ofstream(project / "slow-step.fixture") << "";
    Outcome const fifth = Run("train --updates 2 --fresh --project \"" + slow.string() + "\"");
    Outcome const sixth = Run("train --updates 2 --fresh --threads 1 --project \"" + slowOneThread.string() + "\"");
    Check(fifth.code == 0 && (oneProcessor || Contains(fifth.output, "Collection goes on on ")),
        "steps that cost enough take the threads after the first ones: " + fifth.output);
    Check(sixth.code == 0 && SameRun(slow, slowOneThread),
        "taking the threads during the run changes nothing in it: " + fifth.output);
    Check(Run("play --threads 2 --project \"" + automatic.string() + "\"").code == 2,
        "--threads is a training option");

    fs::path const uneven = MakeEnvironmentsProject(root / "environments-uneven", 3);
    Outcome const refused = Run("train --updates 1 --fresh --project \"" + uneven.string() + "\"");
    Check(refused.code == 1 && Contains(refused.output, "3 environments cannot share 512 rollout steps equally")
            && Contains(refused.output, "rollout_steps 510 or 513")
            && !fs::exists(uneven / "checkpoints" / "latest.ppokit"),
        "a rollout the environments cannot share equally is refused with the nearest ones: " + refused.output);
}

/** @brief A run of one environment writes what it always did: no trace of several environments. */
void OneEnvironmentIsUnchanged(fs::path const& root)
{
    fs::path const implicit = MakeProject(root / "environments-implicit", 100.0);
    fs::path const explicitOne = MakeEnvironmentsProject(root / "environments-explicit-one", 1);
    Outcome const first = Run("train --updates 4 --fresh --project \"" + implicit.string() + "\"");
    Outcome const second = Run("train --updates 4 --fresh --threads 4 --project \"" + explicitOne.string() + "\"");
    Check(first.code == 0 && second.code == 0 && !Contains(first.output, "Collecting from")
            && !Contains(second.output, "Collecting from"),
        "one environment says nothing of threads: " + second.output);
    if (first.code != 0 || second.code != 0) return;
    Check(SameRun(implicit, explicitOne),
        "\"environments\": 1 is the run without the setting, whatever --threads says");
    Check(!PublishedState(implicit).contains("other_environments"),
        "the published state of one environment has no other environment");
    auto const log = ppokit::runtime::LoadRunLog(implicit / "checkpoints" / "metrics.jsonl");
    bool journaled = false;
    for (auto const& setting : log.header.settings) journaled = journaled || setting.first == "environments";
    Check(!journaled, "the journal of one environment has the settings it always had");
}

/**
 * @brief Resuming with several environments: each one gets its state back; a checkpoint of
 *        a single environment gives it to the first, and the others start afresh; fewer
 *        environments than saved drop the last ones.
 */
void SeveralEnvironmentsResume(fs::path const& root)
{
    fs::path const project = MakeEnvironmentsProject(root / "environments-resume", 1);
    std::string const at = " --project \"" + project.string() + "\"";
    auto const setEnvironments = [&project](std::size_t environments) {
        Json training = ReadJson(project / "training.json");
        training["ppo"]["environments"] = environments;
        WriteJson(project / "training.json", training);
    };
    Check(Run("train --updates 2 --fresh" + at).code == 0, "a run of one environment trains");
    auto const single = PublishedEpisodes(project);
    setEnvironments(4);
    // What the journal's header says of the environments (0: nothing, a run of one).
    auto const journaled = [&project] {
        double environments = 0.0;
        auto const log = ppokit::runtime::LoadRunLog(project / "checkpoints" / "metrics.jsonl");
        for (auto const& [name, value] : log.header.settings)
        {
            if (name == "environments") environments = value;
        }
        return environments;
    };
    Check(journaled() == 0.0, "the journal of one environment does not mention environments");
    Outcome const widened = Run("train --updates 2" + at);
    auto const four = PublishedEpisodes(project);
    Check(journaled() == 4.0
            && ppokit::runtime::LoadRunLog(project / "checkpoints" / "metrics.jsonl").updates.size() == 4,
        "the resumed journal keeps its history and says how many environments now collect");
    Check(widened.code == 0 && Contains(widened.output, "Resuming from") && single.size() == 1 && four.size() == 4
            && four[0] > single[0] && four[1] < four[0] && four[1] > 0,
        "a single-environment checkpoint resumes with four: the first continues its state, the others start theirs: "
            + widened.output);
    Outcome const continued = Run("train --updates 2" + at);
    auto const later = PublishedEpisodes(project);
    bool grew = continued.code == 0 && later.size() == 4;
    for (std::size_t index = 0; grew && index < 4; ++index) grew = later[index] > four[index];
    Check(grew && ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit").updates == 6,
        "four environments resume each with its own state: " + continued.output);
    setEnvironments(2);
    Outcome const narrowed = Run("train --updates 1" + at);
    auto const two = PublishedEpisodes(project);
    Check(narrowed.code == 0 && two.size() == 2 && two[0] > later[0] && two[1] > later[1] && journaled() == 2.0,
        "fewer environments keep the states of the first ones: " + narrowed.output);
    setEnvironments(1);
    Outcome const back = Run("train --updates 1" + at);
    Check(back.code == 0 && !PublishedState(project).contains("other_environments")
            && PublishedEpisodes(project)[0] > two[0] && journaled() == 0.0,
        "back to one environment, the state is a single environment's again: " + back.output);
}

namespace {

/** @brief The sentence of a training that names the seed its environments started from. */
std::string SeedLine(Outcome const& run)
{
    for (std::string const& line : Lines(run.output))
    {
        if (line.rfind("Training environment seed ", 0) == 0) return line;
    }
    return {};
}

/** @brief The training.json key that seeds a run; the environment takes the next number. */
std::uint64_t RunSeed(fs::path const& project)
{
    return ReadJson(project / "training.json").at("ppo").value("seed", std::uint64_t{1});
}

} // namespace

/**
 * @brief Each resume draws episodes of its own, decided by the run's seed and the update it
 *        starts from: never those a fresh run or another resume began with.
 */
void ResumesDrawNewEpisodes(fs::path const& root)
{
    fs::path const project = MakeEnvironmentsProject(root / "resume-seeds", 2);
    fs::path const twin = root / "resume-seeds-twin";
    std::string const at = " --project \"" + project.string() + "\"";
    Outcome const fresh = Run("train --updates 2 --fresh" + at);
    fs::copy(project, twin, fs::copy_options::recursive);
    Outcome const second = Run("train --updates 2" + at);
    Outcome const third = Run("train --updates 2" + at);
    Outcome const again = Run("train --updates 2 --project \"" + twin.string() + "\"");
    Check(Contains(SeedLine(fresh), "seed " + std::to_string(RunSeed(project) + 1) + ","),
        "a fresh run keeps the seed of training.json plus one: " + fresh.output);
    Check(!SeedLine(second).empty() && SeedLine(second) != SeedLine(fresh) && SeedLine(third) != SeedLine(fresh)
            && SeedLine(third) != SeedLine(second),
        "every resume has its own environment seed: " + SeedLine(fresh) + SeedLine(second) + SeedLine(third));
    Check(SeedLine(again) == SeedLine(second), "the same resume draws the same episodes: " + SeedLine(again));
}

/** @brief An environment that fails during a step ends the run with its reason, on one thread or several. */
void SeveralEnvironmentsFailure(fs::path const& root)
{
    for (char const* threads : {"1", "3"})
    {
        fs::path const project = MakeEnvironmentsProject(root / (std::string("environments-failure-") + threads), 4);
        if (!(std::ofstream(project / "fail-step.fixture") << 5))
            throw std::runtime_error("cannot write the failing step fixture");
        Outcome const failed = Run(std::string("train --updates 2 --fresh --threads ") + threads + " --project \""
            + project.string() + "\"");
        Check(failed.code == 1 && Contains(failed.output, "the reach environment fails at step 5")
                && !fs::exists(project / "checkpoints" / "latest.ppokit"),
            std::string("a step that fails ends the run with its reason (threads ") + threads + "): " + failed.output);
    }
}

/**
 * @brief The curriculum with several environments. A promotion decided when an episode ends
 *        reaches each other environment at the end of its own episode, and those episodes,
 *        begun under the former stage, do not count for the new one; nor do the episodes of
 *        its rehearsal blocks.
 */
void SeveralEnvironmentsCurriculum(fs::path const& root)
{
    constexpr std::size_t FirstWindow = 5;
    Json const stages = Json::array({
        {{"name", "first"}, {"payload", Json::object()},
            {"promotion", {{"source", "episode"}, {"metric", "reached"}, {"window", FirstWindow}, {"threshold", 0.0}}}},
        {{"name", "second"}, {"payload", Json::object()},
            {"promotion", {{"source", "episode"}, {"metric", "reached"}, {"window", 100000}, {"threshold", 1.0}}}}});
    // Episodes of the journal, and those the second stage counted, for one and for four environments.
    std::size_t counted[2] = {0, 0};
    std::size_t completed[2] = {0, 0};
    fs::path projects[2];
    for (std::size_t index = 0; index < 2; ++index)
    {
        projects[index] = MakeEnvironmentsProject(root / (index == 0 ? "curriculum-one" : "curriculum-four"),
            index == 0 ? 1 : 4);
        WriteCurriculum(projects[index], stages);
        Outcome const trained = Run("train --updates 4 --fresh --project \"" + projects[index].string() + "\"");
        Check(trained.code == 0 && Contains(trained.output, "Promoted after 5 eligible episodes"),
            "the episodes of the environments promote the stage: " + trained.output);
        if (trained.code != 0) return;
        Json const curriculum = PublishedCurriculum(projects[index]);
        Check(curriculum.at("stage") == "second", "the second stage is the one in force");
        counted[index] = curriculum.at("episodes").get<std::size_t>();
        auto const log = ppokit::runtime::LoadRunLog(projects[index] / "checkpoints" / "metrics.jsonl");
        for (auto const& update : log.updates)
            completed[index] += update.rewards.episodes;
    }
    Check(counted[0] == completed[0] - FirstWindow,
        "one environment: every episode after the promotion counts for the new stage");
    // The three other environments were in an episode begun under the first stage: those do not count.
    Check(counted[1] < completed[1] - FirstWindow && counted[1] + 3 >= completed[1] - FirstWindow,
        "four environments: the episodes begun under the former stage do not count for the new one ("
            + std::to_string(counted[1]) + " of " + std::to_string(completed[1]) + ")");
    fs::path const threads = MakeEnvironmentsProject(root / "curriculum-four-threads", 4);
    WriteCurriculum(threads, stages);
    Outcome const again = Run("train --updates 4 --fresh --threads 3 --project \"" + threads.string() + "\"");
    Check(again.code == 0 && SameRun(projects[1], threads),
        "the curriculum advances the same way on several threads: " + again.output);

    // PS02: "second" rehearses "first" one block out of two (blocks of one update). The
    // episodes of its rehearsal blocks train but never enter its promotion window.
    fs::path const rehearsed = MakeEnvironmentsProject(root / "curriculum-four-rehearsals", 4);
    Json weighted = stages;
    weighted[1]["rehearsal_weights"] = {{"first", 1}, {"second", 1}};
    WriteJson(rehearsed / "curriculum.json", Json{{"schema", "ppokit.curriculum/1"}, {"id", "reach-rehearsals"},
                                                 {"block_updates", 1}, {"stages", weighted}});
    Json manifest = ReadJson(rehearsed / "project.json");
    manifest["externalCurriculum"] = "curriculum.json";
    manifest["externalCurriculumProgress"] = "checkpoints/curriculum-status.json";
    WriteJson(rehearsed / "project.json", manifest);
    Outcome const rehearsing = Run("train --updates 8 --fresh --threads 2 --project \"" + rehearsed.string() + "\"");
    Check(rehearsing.code == 0 && Contains(rehearsing.output, "Promoted after 5 eligible episodes"),
        "a curriculum with rehearsals of episodes trains: " + rehearsing.output);
    if (rehearsing.code != 0) return;
    Json const window = PublishedCurriculum(rehearsed);
    std::uint64_t const promotion = window.at("stage_start_update").get<std::uint64_t>();
    std::size_t ownEpisodes = 0;
    std::size_t rehearsalEpisodes = 0;
    auto const journal = ppokit::runtime::LoadRunLog(rehearsed / "checkpoints" / "metrics.jsonl");
    for (auto const& update : journal.updates)
    {
        if (update.update <= promotion + 1) continue;
        (update.stage == "second" ? ownEpisodes : rehearsalEpisodes) += update.rewards.episodes;
    }
    Check(window.at("stage") == "second" && rehearsalEpisodes > 0
            && window.at("episodes").get<std::size_t>() <= ownEpisodes,
        "the episodes of a rehearsal block do not count for the stage being learned ("
            + window.at("episodes").dump() + " counted, " + std::to_string(ownEpisodes) + " of its own, "
            + std::to_string(rehearsalEpisodes) + " rehearsed)");
}

/**
 * @brief The observers watch one environment and only watch: a run is the same with or
 *        without them, and whichever environment the Studio chooses, even while paused.
 */
void SeveralEnvironmentsObservers(fs::path const& root)
{
    fs::path const watched = MakeEnvironmentsProject(root / "environments-watched", 4);
    fs::path const unwatched = MakeEnvironmentsProject(root / "environments-unwatched", 4);
    Json network = ReadJson(unwatched / "network.json");
    network.erase("observers");
    network.erase("components");
    WriteJson(unwatched / "network.json", network);
    Outcome const first = Run("train --updates 4 --fresh --project \"" + watched.string() + "\"");
    Outcome const second = Run("train --updates 4 --fresh --project \"" + unwatched.string() + "\"");
    Check(first.code == 0 && second.code == 0,
        "runs with and without observers train: " + first.output + second.output);
    if (first.code != 0 || second.code != 0) return;
    Check(SameRun(watched, unwatched), "a run is the same with its observers attached or without any");

    // The Studio chooses environment 2 while the run is paused at its first step, then lets it go on.
    fs::path const chosen = MakeEnvironmentsProject(root / "environments-chosen", 4);
    std::ofstream(chosen / "slow-step.fixture") << ""; // four updates last long enough for the pause to arrive
    ppokit::ipc::Supervisor supervisor;
    auto child = std::async(std::launch::async, [&] {
        return Run("train --updates 4 --fresh --control " + supervisor.Endpoint() + " --project \"" + chosen.string()
            + "\"");
    });
    Check(supervisor.Request(ppokit::ipc::Command::Pause), "pause can be queued before the run starts");
    bool const paused = PollUntil(supervisor, [&] { return supervisor.LastState() == ppokit::ipc::State::Paused; });
    Check(paused, "the run pauses before its first collection step");
    auto const applied = [&supervisor](ppokit::ipc::Command command, ppokit::ipc::CommandState state) {
        auto const result = supervisor.LastCommandResult();
        return result && result->command == command && result->state == state;
    };
    bool const waited = PollUntil(supervisor, [&] {
        return applied(ppokit::ipc::Command::Pause, ppokit::ipc::CommandState::Applied);
    });
    Check(waited && !supervisor.Request(ppokit::ipc::Command::Observe),
        "Observe needs its environment: the plain request is refused");
    Check(supervisor.Observe(9), "an Observe request is queued");
    bool const rejected = PollUntil(supervisor, [&] {
        return applied(ppokit::ipc::Command::Observe, ppokit::ipc::CommandState::Rejected);
    });
    Check(rejected && Contains(supervisor.LastCommandResult()->message, "4 environment(s)"),
        "an environment the run does not have is refused with their number");
    Check(supervisor.Observe(2), "another Observe request is queued");
    bool const observed = PollUntil(supervisor, [&] {
        return applied(ppokit::ipc::Command::Observe, ppokit::ipc::CommandState::Applied);
    });
    supervisor.Tick();
    Check(observed && supervisor.LastState() == ppokit::ipc::State::Paused,
        "choosing the watched environment is applied and leaves the run paused");
    supervisor.Request(ppokit::ipc::Command::Resume);
    Check(PollUntil(supervisor, [&] { return child.wait_for(std::chrono::seconds(0)) == std::future_status::ready; },
              std::chrono::seconds(60)),
        "the resumed run finishes");
    Outcome const third = child.get();
    Check(third.code == 0 && Contains(third.output, "The observers now watch environment 2."),
        "the run follows the chosen environment: " + third.output);
    // The Studio has its buttons: a run it supervises prints no line to copy; the same run from a terminal does.
    Check(!Contains(third.output, "Next:") && Contains(second.output, "\nNext:\n  play it:      ppokit-run play --project "),
        "only a run from a terminal ends with what to do next: " + third.output + second.output);
    if (third.code != 0) return;
    // The learner and the published state tell whether watching changed the training.
    bool sameLearner = true;
    for (char const* file : {"latest.ppokit", "policy.ppokit"})
    {
        sameLearner = sameLearner && CheckpointWithoutDate(watched / "checkpoints" / file)
                                         == CheckpointWithoutDate(chosen / "checkpoints" / file);
    }
    Check(sameLearner && ReadJson(watched / "checkpoints" / "generation.json").at("state")
            == ReadJson(chosen / "checkpoints" / "generation.json").at("state"),
        "watching another environment changes nothing in the training");
}

/**
 * @brief A world too large for a frame of the live view is never seen there: a training and a play say
 *        so once, with the size of a frame. A world that fits is not spoken of.
 */
void WorldTooLargeForTheLiveView(fs::path const& root)
{
    fs::path const project = MakeProject(root / "wide-world", 100.0);
    Json task = ReadJson(project / "task.json");
    task["world"]["terrain"] = {{"set", {{"capacity", 7500}, {"fields", {"x", "y"}}}}};
    task["world"]["rocks"] = {{"set", {{"capacity", 500}, {"fields", {"x", "y"}}}}};
    WriteJson(project / "task.json", task);
    Json manifest = ReadJson(project / "project.json");
    manifest["libraries"]["environment"] = PPOKIT_REACH_WIDE_ENVIRONMENT;
    WriteJson(project / "project.json", manifest);
    // An observer that sends the points it reads to "port", as the Visualiseur of a project does.
    auto const watch = [&project](std::string const& group) {
        Json network = ReadJson(project / "network.json");
        network["components"] = Json::array({PPOKIT_TEST_VIEW});
        network["observers"] = {{"nodes", {{"seen", {{"type", "input"}, {"from", "world." + group}}},
                                              {"watch", {{"type", "component:dots@1"}, {"config", {{"port", 47000}}}}}}},
            {"edges", Json::array({Json::array({"seen", "watch"})})}};
        WriteJson(project / "network.json", network);
    };
    std::string const at = " --project \"" + project.string() + "\"";
    // 24 bytes for the frame, 12 for its port "points", 4 for each of the 15000 values.
    std::string const expected =
        "The live view cannot show this world (60036 bytes per frame, 60000 at most): record a replay.\n";
    auto const times = [&expected](std::string const& output) {
        std::size_t const first = output.find(expected);
        return first == std::string::npos ? 0 : output.find(expected, first + 1) == std::string::npos ? 1 : 2;
    };
    watch("terrain");
    Outcome const trained = Run("train --updates 2 --fresh" + at);
    Check(trained.code == 0 && times(trained.output) == 1,
        "a training says once that its world is too large for the live view: " + trained.output);
    Outcome const played = Run("play --episodes 2" + at);
    Check(played.code == 0 && times(played.output) == 1, "so does a play: " + played.output);
    watch("rocks");
    Outcome const seen = Run("play --episodes 1" + at);
    Check(seen.code == 0 && !Contains(seen.output, "live view"), "a world that fits is not spoken of: " + seen.output);
}

/**
 * @brief Environments of a library that does not declare parallel instances may share state:
 *        they are called in the same order whether observers watch one of them or not.
 */
void SeveralEnvironmentsTakeTurns(fs::path const& root)
{
    fs::path const watched =
        MakeEnvironmentsProject(root / "environments-turns-watched", 2, PPOKIT_REACH_SERIAL_ENVIRONMENT);
    fs::path const unwatched =
        MakeEnvironmentsProject(root / "environments-turns-unwatched", 2, PPOKIT_REACH_SERIAL_ENVIRONMENT);
    Json network = ReadJson(unwatched / "network.json");
    network.erase("observers");
    network.erase("components");
    WriteJson(unwatched / "network.json", network);
    auto const calls = [](fs::path const& project) {
        std::ifstream file(project / "calls.txt");
        return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
    };
    for (fs::path const& project : {watched, unwatched})
    {
        std::ofstream(project / "call-order.fixture") << "";
        Outcome const run = Run("train --updates 2 --fresh --project \"" + project.string() + "\"");
        Check(run.code == 0, "environments that take turns train: " + run.output);
    }
    std::string const order = calls(watched);
    Check(order.rfind("0 step\n1 step\n0 begin\n1 begin\n", 0) == 0,
        "environments that take turns all step, then all prepare their next step: " + order.substr(0, 60));
    Check(!order.empty() && order == calls(unwatched),
        "the order of their calls does not depend on the observers");
}

/** @brief A paused run of several environments stops cleanly and publishes every environment's state. */
void SeveralEnvironmentsStop(fs::path const& root)
{
    fs::path const project = MakeEnvironmentsProject(root / "environments-stop", 4);
    ppokit::ipc::Supervisor supervisor;
    auto child = std::async(std::launch::async, [&] {
        return Run("train --updates 100000 --fresh --threads 3 --control " + supervisor.Endpoint() + " --project \""
            + project.string() + "\"");
    });
    // Let it collect and update for a while, then pause it between two steps and stop it.
    bool const running = PollUntil(supervisor, [&] {
        return supervisor.Connected() && supervisor.LastState() == ppokit::ipc::State::Running
            && fs::exists(project / "checkpoints" / "generation.json");
    }, std::chrono::seconds(60));
    Check(running, "the run of four environments trains under supervision");
    supervisor.Request(ppokit::ipc::Command::Pause);
    bool const paused = PollUntil(supervisor, [&] { return supervisor.LastState() == ppokit::ipc::State::Paused; },
        std::chrono::seconds(60));
    Check(paused, "the run pauses between two steps of its environments");
    supervisor.Request(ppokit::ipc::Command::Stop);
    Check(PollUntil(supervisor, [&] { return child.wait_for(std::chrono::seconds(0)) == std::future_status::ready; },
              std::chrono::seconds(60)),
        "stop during pause ends the run");
    Outcome const stopped = child.get();
    Check(stopped.code == 0 && Contains(stopped.output, "Stopped on request at update"),
        "a stopped run of several environments saves and exits: " + stopped.output);
    if (stopped.code != 0) return;
    auto const header = ppokit::artifacts::ReadArtifactHeader(project / "checkpoints" / "latest.ppokit");
    Check(header.updates >= 1 && ReadJson(project / "checkpoints" / "generation.json").at("update") == header.updates
            && PublishedEpisodes(project).size() == 4,
        "the checkpoint of the stop is a complete update with the state of every environment");
    Outcome const resumed = Run("train --updates 1 --project \"" + project.string() + "\"");
    Check(resumed.code == 0 && Contains(resumed.output, "Resuming from"), "the stopped run resumes: " + resumed.output);
}

/**
 * @brief A team (MAPPO, PPOKit graph networks) on several environments: the threads change
 *        nothing; curriculum stages that change the team reach every environment between two
 *        of its episodes; a network library of a single environment refuses several.
 * @details The team_line environment refuses a step after a stage without a new episode: a
 * stage given to an environment in the middle of an episode, or an environment left without
 * its reset, fails the run.
 */
void TeamOnSeveralEnvironments(fs::path const& root)
{
    fs::path const oneThread = MakeTeamGraphProject(root / "team-environments-1-thread", 2);
    fs::path const threads = MakeTeamGraphProject(root / "team-environments-2-threads", 2);
    Outcome const first = Run("train --updates 6 --fresh --threads 1 --project \"" + oneThread.string() + "\"");
    Outcome const second = Run("train --updates 6 --fresh --threads 2 --project \"" + threads.string() + "\"");
    Check(first.code == 0 && second.code == 0
            && Contains(second.output, "Collecting from 2 environments on 2 threads."),
        "a team trains on two environments: " + first.output + second.output);
    if (first.code != 0 || second.code != 0) return;
    Check(SameRun(oneThread, threads), "a team's run does not depend on the number of threads");
    RefuseUnsupportedProbes(oneThread);
    fs::path const sampled = MakeTeamGraphProject(root / "team-diagnostics", 2);
    std::string const at = " --project \"" + sampled.string() + "\"";
    auto const refusedLabels = Run("train --updates 1 --team-diagnostics-every 1 --team-roles left,right" + at);
    Check(refusedLabels.code != 0 && !fs::exists(sampled / "checkpoints" / "metrics.jsonl"),
        "wrong number of roles rejected before the journal");
    auto const measured = Run("train --updates 6 --fresh --threads 2 --team-diagnostics-every 2"
        " --team-roles lead,wing,wing --team-identities alpha,bravo,charlie" + at);
    Check(measured.code == 0, "CLI team diagnostics: " + measured.output);
    if (measured.code == 0)
    {
        auto const observed = ppokit::runtime::LoadRunLog(sampled / "checkpoints" / "metrics.jsonl");
        Check(observed.updates.size() == 6, "sampled run retains every update");
        for (auto const& update : observed.updates)
        {
            Check(bool(update.team) == (update.update % 2 == 0), "diagnostics sampled only at absolute multiples");
            if (update.team)
                Check(update.team->slots.size() == 3 && update.team->slots.front().identity == "alpha"
                        && update.team->roles.size() == 2, "labels survive CLI and journal");
        }
        for (char const* name : {"policy.ppokit", "latest.ppokit"})
            Check(CheckpointWithoutDate(oneThread / "checkpoints" / name) ==
                    CheckpointWithoutDate(sampled / "checkpoints" / name),
                "threaded MAPPO diagnostics preserve the baseline checkpoint");
    }
    auto const log = ppokit::runtime::LoadRunLog(oneThread / "checkpoints" / "metrics.jsonl");
    Check(log.updates.size() == 6 && log.updates.front().rewards.steps > 0,
        "the journal of a team on several environments has its updates");

    // At an update: two agents, then one, then three, in both environments at once.
    fs::path const budgeted = MakeTeamGraphProject(root / "team-environments-budget", 2);
    Json const budget{{"source", "updates"}, {"updates", 2}};
    WriteCurriculum(budgeted, Json::array({TeamStage("pair", 2, budget), TeamStage("solo", 1, budget),
        TeamStage("trio", 3, budget)}));
    Outcome const byBudget =
        Run("train --until-curriculum --fresh --threads 2 --project \"" + budgeted.string() + "\"");
    Check(byBudget.code == 0 && Contains(byBudget.output, "Active stage 'solo'")
            && Contains(byBudget.output, "Active stage 'trio'")
            && Contains(byBudget.output, "curriculum ended the training at update 6"),
        "a team on two environments trains across stages of other team sizes: " + byBudget.output);

    // When an episode ends: the other environment takes the new team at the end of its own episode.
    fs::path const promoted = MakeTeamGraphProject(root / "team-environments-episodes", 2);
    Json const episodes{{"source", "episode"}, {"metric", "reached"}, {"window", 3}, {"threshold", 0.0}};
    Json const forever{{"source", "updates"}, {"updates", 100000}};
    WriteCurriculum(promoted, Json::array({TeamStage("pair", 2, episodes), TeamStage("solo", 1, forever)}));
    Outcome const byEpisodes = Run("train --updates 8 --fresh --threads 2 --project \"" + promoted.string() + "\"");
    Check(byEpisodes.code == 0 && Contains(byEpisodes.output, "Promoted after 3 eligible episodes")
            && PublishedCurriculum(promoted).at("stage") == "solo",
        "a stage decided at the end of an episode reaches each environment between two of its episodes: "
            + byEpisodes.output);

    // The test team network (team_sdk.hpp) follows one environment.
    fs::path const native = MakeTeamProject(root / "team-environments-native", 3);
    WriteJson(native / "training.json",
        Json{{"schema", "ppokit.train/1"}, {"ppo", {{"rollout_steps", 16}, {"environments", 2}}}});
    Outcome const refused = Run("train --updates 1 --fresh --project \"" + native.string() + "\"");
    Check(refused.code == 1 && Contains(refused.output, "asks for 2 environments")
            && Contains(refused.output, "collects from 1") && !fs::exists(native / "checkpoints" / "latest.ppokit"),
        "a network library of a single environment refuses several: " + refused.output);
}

namespace {

/**
 * @brief The team_line project whose actor block "embed", the one the centralized critic is
 *        built from, is a memory (gru block), trained through sequences of 4 steps.
 */
fs::path MakeTeamMemoryProject(fs::path const& folder, std::size_t environments)
{
    fs::path const project = MakeTeamGraphProject(folder, environments);
    Json network = ReadJson(project / "network.json");
    network["actor"]["nodes"]["embed"] = Json{{"type", "gru"}, {"width", 4}};
    WriteJson(project / "network.json", network);
    Json training = ReadJson(project / "training.json");
    training["ppo"]["sequence_length"] = 4;
    WriteJson(project / "training.json", training);
    return project;
}

} // namespace

/**
 * @brief A team whose actor remembers, through ppokit-run: every agent of every environment
 *        keeps its memory and the threads change nothing; the training resumes; the saved
 *        policy plays, its memory cleared at each episode; stages that change the team start
 *        from cleared memories; a second memory in the critic works with running observation statistics.
 */
void TeamMemoryOnSeveralEnvironments(fs::path const& root)
{
    fs::path const oneThread = MakeTeamMemoryProject(root / "team-memory-1-thread", 2);
    fs::path const threads = MakeTeamMemoryProject(root / "team-memory-2-threads", 2);
    Outcome const first = Run("train --updates 4 --fresh --threads 1 --project \"" + oneThread.string() + "\"");
    Outcome const second = Run("train --updates 4 --fresh --threads 2 --project \"" + threads.string() + "\"");
    Check(first.code == 0 && second.code == 0 && Contains(first.output, "update 4/4"),
        "a team with memory trains on two environments: " + first.output + second.output);
    if (first.code != 0 || second.code != 0) return;
    Check(SameRun(oneThread, threads), "a team with memory: the number of threads changes no weight, state or journal value");

    Outcome const resumed = Run("train --resume --updates 2 --threads 1 --project \"" + oneThread.string() + "\"");
    Outcome const alsoResumed = Run("train --resume --updates 2 --threads 2 --project \"" + threads.string() + "\"");
    Check(resumed.code == 0 && Contains(resumed.output, "update 6/6") && alsoResumed.code == 0
            && SameRun(oneThread, threads),
        "a team training with memory resumes, the same on one thread and on two: " + resumed.output);
    std::string const at = " --project \"" + oneThread.string() + "\"";
    Outcome const played = Run("play --episodes 3" + at);
    Outcome const again = Run("play --episodes 3" + at);
    Check(played.code == 0 && Contains(played.output, "episode 3:") && played.output == again.output,
        "a team policy with memory plays its episodes, the same each time: " + played.output);

    // Two agents, then one, then three: every stage opens its episodes from cleared memories.
    fs::path const budgeted = MakeTeamMemoryProject(root / "team-memory-curriculum", 2);
    Json const budget{{"source", "updates"}, {"updates", 2}};
    WriteCurriculum(budgeted, Json::array({TeamStage("pair", 2, budget), TeamStage("solo", 1, budget),
        TeamStage("trio", 3, budget)}));
    Outcome const byBudget = Run("train --until-curriculum --fresh --threads 2 --project \"" + budgeted.string() + "\"");
    Check(byBudget.code == 0 && Contains(byBudget.output, "Active stage 'trio'")
            && Contains(byBudget.output, "curriculum ended the training at update 6"),
        "a team with memory trains across stages of other team sizes: " + byBudget.output);

    fs::path const critic = MakeTeamMemoryProject(root / "team-memory-critic", 1);
    Json network = ReadJson(critic / "network.json");
    network["critic"]["nodes"]["trunk"] = Json{{"type", "gru"}, {"width", 16}};
    WriteJson(critic / "network.json", network);
    Json task = ReadJson(critic / "task.json");
    task["observation"]["line"]["normalize"] = "running";
    WriteJson(critic / "task.json", task);
    std::string const project = " --project \"" + critic.string() + "\"";
    Outcome const combined = Run("train --updates 2 --fresh" + project);
    Check(combined.code == 0 && Contains(combined.output, "update 2/2"),
        "two memories with running statistics train from JSON: " + combined.output);
    if (combined.code == 0)
    {
        Outcome const continued = Run("train --updates 1 --resume" + project);
        Check(continued.code == 0 && Contains(continued.output, "update 3/3"),
            "two memories and their normalizers resume: " + continued.output);
        Check(Run("play --episodes 2" + project).code == 0, "the normalized team actor plays without the critic");
    }
}

/**
 * @brief Networks with a memory through ppokit-run: several environments each keep their
 *        memory and the threads change nothing; the training resumes; the saved policy plays
 *        and is evaluated, its memory cleared at each episode.
 */
void MemoryOnSeveralEnvironments(fs::path const& root)
{
    fs::path const oneThread = MakeMemoryProject(root / "memory-1-thread", 4);
    fs::path const threads = MakeMemoryProject(root / "memory-3-threads", 4);
    Outcome const first = Run("train --updates 4 --fresh --threads 1 --project \"" + oneThread.string() + "\"");
    Outcome const second = Run("train --updates 4 --fresh --threads 3 --project \"" + threads.string() + "\"");
    Check(first.code == 0 && Contains(first.output, "update 4/4"), "networks with memory train: " + first.output);
    Check(second.code == 0 && Contains(second.output, "Collecting from 4 environments on 3 threads."),
        "networks with memory train on three threads: " + second.output);
    if (first.code != 0 || second.code != 0) return;
    Check(SameRun(oneThread, threads), "with memories too, the number of threads changes no weight, state or journal value");

    std::string const at = " --project \"" + oneThread.string() + "\"";
    Outcome const resumed = Run("train --resume --updates 2 --threads 1" + at);
    Outcome const alsoResumed = Run("train --resume --updates 2 --threads 3 --project \"" + threads.string() + "\"");
    Check(resumed.code == 0 && Contains(resumed.output, "update 6/6") && alsoResumed.code == 0
            && SameRun(oneThread, threads),
        "a training with memories resumes, the same on one thread and on three: " + resumed.output);
    Outcome const played = Run("play --episodes 3" + at);
    Outcome const again = Run("play --episodes 3" + at);
    Check(played.code == 0 && Contains(played.output, "episode 3:") && played.output == again.output,
        "a policy with memory plays its episodes, the same each time: " + played.output);

    // A single environment takes the same path as several.
    fs::path const single = MakeMemoryProject(root / "memory-single", 1);
    Outcome const alone = Run("train --updates 2 --fresh --project \"" + single.string() + "\"");
    Check(alone.code == 0 && Contains(alone.output, "update 2/2"),
        "networks with memory train on one environment: " + alone.output);
}

namespace {

/** @brief A learner call written down by tests/networks/recording_network.cpp: its name and numbers. */
struct RecordedCall final
{
    std::string name;
    std::vector<std::uint32_t> numbers;

    bool Is(char const* expected, std::vector<std::uint32_t> const& expectedNumbers) const
    {
        return name == expected && numbers == expectedNumbers;
    }

    bool IsUpdate() const { return name == "update"; }
};

constexpr std::uint32_t TerminatedEnd = 1;

/** @brief The learner calls of a run of the recording networks, in their order. */
std::vector<RecordedCall> RecordedCalls(fs::path const& project)
{
    std::ifstream in(project / "abi-calls.txt");
    std::vector<RecordedCall> calls;
    for (std::string line; std::getline(in, line);)
    {
        std::istringstream words(line);
        RecordedCall call;
        words >> call.name;
        for (std::uint32_t number = 0; words >> number;)
        {
            call.numbers.push_back(number);
        }
        calls.push_back(call);
    }
    return calls;
}

/** @brief Whether calls[at] appends the step of `environment`; `terminated` receives whether it ended the episode. */
bool AppendsStepOf(std::vector<RecordedCall> const& calls, std::size_t at, std::uint32_t environment, bool& terminated)
{
    if (at >= calls.size() || calls[at].name != "append" || calls[at].numbers.size() != 2
        || calls[at].numbers[0] != environment)
    {
        return false;
    }
    terminated = calls[at].numbers[1] == TerminatedEnd;
    return true;
}

/** @brief The first call from `at` on that is not an update (a step that fills the rollout is followed by one). */
std::size_t AfterUpdates(std::vector<RecordedCall> const& calls, std::size_t at)
{
    while (at < calls.size() && calls[at].IsUpdate())
    {
        ++at;
    }
    return at;
}

/**
 * @brief Whether `calls` are the steps of the historical host, one after the other (an
 *        update after a step that fills the rollout): decide for each environment in turn, environment 0 first, then for
 *        each in turn value its next state (unless the step terminated) and append its step.
 * @param steps, values Receive the steps and the value calls read.
 */
bool CallsInTurn(std::vector<RecordedCall> const& calls, std::size_t& steps, std::size_t& values)
{
    for (std::size_t at = 0; at < calls.size(); ++steps)
    {
        for (std::uint32_t environment = 0; environment < RecordedEnvironments; ++environment, ++at)
        {
            if (at >= calls.size() || !calls[at].Is("decide", {environment})) return false;
        }
        for (std::uint32_t environment = 0; environment < RecordedEnvironments; ++environment, ++at)
        {
            bool const valued = at < calls.size() && calls[at].Is("value", {environment});
            values += valued ? 1 : 0;
            at += valued ? 1 : 0;
            bool terminated = false;
            if (!AppendsStepOf(calls, at, environment, terminated) || valued == terminated) return false;
        }
        at = AfterUpdates(calls, at);
    }
    return true;
}

/**
 * @brief Whether `calls` are the steps of a host that batches: decide_all, then one value_all
 *        for the environments whose step did not terminate, then append for each in turn.
 * @param steps, values Receive the steps and the states valued.
 */
bool CallsAtOnce(std::vector<RecordedCall> const& calls, std::size_t& steps, std::size_t& values)
{
    for (std::size_t at = 0; at < calls.size(); ++steps)
    {
        if (at + 1 >= calls.size() || !calls[at].Is("decide_all", {RecordedEnvironments})
            || calls[at + 1].name != "value_all")
        {
            return false;
        }
        std::vector<std::uint32_t> const& valued = calls[at + 1].numbers;
        values += valued.size();
        at += 2;
        std::vector<std::uint32_t> continuing;
        for (std::uint32_t environment = 0; environment < RecordedEnvironments; ++environment, ++at)
        {
            bool terminated = false;
            if (!AppendsStepOf(calls, at, environment, terminated)) return false;
            if (!terminated) continuing.push_back(environment);
        }
        if (continuing != valued) return false;
        at = AfterUpdates(calls, at);
    }
    return true;
}

} // namespace

/**
 * @brief A network library written before ppokit_learner_decide_all and ppokit_learner_value_all
 *        sees the calls ppokit-run always made, in their order (a library that keeps a state
 *        between them behaves as it did); one that exports them is asked once per step.
 */
void LibrariesSeeTheirCallOrder(fs::path const& root)
{
    struct Case final
    {
        char const* name;
        char const* library;
        bool (*expected)(std::vector<RecordedCall> const&, std::size_t&, std::size_t&);
        char const* description;
    };
    for (Case const& item : {Case{"recording_old", PPOKIT_RECORDING_NETWORK, &CallsInTurn,
                                 "a library without the batch functions sees decide in turn, then value and append in turn"},
             Case{"recording_batch", PPOKIT_RECORDING_BATCH_NETWORK, &CallsAtOnce,
                 "a library with the batch functions sees decide_all, value_all, then append in turn"}})
    {
        fs::path const project = MakeProject(root / item.name, 100.0);
        fs::remove(project / "network.json");
        Json description = ReadJson(project / "project.json");
        description["libraries"]["network"] = item.library;
        WriteJson(project / "project.json", description);
        Json training = ReadJson(project / "training.json");
        training["ppo"]["environments"] = RecordedEnvironments;
        training["ppo"]["rollout_steps"] = RecordedRolloutSteps;
        training["ppo"]["minibatch"] = RecordedRolloutSteps;
        WriteJson(project / "training.json", training);
        // Even constructing this learner creates abi-calls.txt.
        RefuseUnsupportedProbes(project);
        Outcome const trained = Run("train --updates 3 --fresh --project \"" + project.string() + "\"");
        std::vector<RecordedCall> const calls = RecordedCalls(project);
        std::size_t steps = 0;
        std::size_t values = 0;
        bool const ordered = item.expected(calls, steps, values);
        std::size_t const updates = static_cast<std::size_t>(
            std::count_if(calls.begin(), calls.end(), [](RecordedCall const& call) { return call.IsUpdate(); }));
        Check(trained.code == 0 && ordered && updates == 3 && steps == 3 * RecordedRolloutSteps / RecordedEnvironments && values > 0,
            std::string(item.description) + " (" + std::to_string(steps) + " steps, " + std::to_string(values)
                + " values): " + trained.output);
        if (trained.code == 0) RefuseUnsupportedProbes(project);
    }
}

/**
 * @brief The threads of the updates (--threads) change no byte of a training: PPO with dense
 *        trunks, with a convolution and with a memory (gru), and MAPPO, each trained on 1, 2
 *        and 4 threads, leave the same checkpoints, published state and journal.
 * @details The trunks are 128 wide: their passes of 64 rows are large enough for the learner
 * to share them between its threads (ppokit/graph/parallel.hpp), where the reach scaffold's
 * networks would stay on one.
 */
void UpdateThreadsChangeNothing(fs::path const& root)
{
    auto const widen = [](fs::path const& project, std::function<void(Json&)> const& change) {
        Json network = ReadJson(project / "network.json");
        change(network);
        WriteJson(project / "network.json", network);
        return project;
    };
    auto const wideTrunks = [](Json& network) {
        for (char const* section : {"actor", "critic"}) network[section]["nodes"]["trunk"]["width"] = 128;
    };
    auto const dense = [&](fs::path const& folder) { return widen(MakeProject(folder, 100.0), wideTrunks); };
    auto const convolution = [&](fs::path const& folder) {
        return widen(MakeProject(folder, 100.0), [&](Json& network) {
            wideTrunks(network);
            for (auto const& [section, head] : {std::pair<char const*, char const*>{"actor", "policy"}, {"critic", "value"}})
            {
                network[section]["nodes"]["lifted"] = Json{{"type", "dense"}, {"width", 12}, {"activation", "tanh"}};
                network[section]["nodes"]["scan"] = Json{{"type", "conv1d"}, {"channels", 2}, {"filters", 3},
                    {"kernel", 3}, {"padding", "circular"}, {"activation", "tanh"}};
                network[section]["edges"] = Json::array({Json::array({"target", "features.in1"}),
                    Json::array({"clock", "features.in2"}), Json::array({"features", "lifted"}),
                    Json::array({"lifted", "scan"}), Json::array({"scan", "trunk"}), Json::array({"trunk", head})});
            }
        });
    };
    auto const memory = [&](fs::path const& folder) { return widen(MakeMemoryProject(folder, 4), wideTrunks); };
    auto const team = [&](fs::path const& folder) {
        fs::path const project = widen(MakeTeamGraphProject(folder, 2), [](Json& network) {
            network["actor"]["nodes"]["trunk"] = Json{{"type", "mlp"}, {"layers", 2}, {"width", 128}, {"activation", "tanh"}};
            network["critic"]["nodes"]["trunk"] = Json{{"type", "mlp"}, {"layers", 2}, {"width", 128}, {"activation", "relu"}};
        });
        Json training = ReadJson(project / "training.json");
        training["ppo"]["rollout_steps"] = 128;
        training["ppo"]["minibatch"] = 96;
        WriteJson(project / "training.json", training);
        return project;
    };
    struct Case final
    {
        char const* name;
        std::function<fs::path(fs::path const&)> make;
    };
    for (Case const& item : {Case{"dense", dense}, Case{"convolution", convolution}, Case{"memory", memory},
             Case{"team", team}})
    {
        std::vector<fs::path> projects;
        bool trained = true;
        for (char const* threads : {"1", "2", "4"})
        {
            projects.push_back(item.make(root / (std::string("update-threads-") + item.name + "-" + threads)));
            Outcome const outcome = Run(std::string("train --updates 3 --fresh --threads ") + threads + " --project \""
                + projects.back().string() + "\"");
            trained = trained && outcome.code == 0 && Contains(outcome.output, "update 3/3");
            Check(outcome.code == 0, std::string(item.name) + " networks train on " + threads + " thread(s): "
                + outcome.output);
        }
        if (!trained) continue;
        Check(SameRun(projects[0], projects[1]) && SameRun(projects[0], projects[2]),
            std::string("the threads of the updates change no checkpoint byte, state or journal value: ") + item.name);
        Check(CheckpointBody(projects[0] / "checkpoints" / "latest.ppokit")
                == CheckpointBody(projects[2] / "checkpoints" / "latest.ppokit")
                && CheckpointBody(projects[0] / "checkpoints" / "policy.ppokit")
                    == CheckpointBody(projects[2] / "checkpoints" / "policy.ppokit"),
            std::string("the checkpoint payloads of 1 and 4 threads are the same bytes: ") + item.name);
    }
}

/**
 * @brief The threads of a campaign change nothing: the reports of `eval` are the same bytes on
 *        1, 2, 4 and "auto" threads, with observers and with a team; so are the journal and the
 *        BEST of a training that plays campaigns. A suite that needs one thread says why.
 */
void CampaignThreadsChangeNothing(fs::path const& root)
{
    auto const manySeeds = [](fs::path const& project, std::string const& name) {
        Json suite = ReadJson(project / "eval" / (name + ".json"));
        suite["seeds"]["count"] = 24;
        WriteJson(project / "eval" / (name + ".json"), suite);
    };
    auto const reach = [&](fs::path const& folder) {
        fs::path const project = MakeProject(folder, 100.0);
        WriteSuite(project, "line", ">= 0", 2);
        manySeeds(project, "line");
        return project;
    };
    auto const team = [&](fs::path const& folder) {
        fs::path const project = MakeTeamGraphProject(folder, 2);
        fs::create_directories(project / "eval");
        fs::copy_file(MakeTeamProject(folder.string() + "-suite", 3) / "eval" / "line.json", project / "eval" / "line.json");
        manySeeds(project, "line");
        return project;
    };
    struct Case final
    {
        char const* name;
        std::function<fs::path(fs::path const&)> make;
    };
    for (Case const& item : {Case{"reach", reach}, Case{"team", team}})
    {
        std::vector<fs::path> projects;
        for (char const* threads : {"1", "4"})
        {
            projects.push_back(item.make(root / (std::string("campaign-threads-") + item.name + "-" + threads)));
            Outcome const outcome = Run(std::string("train --updates 4 --fresh --threads ") + threads + " --project \""
                + projects.back().string() + "\"");
            Check(outcome.code == 0 && Contains(outcome.output, "evaluation 'line' at update 4"),
                std::string(item.name) + " plays its campaigns while training: " + outcome.output);
            if (outcome.code != 0) return;
        }
        Check(SameRun(projects[0], projects[1])
                && ReadJson(projects[0] / "checkpoints" / "best" / "line.json").at("report").at("episodes")
                    == ReadJson(projects[1] / "checkpoints" / "best" / "line.json").at("report").at("episodes"),
            std::string("the threads of the campaigns change neither the journal nor the BEST: ") + item.name);

        std::string expected;
        for (char const* threads : {"1", "2", "4", "40", "auto"})
        {
            Outcome const outcome = Run(std::string("eval --suite line --threads ") + threads + " --project \""
                + projects[0].string() + "\"");
            Check(outcome.code == 0 && !Contains(outcome.output, "One thread plays"),
                std::string(item.name) + " is evaluated on " + threads + " thread(s): " + outcome.output);
            std::string const report = ReadText(projects[0] / "checkpoints" / "evaluation_line.json");
            if (expected.empty()) expected = report;
            Check(!report.empty() && report == expected,
                std::string("the report is the same, byte for byte, on ") + threads + " thread(s): " + item.name);
        }
        Check(Json::parse(expected).at("episodes").size() == 48, "every seed is played");
    }

    // A library that does not declare parallel instances: the same report, and the reason.
    fs::path const project = root / "campaign-threads-reach-1";
    std::string const expected = ReadText(project / "checkpoints" / "evaluation_line.json");
    Json manifest = ReadJson(project / "project.json");
    manifest["libraries"]["environment"] = PPOKIT_REACH_SERIAL_ENVIRONMENT;
    WriteJson(project / "project.json", manifest);
    std::string const at = " --project \"" + project.string() + "\"";
    Outcome const alone = Run("eval --suite line --threads 4" + at);
    Check(alone.code == 0 && Contains(alone.output, "One thread plays the suite 'line': ")
            && Json::parse(ReadText(project / "checkpoints" / "evaluation_line.json")).at("episodes")
                == Json::parse(expected).at("episodes"),
        "a library without parallel instances is played by one thread, which says why: " + alone.output);
    Outcome const automatic = Run("eval --suite line" + at);
    Check(automatic.code == 0 && !Contains(automatic.output, "One thread plays"),
        "nothing is said when no thread count was asked: " + automatic.output);
}

} // namespace run_tests
