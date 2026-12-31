// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Work done on copies of a project: bench, sweep, tune, improve, imitation.
 */
#include "integration/ppokit_run/support.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/runtime/run_log.hpp"
#include "ppokit/runtime/writer_lock.hpp"

namespace run_tests {

/** @brief From a teacher to its copy, by the commands: recording, training, scores, and what must be left alone. */
void ImprovesACopy(fs::path const& root)
{
    fs::path const project = MakeProject(root / "improve", 100.0);
    std::string const at = " --project \"" + project.string() + "\"";
    Json const copying{{"schema", "ppokit.train/1"}, {"algorithm", "imitation"}, {"imitation", {{"gradient_steps", 20}, {"minibatch", 32}}}};
    WriteJson(project / "training.json", copying);
    WriteSuite(project, "validation", ">= 0", 2);
    std::string const before = ReadText(project / "training.json");
    fs::path const folder = project / "demonstrations";
    Check(Run("demonstrate --episodes 10" + at).code == 0 && Run("train --updates 2 --fresh" + at).code == 0, "a copy is made");

    // A choice that cannot train the project changes nothing.
    Outcome const refused = Run("improve --algorithm sac" + at);
    Check(refused.code == 1 && ReadText(project / "training.json") == before && !fs::exists(folder / "copy.ppokit")
            && !fs::exists(folder / "copy.training.json"),
        "SAC refuses this network, and the project is as it was: " + refused.output);
    WriteJson(root / "sac.json", Json{{"schema", "ppokit.train/1"}, {"algorithm", "sac"}});
    Outcome const other = Run("improve --settings \"" + (root / "sac.json").string() + "\"" + at);
    Check(other.code == 1 && Contains(other.output, "settings of \"sac\"") && ReadText(project / "training.json") == before,
        "nor do the settings of another algorithm: " + other.output);

    // Studio starts it with its control channel, as every command it runs.
    Outcome const watched = Run("improve --control 1/none" + at);
    Check(watched.code != 2 && !Contains(watched.output, "applies only to"), "the option of Studio is taken: " + watched.output);
    Check(ReadText(project / "training.json") == before, "a Studio that does not answer changes nothing");

    // What the recording counted, and what the training would pay.
    Json paid = ReadJson(project / "task.json").at("rewards");
    Json weights = Json::object();
    for (auto const& [name, channel] : paid.items()) weights[name] = 3.5;
    WriteJson(root / "weights.json", weights);
    std::string const weighted = " --reward-weights \"" + (root / "weights.json").string() + "\"";
    Check(Run("demonstrate --episodes 10 --name weighted" + weighted + at).code == 0, "a recording with other weights");
    Json const counted = ReadJson(folder / "weighted.json").at("reward_weights");
    for (auto const& [name, weight] : counted.items())
        Check(weight == 3.5, "which it says: " + name);
    fs::remove(folder / "weighted.csv");
    fs::remove(folder / "weighted.json");

    // The settings need not name the policy that improve is about to put in its place.
    WriteJson(root / "ppo.json", Json{{"schema", "ppokit.train/1"}, {"algorithm", "ppo"}, {"improve", {{"deviation", 0.3}}}});
    Outcome const given = Run("improve --settings \"" + (root / "ppo.json").string() + "\"" + weighted + at);
    Check(given.code == 0 && ReadJson(project / "training.json").at("improve").at("deviation") == 0.3
            && Contains(given.output, "--fresh --reward-weights"),
        "the settings of a file, and the command to go on with: " + given.output);
    WriteJson(project / "training.json", Json::parse(before));
    Check(ReadText(project / "training.json") == before, "the settings of the copy again");

    // Settings that Studio kept when the project left this algorithm for another one, before it turned to imitation.
    WriteJson(project / "training.ppo.json", Json{{"schema", "ppokit.train/1"}, {"algorithm", "ppo"}, {"ppo", {{"gamma", 0.8}}}});
    Outcome const recalled = Run("improve" + at);
    Check(recalled.code == 0 && Contains(recalled.output, "training.ppo.json")
            && ReadJson(project / "training.json").at("ppo").at("gamma") == 0.8,
        "the settings left in Studio are found again: " + recalled.output);
    Check(ReadText(project / "training.imitation.json") == before, "and those of the copy wait for Studio");

    // PPO keeps its settings in training.json too. A file that gives others was left behind when they were changed, or is
    // somebody's own: it is not taken, and it stays as it is.
    Json changed = copying;
    changed["ppo"] = {{"gamma", 0.7}};
    WriteJson(project / "training.json", changed);
    Json const left{{"schema", "ppokit.train/1"}, {"ppo", {{"gamma", 0.8}}}, {"random", "per_environment"}, {"probes", {{"every", 3}}}};
    WriteJson(project / "training.ppo.json", left);
    Outcome const aside = Run("improve" + at);
    Json const taken = ReadJson(project / "training.json");
    Check(aside.code == 0 && taken.at("ppo") == changed.at("ppo") && !taken.contains("random") && !taken.contains("probes")
            && ReadJson(project / "training.ppo.json") == left,
        "the settings of PPO that training.json gives are taken: " + taken.dump());
    Check(Contains(aside.output, "Its settings are those of training.json.\n")
            && Contains(aside.output, "To take those of training.ppo.json instead, give it with --settings FILE.\n"),
        "and the other file is named: " + aside.output);
    // Studio leaves both with the same settings: the file also has what the copy cannot say.
    changed["ppo"] = {{"seed", 5}, {"gamma", 0.8}};
    WriteJson(project / "training.json", changed);
    Json same = left;
    same["ppo"] = {{"gamma", 0.8}, {"seed", 5}};
    WriteJson(project / "training.ppo.json", same);
    Outcome const together = Run("improve" + at);
    Check(together.code == 0 && ReadJson(project / "training.json").value("random", "") == "per_environment"
            && Contains(together.output, "Its settings are those of training.ppo.json.\n") && !Contains(together.output, "instead"),
        "the generators of PPO come back with its settings: " + together.output);
    changed["optimizer"] = {{"adam", "rltools"}};
    WriteJson(project / "training.json", changed);
    Outcome const optimizer = Run("improve" + at);
    Check(optimizer.code == 0 && ReadJson(project / "training.json").value("optimizer", Json()) == changed.at("optimizer")
            && Contains(optimizer.output, "Its settings are those of training.json.\n"),
        "an optimizer changed since is not lost: " + optimizer.output);
    WriteText(project / "training.json", before);
    WriteText(project / "training.ppo.json", "{ damaged");
    Outcome const damaged = Run("improve" + at);
    Check(damaged.code == 1 && Contains(damaged.output, "training.ppo.json: this file of former settings is not valid JSON")
            && ReadText(project / "training.json") == before, "a damaged file is named: " + damaged.output);
    fs::remove(project / "training.ppo.json");

    // The settings of before the copy, when they are for this algorithm.
    WriteJson(folder / "former.training.json", Json{{"schema", "ppokit.train/1"}, {"ppo", {{"gamma", 0.9}}},
        {"improve", {{"policy", "elsewhere.ppokit"}, {"deviation", 0.1}, {"critic_updates", 2}}}});
    Outcome const prepared = Run("improve" + at);
    Json const written = ReadJson(project / "training.json");
    Check(prepared.code == 0 && Contains(prepared.output, "with PPO") && Contains(prepared.output, "--fresh"),
        "PPO goes on, as the network says: " + prepared.output);
    Check(written.at("algorithm") == "ppo" && written.at("improve") == Json{{"policy", "demonstrations/copy.ppokit"}, {"deviation", 0.1}, {"critic_updates", 2}}
            && written.at("ppo").at("gamma") == 0.9 && Contains(prepared.output, "former.training.json")
            && ReadText(folder / "copy.training.json") == before,
        "training.json starts from the copy, whose settings are kept: " + written.dump());
    Outcome const twice = Run("improve" + at);
    Check(twice.code == 1 && Contains(twice.output, "already goes on from a copy"), "once is enough: " + twice.output);

    Outcome const trained = Run("train --updates 2 --fresh" + at);
    Check(trained.code == 0 && Contains(trained.output, "The teacher plays the test first"),
        "the agent is trained, and compared with the teacher: " + trained.output);
    Check(Contains(ReadText(project / "checkpoints" / "metrics.jsonl"), "\"improve_critic_updates\":2"), "the journal says where it started");
    Check(Run("train --updates 1" + at).code == 0, "and resumes");

    // Back to the settings of the copy: the last training is not a copy, and must not take its place.
    std::string const kept = ReadText(folder / "copy.ppokit");
    fs::copy_file(folder / "copy.training.json", project / "training.json", fs::copy_options::overwrite_existing);
    Outcome const notACopy = Run("improve" + at);
    Check(notACopy.code == 1 && Contains(notACopy.output, "did not copy a teacher") && ReadText(folder / "copy.ppokit") == kept
            && ReadText(project / "training.json") == before,
        "an agent that is no copy is refused: " + notACopy.output);
    Check(Run("improve --policy demonstrations/copy.ppokit" + at).code == 0 && ReadText(folder / "copy.ppokit") == kept,
        "the copy that was kept is taken when it is named");
}

void CopiesATeacher(fs::path const& root)
{
    fs::path const project = MakeProject(root / "imitation", 100.0);
    std::string const at = " --project \"" + project.string() + "\"";
    WriteJson(project / "training.json", Json{{"schema", "ppokit.train/1"}, {"algorithm", "imitation"},
        {"imitation", {{"gradient_steps", 20}, {"minibatch", 32}}}});
    WriteSuite(project, "validation", ">= 0", 2);
    fs::path const folder = project / "demonstrations";
    fs::path const report = project / "checkpoints" / "teacher_validation.json";

    Outcome const nothing = Run("train --updates 1 --fresh" + at);
    Check(nothing.code == 1 && Contains(nothing.output, "no demonstration to learn from") && !fs::exists(project / "checkpoints" / "metrics.jsonl"),
        "nothing to copy is said before anything is written: " + nothing.output);
    Outcome const unrecorded = Run("demonstrations" + at);
    Check(unrecorded.code == 1 && Contains(unrecorded.output, "ppokit-run demonstrate --project \""),
        "the line to copy that records some is right for a folder with spaces: " + unrecorded.output);
    Outcome const recorded = Run("demonstrate --episodes 10" + at);
    Check(recorded.code == 0 && Contains(recorded.output, "Recorded 10 episodes"), "the teacher is recorded: " + recorded.output);
    Outcome const checked = Run("demonstrations" + at);
    Check(checked.code == 0 && Contains(checked.output, "10 episodes to learn from") && Contains(checked.output, "observation.target.dx  -")
            && Contains(checked.output, "action.move.vx  -1 to 1"),
        "the files are described, with the range of each column: " + checked.output);

    Outcome const trained = Run("train --updates 4 --fresh" + at);
    Check(trained.code == 0 && Contains(trained.output, "8 demonstrated episodes, 2 more kept aside")
            && Contains(trained.output, "on the episodes kept aside") && Contains(trained.output, "Teacher: "),
        "the copy is trained and compared with its teacher: " + trained.output);
    Check(fs::exists(report) && Contains(trained.output, "The teacher plays the test first"), "after the teacher played the same test");
    Outcome const resumed = Run("train --updates 2" + at);
    Check(resumed.code == 0 && !Contains(resumed.output, "The teacher plays the test first"), "whose score is kept by a resume");

    // A score of another game is not the one to reach.
    for (auto const& [key, value] : {std::pair<char const*, Json>{"scenario_sha256", "another scenario"},
             std::pair<char const*, Json>{"curriculum", Json{{"stage", 0}, {"name", "easy"}}}})
    {
        Json stale = ReadJson(report);
        stale[key] = value;
        WriteJson(report, stale);
        Outcome const replayed = Run("train --updates 1" + at);
        Check(replayed.code == 0 && Contains(replayed.output, "The teacher plays the test first"),
            std::string("unless it was that of another ") + key + ": " + replayed.output);
    }

    // A teacher that fails: the files are enough to learn from.
    WriteText(project / "fail-teacher.fixture", "");
    Outcome const ill = Run("train --updates 1 --fresh" + at);
    Check(ill.code == 0 && Contains(ill.output, "the teacher is ill") && !fs::exists(report) && !Contains(ill.output, "Teacher: "),
        "a teacher that fails stops nothing, and no score is shown for it: " + ill.output);
    fs::remove(project / "fail-teacher.fixture");

    // A teacher that answers what is no command replaces no good recording.
    std::string const recording = ReadText(folder / "teacher.csv");
    WriteText(project / "nan-teacher.fixture", "");
    Outcome const wrong = Run("demonstrate --episodes 2" + at);
    Check(wrong.code == 1 && Contains(wrong.output, "the teacher gives nan for action.move") && ReadText(folder / "teacher.csv") == recording,
        "an impossible answer is said, and the recording there was stays: " + wrong.output);
    Check(Run("eval --teacher" + at).code == 1, "nor is it scored");
    fs::remove(project / "nan-teacher.fixture");

    // Recorded before task.json changed: said, not refused.
    Json origin = ReadJson(folder / "teacher.json");
    std::string const contract = origin.at("task_hash");
    Check(!Contains(Run("demonstrations" + at).output, "recorded before task.json changed"), "nothing changed: nothing is said");
    origin["task_hash"] = "0000000000000000";
    WriteJson(folder / "teacher.json", origin);
    Check(Contains(Run("demonstrations" + at).output, "recorded before task.json changed"), "a recording of another task.json is told");
    origin["task_hash"] = contract;
    WriteJson(folder / "teacher.json", origin);

    // What the user wrote is never replaced.
    WriteText(folder / "expert.json", "{\"notes\": \"mine\"}");
    Outcome const kept = Run("demonstrate --episodes 1 --name expert" + at);
    Check(kept.code == 1 && ReadText(folder / "expert.json") == "{\"notes\": \"mine\"}" && !fs::exists(folder / "expert.csv"),
        "a file that is not a recording is refused, not replaced: " + kept.output);
    Outcome const again = Run("demonstrate --episodes 3" + at);
    Check(again.code == 0 && Contains(Run("demonstrations" + at).output, "3 episodes to learn from"), "a recording is: " + again.output);
    Check(Run("demonstrate --seed 101" + at).code != 0 && Run("demonstrate --seed 101000304" + at).code != 0,
        "nor may the copy be shown the episodes of a test");
    Check(Run("eval --teacher --environment-state x.json" + at).code != 0, "a teacher has no saved state");

    // One episode, without its number: nothing can be kept aside, and nothing pretends otherwise.
    std::string lines = ReadText(folder / "teacher.csv");
    std::string one;
    std::istringstream rows(lines);
    for (std::string row; std::getline(rows, row);)
        if (one.empty() || row.rfind("1,", 0) == 0) one += row.substr(row.find(',') + 1) + "\n";
    fs::remove(folder / "teacher.csv");
    fs::remove(folder / "teacher.json");
    WriteText(folder / "MINE.CSV", one);
    Outcome const alone = Run("train --updates 2 --fresh" + at);
    Check(alone.code == 0 && Contains(alone.output, "no column 'episode'") && Contains(alone.output, "Nothing is kept aside")
            && !Contains(alone.output, "on the episodes kept aside") && !Contains(ReadText(project / "checkpoints" / "metrics.jsonl"), "validation_loss"),
        "a single episode has no check, and it is said: " + alone.output);

    // A library without a teacher loads as ever, and learns from files.
    Json manifest = ReadJson(project / "project.json");
    manifest["libraries"]["environment"] = PPOKIT_REACH_SERIAL_ENVIRONMENT;
    WriteJson(project / "project.json", manifest);
    Outcome const none = Run("eval --teacher" + at);
    Check(none.code != 0 && Contains(none.output, "has no teacher"), "the missing teacher is said: " + none.output);
    Outcome const files = Run("train --updates 1 --fresh" + at);
    Check(files.code == 0 && !fs::exists(report) && !Contains(files.output, "Teacher: "), "and none is shown: " + files.output);
}

namespace {

/** @brief Every regular file under `folder`, with its size and last write time. */
std::map<std::string, std::pair<std::uintmax_t, fs::file_time_type>> FilesOf(fs::path const& folder)
{
    std::map<std::string, std::pair<std::uintmax_t, fs::file_time_type>> files;
    for (fs::directory_entry const& entry : fs::recursive_directory_iterator(folder))
    {
        if (entry.is_regular_file())
            files[entry.path().lexically_relative(folder).generic_string()] = {entry.file_size(), entry.last_write_time()};
    }
    return files;
}

/** @brief Whether `document` is a ppokit.bench/1 report with sane measures (no timing is asserted). */
bool SaneBenchReport(Json const& document, std::string const& learner, std::uint64_t updates, std::size_t agents)
{
    auto const positive = [](Json const& value) {
        return value.is_number() && std::isfinite(value.get<double>()) && value.get<double>() > 0.0;
    };
    auto const notNegative = [](Json const& value) {
        return value.is_number() && std::isfinite(value.get<double>()) && value.get<double>() >= 0.0;
    };
    auto const latency = [&](Json const& measured, std::size_t expectedAgents) {
        return measured.is_object() && measured.at("agents") == expectedAgents && positive(measured.at("median_us"))
            && positive(measured.at("mean_us")) && measured.at("p99_us").get<double>() >= measured.at("median_us").get<double>();
    };
    for (char const* key : {"schema", "task", "project", "learner", "seed", "updates", "environments", "agents",
             "threads", "collection", "update", "inference"})
    {
        if (!document.contains(key)) return false;
    }
    Json const& collection = document.at("collection");
    Json const& update = document.at("update");
    Json const& threads = document.at("threads");
    Json const& inference = document.at("inference");
    bool const split = notNegative(collection.at("decide_seconds")) && notNegative(collection.at("environment_seconds"))
        && notNegative(collection.at("record_seconds")) && positive(collection.at("seconds"));
    return document.at("schema") == "ppokit.bench/1" && document.at("learner") == learner
        && document.at("updates") == updates && document.at("agents") == agents
        && positive(document.at("environments")) && positive(threads.at("collection"))
        && positive(threads.at("update")) && positive(threads.at("processors"))
        && (threads.at("requested") == "auto" || positive(threads.at("requested")))
        && positive(collection.at("steps")) && positive(collection.at("steps_per_second")) && split
        && positive(update.at("rows")) && positive(update.at("seconds")) && positive(update.at("rows_per_second"))
        && update.at("minimum_seconds").get<double>() <= update.at("seconds").get<double>()
        && update.at("seconds").get<double>() <= update.at("maximum_seconds").get<double>()
        && inference.at("calls").get<std::uint64_t>() > 0 && latency(inference.at("single"), 1)
        && (agents == 1 ? inference.at("team").is_null() : latency(inference.at("team"), agents));
}

} // namespace

/**
 * @brief bench measures a project (PPO: the reach scaffold; MAPPO: the team fixture) and
 *        leaves it as it was: a table, and the ppokit.bench/1 report asked with --json.
 */
void Bench(fs::path const& root)
{
    fs::path const reach = MakeProject(root / "bench-reach", 100.0);
    Outcome const trained = Run("train --updates 1 --fresh --project \"" + reach.string() + "\"");
    Check(trained.code == 0, "the project to bench trains: " + trained.output);
    auto const before = FilesOf(reach);
    fs::path const report = root / "bench-reports" / "reach.json";
    Outcome const measured = Run("bench --updates 2 --threads 1 --json \"" + report.string() + "\" --project \""
        + reach.string() + "\"");
    Check(measured.code == 0 && Contains(measured.output, "environment steps/s") && Contains(measured.output, "decide")
            && Contains(measured.output, "s/update") && Contains(measured.output, "inference")
            && Contains(measured.output, "nothing is written into the project"),
        "bench prints the table of a project: " + measured.output);
    Check(FilesOf(reach) == before, "bench leaves the project, its checkpoints and its journal untouched");
#ifndef _WIN32
    // A build tree and hidden folders are not copied: here they could not even be (a dangling link).
    for (char const* folder : {"build", ".git"})
    {
        fs::create_directories(reach / folder);
        fs::create_symlink("/nonexistent/ppokit-bench-target", reach / folder / "dangling");
    }
    Outcome const withBuildTree = Run("bench --updates 1 --threads 1 --project \"" + reach.string() + "\"");
    Check(withBuildTree.code == 0, "bench copies neither the build tree nor hidden folders: " + withBuildTree.output);
    for (char const* folder : {"build", ".git"}) fs::remove_all(reach / folder);
#endif
    Check(fs::exists(report) && SaneBenchReport(ReadJson(report), "ppo", 2, 1),
        "bench writes a ppokit.bench/1 report of a PPO project");
    if (fs::exists(report))
        Check(ReadJson(report).at("threads").at("requested") == 1 && ReadJson(report).at("collection").at("steps") == 512,
            "the report names the threads asked and the steps of a rollout");

    fs::path const team = MakeTeamGraphProject(root / "bench-team", 2);
    fs::path const teamReport = root / "bench-reports" / "team.json";
    Outcome const teamMeasured =
        Run("bench --updates 3 --json \"" + teamReport.string() + "\" --project \"" + team.string() + "\"");
    Check(teamMeasured.code == 0 && Contains(teamMeasured.output, "3 agents: median")
            && !fs::exists(team / "checkpoints"),
        "bench measures a team project without writing into it: " + teamMeasured.output);
    Check(fs::exists(teamReport) && SaneBenchReport(ReadJson(teamReport), "mappo", 3, 3),
        "bench writes a ppokit.bench/1 report of a MAPPO project");

    Check(Run("bench --updates 0 --project \"" + reach.string() + "\"").code == 2, "bench needs at least one update");
    Check(Run("train --json x.json --updates 1 --project \"" + reach.string() + "\"").code == 2,
        "--json is a bench option");
    Check(Run("bench --fresh --project \"" + reach.string() + "\"").code == 2, "bench takes no training mode");
}

namespace {

/** @brief ppokit-run sweep trains generated copies, ranks them on a suite; ppokit-run rewards reads a journal. */
/** @brief The SHA-256 of the policy a sweep run trained. */
std::string SweptPolicy(fs::path const& output, std::string const& run)
{
    return ppokit::artifacts::Sha256OfFile(output / run / "project" / "checkpoints" / "policy.ppokit");
}

/**
 * @brief A sweep's weight variants train with their weights (the library's compiled weights
 *        are replaced), and a sweep ranks by a metric of the task (an aggregate of the suite).
 */
void SweepWeightsAndTaskMetrics(fs::path const& root, fs::path const& project)
{
    fs::path const spec = root / "weights.json";
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 2}, {"seeds", {1}}, {"suite", "smoke"},
                        {"rank_by", "reached.rate"},
                        {"weights", Json::array({{{"name", "base"}}, {{"name", "no-progress"},
                                                     {"rewards", {{"Progress", 0.0}}}}})}});
    Outcome const sweep = Run("sweep --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    fs::path const output = root / "weights.sweep";
    Check(sweep.code == 0 && Contains(sweep.output, "Ranked by reached.rate (higher is better"),
        "sweep: a weights variant and a task metric: " + sweep.output);
    if (sweep.code != 0) return;
    Check(SweptPolicy(output, "base__base__seed1") != SweptPolicy(output, "base__no-progress__seed1"),
        "sweep: a weights variant trains another policy");
    auto const log = ppokit::runtime::LoadRunLog(output / "base__no-progress__seed1" / "project" / "checkpoints"
        / "metrics.jsonl");
    Check(!log.header.channels.empty() && log.header.channels.front().name == "Progress"
            && log.header.channels.front().weight == 0.0,
        "sweep: the run of a weights variant journals its weights");
    bool evaluated = true;
    Json const ranked = ReadJson(output / "summary.json");
    for (Json const& configuration : ranked.at("configurations"))
        evaluated = evaluated && configuration.at("evaluated") == 1 && configuration.at("failed") == 0;
    Check(evaluated, "sweep: a metric of the task ranks every run: " + ranked.dump());

    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1}}, {"suite", "smoke"},
                        {"rank_by", "no.such"}, {"output", "unknown.sweep"}});
    Outcome const unknown = Run("sweep --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    Check(unknown.code == 1 && Contains(unknown.output, "'no.such' is not a metric") && !fs::exists(root / "unknown.sweep"),
        "sweep: an unknown rank_by is refused before anything runs: " + unknown.output);
    fs::path const trained = output / "base__base__seed1" / "project";
    Outcome const resumed = Run("train --reward-weights \"" + (output / "base__no-progress__seed1" / "reward_weights.json").string()
        + "\" --project \"" + trained.string() + "\" --resume --updates 1");
    ppokit::runtime::RunLog const continued = ppokit::runtime::LoadRunLog(trained / "checkpoints" / "metrics.jsonl");
    Check(resumed.code == 0 && !continued.weightChanges.empty() && continued.weightChanges.back().weights.at(0) == 0.0
            && continued.weightChanges.back().fromUpdate == continued.updates.back().update,
        "train: --reward-weights changes the weights of a resumed run, and its journal says from which update: " + resumed.output);
    Outcome const kept = Run("train --project \"" + trained.string() + "\" --resume --updates 1");
    ppokit::runtime::RunLog const after = ppokit::runtime::LoadRunLog(trained / "checkpoints" / "metrics.jsonl");
    Check(kept.code == 0 && after.weightChanges.size() == continued.weightChanges.size(),
        "train: the next resume keeps them, with nothing new to record: " + kept.output);
    // Nothing left to train: the weights are in the checkpoint all the same, for the run after.
    fs::path const changed = root / "changed_weights.json";
    std::string const channel = after.header.channels.at(0).name;
    WriteJson(changed, Json{{channel, 3.0}});
    std::string const last = std::to_string(after.updates.back().update);
    Outcome const idle = Run("train --project \"" + trained.string() + "\" --resume --until-update " + last
        + " --reward-weights \"" + changed.string() + "\"");
    Json const published = ReadJson(trained / "checkpoints" / "generation.json");
    Check(idle.code == 0 && published.at("reward_weights").at(0) == 3.0 && published.at("update") == after.updates.back().update,
        "train: the weights are saved before the first update: " + idle.output + published.dump());
}

/**
 * @brief The mean return changes its unit with the reward weights: it ranks no set of weights
 *        against another, neither first nor to settle a tie; settings are compared as before.
 */
void SweepsOfWeightsIgnoreTheMeanReturn(fs::path const& root)
{
    fs::path const project = MakeProject(root / "units-source", 100.0);
    WriteSuite(project, "smoke", ">= 0", 2, {}, false);
    fs::path const spec = root / "units.json";
    fs::path const output = root / "units.sweep";
    std::string const sweep = "sweep --resume --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"";
    Json const weights = Json::array({{{"name", "one"}}, {{"name", "three"}, {"rewards", {{"Progress", 3.0}}}}});
    Json const document{{"schema", "ppokit.sweep/1"}, {"updates", 4}, {"seeds", {1}}, {"suite", "smoke"}, {"weights", weights}};
    auto const refuses = [&](Json const& rankBy, std::string const& what) {
        Json asked = document;
        if (rankBy.is_string()) asked["rank_by"] = rankBy;
        WriteJson(spec, asked);
        Outcome const refused = Run(sweep);
        Check(refused.code == 1 && Contains(refused.output, "its unit changes with the weights") && Contains(refused.output, "of the task")
                && !fs::exists(output),
            "sweep: refused before anything runs, " + what + ": " + refused.output);
    };
    refuses("mean_return", "sets of weights ranked by the mean return");
    Json suite = ReadJson(project / "eval" / "smoke.json");
    suite.erase("gates");
    WriteJson(project / "eval" / "smoke.json", suite);
    refuses(nullptr, "a suite without a goal leaves the mean return only");
    suite["gates"] = {{"mean_return", ">= 0"}};
    WriteJson(project / "eval" / "smoke.json", suite);
    refuses("first_pass_update", "a suite that passes on the mean return");

    // Results written by hand: the same score, and the second one is paid more.
    auto const first = [&](char const* const varied) {
        Json asked = document;
        asked["rank_by"] = "reached.rate";
        asked.erase("weights");
        asked[varied] = weights;
        if (std::string(varied) == "settings") asked[varied][1].erase("rewards");
        WriteJson(spec, asked);
        for (std::string const name : {"one", "three"})
        {
            fs::path const run = output / (std::string(varied) == "weights" ? "base__" + name + "__seed1" : name + "__base__seed1");
            fs::create_directories(run);
            WriteJson(run / "result.json", Json{{"updates", 4}, {"metrics", {{"mean_return", name == "one" ? 1.0 : 3.0}}},
                {"aggregates", {{"reached.rate", 0.5}}}});
        }
        return Run(sweep);
    };
    Outcome const paid = first("weights");
    Json const best = ReadJson(output / "summary.json").at("configurations").at(0);
    Check(paid.code == 0 && best.at("weights") == "one" && best.at("mean_return") == 1.0 && !Contains(paid.output, "higher mean return"),
        "sweep: larger weights win no tie: " + paid.output);
    Outcome const set = first("settings");
    Check(set.code == 0 && ReadJson(output / "summary.json").at("configurations").at(0).at("settings") == "three"
            && Contains(set.output, "ties: higher mean return"),
        "sweep: the mean return still settles the ties of settings: " + set.output);
}

/**
 * @brief PS03: a sweep ranks by `rank_by` in the direction the suite gives that metric: its
 *        gate "<=" makes lower better even though the BEST ranks another metric (tune ranks
 *        through the same function).
 */
void SweepRanksInTheSuiteDirection(fs::path const& root, fs::path const& project)
{
    fs::path const suite = project / "eval" / "smoke.json";
    Json const original = ReadJson(suite);
    Json gated = original;
    gated["gates"]["truncation_rate"] = "<= 1";
    gated["best"] = Json::array({{{"metric", "reached.rate"}, {"prefer", "higher"}}});
    WriteJson(suite, gated);
    fs::path const spec = root / "direction.json";
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1}}, {"suite", "smoke"},
                        {"rank_by", "truncation_rate"}, {"output", "direction.sweep"}});
    Outcome const sweep = Run("sweep --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    WriteJson(suite, original);
    Check(sweep.code == 0 && Contains(sweep.output, "Ranked by truncation_rate (lower is better"),
        "sweep: a gate '<=' on rank_by makes lower better, whatever the BEST ranks: " + sweep.output);
    if (sweep.code != 0) return;
    Check(ReadJson(root / "direction.sweep" / "summary.json").at("prefer") == "lower",
        "sweep: the summary records the direction of the gate");
}

/** @brief "reference": every other configuration is compared with it over the same training seeds. */
void SweepComparesWithAReference(fs::path const& root, fs::path const& project)
{
    fs::path const spec = root / "reference.json";
    Json const settings = Json::array({{{"name", "fast"}, {"ppo", {{"actor_learning_rate", 0.001}}}}, {{"name", "base"}}});
    Json document{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1, 2}}, {"suite", "smoke"},
        {"rank_by", "mean_return"}, {"settings", settings}, {"reference", {{"settings", "base"}}}};
    auto const sweep = [&](Json const& content, std::string const& options = {}) {
        WriteJson(spec, content);
        return Run("sweep " + options + "--project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    };
    fs::path const output = root / "reference.sweep";
    std::vector<std::pair<char const*, Json>> const refused = {{"reference", "base"}, {"reference", {{"settings", "slow"}}},
        {"reference", Json::object()}, {"reference", {{"settings", "base"}, {"seed", 1}}}, {"seeds", {1, 1}},
        {"settings", Json::array({{{"name", "base"}}})}};
    for (auto const& [key, value] : refused)
    {
        Json wrong = document;
        wrong[key] = value;
        Outcome const outcome = sweep(wrong);
        Check(outcome.code == 1 && Contains(outcome.output, "\"reference\"") && !fs::exists(output),
            "sweep: refused before anything runs, " + std::string(key) + " " + value.dump() + ": " + outcome.output);
    }

    Outcome const compared = sweep(document, "--parallel 2 ");
    Check(compared.code == 0 && Contains(compared.output, "Against base / base")
            && Contains(compared.output, "fast / base: no difference shown")
            && Contains(compared.output, "2 seeds cannot show a difference: list at least 6."),
        "sweep: the reference and what two seeds are worth: " + compared.output);
    if (compared.code != 0) return;
    Json const row = ReadJson(output / "summary.json").at("reference").at("comparisons").at(0);
    double difference = 0.0;
    for (char const* const seed : {"1", "2"})
    {
        difference += 0.5 * (ReadJson(output / ("fast__base__seed" + std::string(seed)) / "result.json").at("metrics").at("mean_return").get<double>()
            - ReadJson(output / ("base__base__seed" + std::string(seed)) / "result.json").at("metrics").at("mean_return").get<double>());
    }
    Check(row.at("settings") == "fast" && std::abs(row.at("median_difference").get<double>() - difference) < 1e-9,
        "sweep: the difference is fast - base over the same seeds: " + row.dump());

    // Results written by hand: the verdict follows the seeds, a run without score counts as failed.
    document["seeds"] = {1, 2, 3, 4, 5, 6};
    for (int seed = 1; seed <= 6; ++seed)
    {
        for (std::string const name : {"fast", "base"})
        {
            fs::path const folder = output / (name + "__base__seed" + std::to_string(seed));
            fs::create_directories(folder);
            Json result{{"updates", 1}, {"metrics", {{"mean_return", seed + (name == "fast" ? 0.5 * seed : 0.0)}}}};
            if (name == "base" && seed == 6) result.erase("metrics");
            WriteJson(folder / "result.json", result);
        }
    }
    Outcome const better = sweep(document, "--resume ");
    Check(better.code == 0 && Contains(better.output, "fast / base: better (better on 6, worse on 0, equal on 0; median difference 1.5; p 0.0312)")
            && !Contains(better.output, "cannot show") && Contains(better.output, "do not record what they were asked"),
        "sweep: six agreeing seeds conclude: " + better.output);
    // A run that did not try its settings as planned is no evidence: killed, refused at its start,
    // stopped before the budget, or with an evaluation that failed.
    fs::path const base6 = output / "base__base__seed6" / "result.json";
    for (Json const& untried : {Json{{"train_exit", 137}, {"transitions", 64}}, Json{{"train_exit", 1}},
             Json{{"train_exit", 0}, {"updates", 0}, {"transitions", 0}}, Json{{"updates", 1}, {"eval_exit", 1}}})
    {
        WriteJson(base6, untried);
        Outcome const none = sweep(document, "--resume ");
        Check(none.code == 0 && Contains(none.output, "fast / base: not compared, 1 of its runs"),
            "sweep: no verdict on a run that was not carried out: " + none.output);
    }
    WriteJson(base6, Json{{"train_exit", 1}, {"transitions", 0}});
    Check(Contains(sweep(document, "--resume ").output, "fast / base: better (better on 6"),
        "sweep: a training that diverged, at its first update too, counts against its settings");
    // The finished runs keep what they were asked: another budget is not comparable.
    fs::remove(base6);
    Outcome const recorded = sweep(document, "--resume ");
    Json changed = document;
    changed["updates"] = 2;
    Outcome const budget = sweep(changed, "--resume ");
    Check(recorded.code == 0 && budget.code == 1 && Contains(budget.output, "base__base__seed6 was run with other"),
        "sweep: a finished run of another budget is refused: " + budget.output);
    document.erase("reference");
    Outcome const plain = sweep(document, "--resume ");
    Check(plain.code == 0 && !Contains(plain.output, "Against") && !ReadJson(output / "summary.json").contains("reference"),
        "sweep: without a reference, the summary is the ranking alone: " + plain.output);
}

/** @brief "rank_by": "first_pass_update": the update of the first pass during training, the budget plus one without. */
void SweepRanksByLearningSpeed(fs::path const& root, fs::path const& project)
{
    fs::path const spec = root / "speed.json";
    Json document{{"schema", "ppokit.sweep/1"}, {"updates", 4}, {"seeds", {1, 2}}, {"suite", "easy"},
        {"rank_by", "first_pass_update"}, {"output", "easy.sweep"}};
    auto const sweep = [&](std::string const& options = {}) {
        WriteJson(spec, document);
        return Run("sweep " + options + "--project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    };
    WriteSuite(project, "easy", ">= 0", 2, {}, false);
    WriteSuite(project, "impossible", "<= -1", 2, {}, false);
    Outcome const easy = sweep();
    Check(easy.code == 0 && Contains(easy.output, "Ranked by first_pass_update (lower is better")
            && !Contains(easy.output, "never passed"),
        "sweep: ranks by learning speed: " + easy.output);
    if (easy.code != 0) return;
    Json const result = ReadJson(root / "easy.sweep" / "base__base__seed1" / "result.json");
    Check(result.at("first_pass_update") == 2, "sweep: passed at the first evaluation, update 2: " + result.dump());

    document["suite"] = "impossible";
    document["output"] = "impossible.sweep";
    Outcome const never = sweep();
    Json const row = ReadJson(root / "impossible.sweep" / "summary.json").at("configurations").at(0);
    Check(never.code == 0 && Contains(never.output, "2 runs never passed within 4 updates: counted as 5")
            && row.at("never_passed") == 2 && row.at("mean") == 5.0 && row.at("failed") == 0,
        "sweep: a run that never passes has a score, the worst: " + never.output);
    // Runs made for their final score did not evaluate during training: they cannot tell the speed.
    document["rank_by"] = "mean_return";
    document["output"] = "final.sweep";
    Outcome const final = sweep();
    Check(final.code == 0, "sweep: the same suite ranks final scores: " + final.output);
    document["rank_by"] = "first_pass_update";
    Outcome const other = sweep("--resume ");
    Check(other.code == 1 && Contains(other.output, "was run with other"), "sweep: runs of another question are refused: " + other.output);

    // Faster on 7 seeds, never there on the 8th: a loss of unknown size, not of one update.
    document["output"] = "censored.sweep";
    document["suite"] = "easy";
    document["rank_by"] = "first_pass_update";
    document["seeds"] = {1, 2, 3, 4, 5, 6, 7, 8};
    document["updates"] = 200;
    document["settings"] = Json::array({{{"name", "base"}}, {{"name", "fast"}, {"ppo", {{"actor_learning_rate", 0.001}}}}});
    document["reference"] = {{"settings", "base"}};
    auto const write = [&](int seed, bool fast, int passed) {
        fs::path const folder = root / "censored.sweep" / ((fast ? "fast" : "base") + ("__base__seed" + std::to_string(seed)));
        fs::create_directories(folder);
        WriteJson(folder / "result.json", Json{{"request", {{"updates", 200}, {"suite", "easy"},
            {"ppo", fast ? Json{{"actor_learning_rate", 0.001}} : Json::object()}, {"rewards", Json::object()},
            {"evaluates_during_training", true}}}, {"train_exit", 0}, {"eval_exit", 0}, {"updates", 200}, {"transitions", 1},
            {"metrics", {{"mean_return", 0.0}}}, {"first_pass_update", passed}});
    };
    for (int seed = 1; seed <= 8; ++seed)
    {
        write(seed, false, 200);
        write(seed, true, seed == 8 ? 201 : 200 - 10 * seed);
    }
    Outcome const censored = sweep("--resume ");
    Check(censored.code == 0 && Contains(censored.output, "fast / base: no difference shown (better on 7, worse on 1")
            && Contains(censored.output, "p 0.195") && Contains(censored.output, "a run that never passed"),
        "sweep: a run that never passed is the largest loss: " + censored.output);
    for (char const* const key : {"settings", "reference"}) document.erase(key);
    document["seeds"] = {1, 2};
    document["updates"] = 4;

    // Results of an older version do not say when the suite passed, and must not count as failures.
    fs::path const old = root / "easy.sweep" / "base__base__seed1" / "result.json";
    Json stripped = ReadJson(old);
    stripped.erase("request");
    WriteJson(old, stripped);
    document["suite"] = "easy";
    document["output"] = "easy.sweep";
    Outcome const older = sweep("--resume ");
    Check(older.code == 1 && Contains(older.output, "older version"), "sweep: older results cannot be timed: " + older.output);
    document["updates"] = 1;
    document["output"] = "short.sweep";
    Outcome const brief = sweep();
    Check(brief.code == 1 && Contains(brief.output, "runs every 2 updates"), "sweep: a budget below the rhythm: " + brief.output);
    document["updates"] = 4;

    // The snapshot of a sweep keeps the suite it started with: repairing the project is not enough.
    Json manual = ReadJson(project / "eval" / "easy.json");
    manual.erase("during_training");
    WriteJson(project / "eval" / "easy.json", manual);
    document["suite"] = "easy";
    document["rank_by"] = "first_pass_update";
    document["output"] = "manual.sweep";
    Outcome const refused = sweep();
    Check(refused.code == 1 && Contains(refused.output, "during_training") && !fs::exists(root / "manual.sweep"),
        "sweep: a suite that never runs during training is refused with the line to add: " + refused.output);
    document["rank_by"] = "mean_return";
    document["output"] = "kept.sweep";
    Outcome const scored = sweep();
    WriteSuite(project, "easy", ">= 0", 2, {}, false);
    for (int seed = 1; seed <= 2; ++seed)
        fs::remove(root / "kept.sweep" / ("base__base__seed" + std::to_string(seed)) / "result.json");
    document["rank_by"] = "first_pass_update";
    Outcome const kept = sweep("--resume ");
    Check(scored.code == 0 && kept.code == 1 && Contains(kept.output, "keeps the copy it started from"),
        "sweep: the suite of the snapshot decides: " + kept.output);
    fs::remove(project / "eval" / "easy.json");
    fs::remove(project / "eval" / "impossible.json");
}

/** @brief A spec with a key nobody reads, or two runs in one folder, is refused before anything is written. */
void SweepSpecsAreChecked(fs::path const& root, fs::path const& project)
{
    fs::path const spec = root / "checked.json";
    Json const document{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1}}, {"suite", "smoke"}};
    auto const entry = [](char const* name) { return Json{{"name", name}}; };
    std::vector<std::pair<Json, std::string>> const refused{
        {{{"settings", {{{"name", "lr"}, {"pppo", {{"actor_learning_rate", 0.1}}}}}}}, "unknown key 'pppo'"},
        {{{"weights", {{{"name", "w"}, {"reward", {{"progress", 2.0}}}}}}}, "unknown key 'reward'"},
        {{{"settings", {{{"name", "lr"}, {"rewards", Json::object()}}}}}, "unknown key 'rewards'"},
        {{{"settings", {{{"name", "lr"}, {"ppo", {{"actor_learning_rat", 0.1}}}}}}},
            "\"settings\".lr: ppo.actor_learning_rat: unknown PPO parameter (did you mean 'actor_learning_rate'?)"},
        {{{"settings", {{{"name", "lr"}, {"ppo", {{"minibatch", 0}}}}}}}, "\"settings\".lr: ppo.minibatch"},
        {{{"settings", {{{"name", "lr"}, {"ppo", {{"seed", 7}}}}}}}, "\"settings\".lr.ppo has a \"seed\": list it in \"seeds\""},
        {{{"weights", {{{"name", "w"}, {"rewards", {{"Progres", 2.0}}}}}}}, "'Progres' is not a reward channel"},
        {{{"weights", {{{"name", "w"}, {"rewards", {{"Progress", "2"}}}}}}}, "its weight is not a number"},
        {{{"seeds", {1, 2, 1}}}, "\"seeds\" lists 1 twice"},
        {{{"schema", 1}}, "checked.json: expected \"schema\": \"ppokit.sweep/1\""},
        {{{"output", 3}}, "checked.json: \"output\" is a text"},
        {{{"rank_by", {"mean_return"}}}, "checked.json: \"rank_by\" is a text"},
        {{{"settings", Json::array({entry("a"), entry("a__b")})}, {"weights", Json::array({entry("b__c"), entry("c")})}},
            "a / b__c and a__b / c would share the folder a__b__c__seed1"}};
    for (auto const& [change, reason] : refused)
    {
        Json wrong = document;
        wrong.update(change);
        WriteJson(spec, wrong);
        Outcome const outcome = Run("sweep --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
        Check(outcome.code == 1 && Contains(outcome.output, reason) && !fs::exists(root / "checked.sweep"),
            "sweep: refused before anything runs, " + change.dump() + ": " + outcome.output);
        fs::remove_all(root / "checked.sweep");
    }
}

/**
 * @brief --resume publishes only results that answer the spec as it is now, says when a result
 *        cannot tell, and names what changed in the project since its copy was made.
 */
void SweepResumeAnswersTheSpec(fs::path const& root, fs::path const& source)
{
    fs::path const project = root / "resumed-source";
    fs::copy(source, project, fs::copy_options::recursive);
    fs::path const spec = root / "resumed.json";
    fs::path const output = root / "resumed.sweep";
    auto const settings = [](Json const& ppo) { return Json::array({{{"name", "base"}}, {{"name", "lr"}, {"ppo", ppo}}}); };
    Json const document{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1}}, {"suite", "smoke"},
        {"rank_by", "mean_return"}, {"settings", settings({{"actor_learning_rate", 0.001}, {"epochs", 2}})}};
    auto const sweep = [&](Json const& content, fs::path const& of, std::string const& options = "--resume ") {
        WriteJson(spec, content);
        return Run("sweep " + options + "--project \"" + of.string() + "\" --spec \"" + spec.string() + "\"");
    };
    Outcome const first = sweep(document, project, "");
    Check(first.code == 0, "sweep: the runs to resume: " + first.output);
    if (first.code != 0) return;
    std::string const summary = ReadText(output / "summary.json");

    std::vector<Json> const changes{{{"settings", settings({{"actor_learning_rate", 0.1}, {"epochs", 2}})}}, {{"updates", 2}},
        {{"settings", Json::array({{{"name", "base"}, {"ppo", {{"epochs", 3}}}}})}}};
    for (Json const& change : changes)
    {
        Json edited = document;
        edited.update(change);
        Outcome const outcome = sweep(edited, project);
        Check(outcome.code == 1 && Contains(outcome.output, "was run with other") && !Contains(outcome.output, "time limit")
                && ReadText(output / "summary.json") == summary,
            "sweep: finished runs of another request are not published, " + change.dump() + ": " + outcome.output);
    }
    Json reordered = document;
    reordered["settings"] = settings({{"epochs", 2}, {"actor_learning_rate", 0.001}});
    Outcome const same = sweep(reordered, project);
    Check(same.code == 0 && Contains(same.output, "0 to run") && !Contains(same.output, "do not record")
            && !Contains(same.output, "project changed") && ReadText(output / "summary.json") == summary,
        "sweep: the same request resumes, whatever the order of its keys: " + same.output);

    // An older version did not record the request: its results are used, and the output says so.
    fs::path const old = output / "lr__base__seed1" / "result.json";
    Json const recorded = ReadJson(old);
    Json stripped = recorded;
    stripped.erase("request");
    WriteJson(old, stripped);
    Json longer = document;
    longer["updates"] = 2;
    fs::rename(output / "base__base__seed1" / "result.json", root / "resumed-kept.json");
    Outcome const older = sweep(longer, project);
    Check(older.code == 0 && Contains(older.output, "1 finished run does not record what they were asked")
            && Contains(older.output, "or fewer updates asked by an older version"),
        "sweep: a result without its request is used and announced: " + older.output);
    WriteJson(old, recorded);
    fs::remove(output / "base__base__seed1" / "result.json");
    fs::rename(root / "resumed-kept.json", output / "base__base__seed1" / "result.json");

    // The runs keep the copy of the project they started from.
    Json training = ReadJson(project / "training.json");
    training["ppo"]["epochs"] = 7;
    WriteJson(project / "training.json", training);
    Outcome const edited = sweep(document, project);
    Check(edited.code == 0 && Contains(edited.output, "The project changed since this sweep started (training.json)"),
        "sweep: an edit of the project since the sweep started is named: " + edited.output);
    Json description = ReadJson(project / "project.json");
    description["name"] = "another_project";
    WriteJson(project / "project.json", description);
    Outcome const other = sweep(document, project);
    Check(other.code == 1 && Contains(other.output, "not of 'another_project'"),
        "sweep: the runs of another project are not published: " + other.output);
}

/** @brief A sweep whose trainings all fail ranks nothing: exit 1; one that evaluated some runs keeps exit 0. */
void SweepWithoutAnyScoreFails(fs::path const& root)
{
    fs::path const project = MakeProject(root / "failing-source", 100.0);
    WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
    // The environment of the training seed 1 fails at its first step.
    WriteText(project / "fail-seeds.fixture", "2 1");
    fs::path const spec = root / "failing.json";
    Json document{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1}}, {"suite", "smoke"}};
    WriteJson(spec, document);
    std::string const line = " --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"";
    Outcome const none = Run("sweep" + line);
    Check(none.code == 1 && Contains(none.output, "no run was evaluated") && fs::exists(root / "failing.sweep" / "summary.json"),
        "sweep: exit 1 when nothing was evaluated: " + none.output);
    document["seeds"] = {1, 2};
    WriteJson(spec, document);
    Outcome const some = Run("sweep --resume" + line);
    Check(some.code == 0 && Contains(some.output, "1 to run") && !Contains(some.output, "no run was evaluated"),
        "sweep: one evaluated run is a ranking: " + some.output);
}

/**
 * @brief A run whose training or evaluation the system ends (as a kill for lack of memory would)
 *        is no result of its settings: it is said failed, keeps no result, and --resume plays it
 *        again.
 */
void SweepPlaysKilledRunsAgain(fs::path const& root)
{
    // The environments of the training of seed 2, then those of the first seed of the suite.
    for (auto const& [program, killed] : {std::pair<std::string, int>{"training", 3}, {"evaluation", 101}})
    {
        fs::path const project = MakeProject(root / ("killed-" + program), 100.0);
        WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
        Json suite = ReadJson(project / "eval" / "smoke.json");
        suite.erase("during_training");
        WriteJson(project / "eval" / "smoke.json", suite);
        WriteText(project / "kill-seed.fixture", std::to_string(killed));
        fs::path const spec = root / ("killed-" + program + ".json");
        WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1, 2}}, {"suite", "smoke"}, {"rank_by", "mean_return"}});
        std::string const sweep = "sweep --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"";
        Outcome const ended = Run(sweep);
        fs::path const output = root / ("killed-" + program + ".sweep");
        Check(ended.code == 1 && Contains(ended.output, "  failed base__base__seed2: its " + program + " was ended by the system")
                && !fs::exists(output / "base__base__seed2" / "result.json"),
            "sweep: a run whose " + program + " was killed has no result: " + ended.output);
        fs::remove(output / "base" / "kill-seed.fixture");
        Outcome const resumed = Run(sweep + " --resume");
        Json const row = ReadJson(output / "summary.json").at("configurations").at(0);
        Check(resumed.code == 0 && Contains(resumed.output, program == "training" ? "1 to run" : "2 to run")
                && row.at("evaluated") == 2 && row.at("failed") == 0,
            "sweep: --resume plays it again: " + resumed.output);
    }
}

/** @brief Two files of eval/ that name their suite alike are refused by name: their reports would be one file. */
void SuitesHaveTheirOwnNames(fs::path const& root, fs::path const& source)
{
    fs::path const project = root / "same-suites";
    fs::copy(source, project, fs::copy_options::recursive);
    fs::copy_file(project / "eval" / "smoke.json", project / "eval" / "strict.json");
    fs::path const spec = root / "same-suites.json";
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1}}, {"suite", "smoke"}});
    for (std::string const& command : {std::string("train --updates 1"), std::string("eval --suite smoke"),
             "sweep --spec \"" + spec.string() + "\""})
    {
        Outcome const outcome = Run(command + " --project \"" + project.string() + "\"");
        Check(outcome.code == 1 && Contains(outcome.output, "smoke.json and strict.json both name their suite 'smoke'"),
            "two suites of one name are refused, " + command + ": " + outcome.output);
    }
}

/**
 * @brief A project keeps one BEST, so one suite ranks it: with two, every command that trains
 *        refuses the project at once, and a sweep or a search starts none of its trainings.
 */
void OneSuiteRanksTheBest(fs::path const& root, fs::path const& source)
{
    fs::path const project = root / "two-rankings";
    fs::copy(source, project, fs::copy_options::recursive);
    fs::remove_all(project / "checkpoints");
    WriteSuite(project, "first", ">= 0", 1);
    WriteSuite(project, "second", ">= 0", 1);
    fs::path const spec = root / "two-rankings.json";
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1}}, {"suite", "first"}});
    for (std::string const& command : {std::string("train --updates 1"), std::string("eval --suite first"),
             "sweep --spec \"" + spec.string() + "\"", std::string("tune --budget-updates 1 --seeds 2 --suite first")})
    {
        Outcome const outcome = Run(command + " --project \"" + project.string() + "\"");
        Check(outcome.code == 1
                && Contains(outcome.output, "suites 'first' and 'second' both declare \"best\": a project keeps one BEST"),
            "two suites that rank the BEST are refused, " + command + ": " + outcome.output);
        Check(!fs::exists(project / "checkpoints") && !fs::exists(root / "two-rankings.sweep"),
            "and nothing is started or written, " + command);
    }
}

} // namespace

void SweepAndRewards(fs::path const& root)
{
    fs::path const project = MakeProject(root / "sweep-source", 100.0);
    WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
    auto const before = Snapshot(project);
    fs::path const spec = root / "lr.json";
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 2}, {"seeds", {1, 2}}, {"suite", "smoke"},
                        {"rank_by", "mean_return"},
                        {"settings", Json::array({{{"name", "base"}},
                                         {{"name", "fast"}, {"ppo", {{"actor_learning_rate", 0.001}}}}})}});
    Outcome const sweep = Run("sweep --parallel 2 --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    Check(sweep.code == 0 && Contains(sweep.output, "4 runs (2 settings x 1 weight sets x 2 seeds)"),
        "sweep: two settings, two seeds: " + sweep.output);
    fs::path const output = root / "lr.sweep";
    Json const summary = ReadJson(output / "summary.json");
    bool complete = summary.at("configurations").size() == 2;
    for (Json const& configuration : summary.at("configurations"))
    {
        complete = complete && configuration.at("evaluated") == 2 && configuration.at("transitions").get<double>() > 0.0;
    }
    Check(complete, "sweep: every configuration trained and evaluated on its two seeds: " + summary.dump());
    Json const fast = ReadJson(output / "fast__base__seed2" / "project" / "training.json");
    Check(fast.at("ppo").at("actor_learning_rate") == 0.001 && fast.at("ppo").at("seed") == 2,
        "sweep: the copy carries the settings and the seed of its run");
    Check(Snapshot(project) == before, "sweep: the source project is left as it was");
    Outcome const again = Run("sweep --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    Check(again.code == 1 && Contains(again.output, "--resume"), "sweep: an existing output needs --resume: " + again.output);
    fs::remove(output / "base__base__seed1" / "result.json");
    Outcome const resumed =
        Run("sweep --resume --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    Check(resumed.code == 0 && Contains(resumed.output, "1 to run"), "sweep: --resume runs only the unfinished: " + resumed.output);

    Outcome const rewards =
        Run("rewards --journal \"" + (output / "fast__base__seed1" / "project" / "checkpoints" / "metrics.jsonl").string() + "\"");
    Check(rewards.code == 0 && Contains(rewards.output, "Updates 1-2") && Contains(rewards.output, "share"),
        "rewards: the analyzer reads a journal: " + rewards.output);
    Check(Run("rewards").code == 2, "rewards: a journal or a project is required");

    // A spec kept in the project would write its output there: refused, the project unchanged.
    fs::path const inside = project / "sweeps" / "inside.json";
    fs::create_directories(inside.parent_path());
    WriteJson(inside, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1}}, {"suite", "smoke"}});
    auto const withSpec = Snapshot(project);
    Outcome const refused = Run("sweep --project \"" + project.string() + "\" --spec \"" + inside.string() + "\"");
    Check(refused.code == 1 && Contains(refused.output, "inside the project") && Snapshot(project) == withSpec
            && !fs::exists(project / "sweeps" / "inside.sweep"),
        "sweep: an output inside the project is refused: " + refused.output);
    // Its checkpoints folder may hold one, in a folder of its own: never among the checkpoints or in a search.
    for (std::string const name : {".", "tune", "tune/mine", "sweeps/ok"})
    {
        fs::path const output = project / "checkpoints" / name;
        WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1}}, {"suite", "smoke"}, {"output", output.string()}});
        Outcome const kept = Run("sweep --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
        bool const accepted = name == "sweeps/ok";
        Check(kept.code == (accepted ? 0 : 1) && fs::exists(output / "summary.txt") == accepted,
            "sweep: output checkpoints/" + name + (accepted ? " is accepted: " : " is refused: ") + kept.output);
    }
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {5000000000ULL}}, {"suite", "smoke"}});
    Outcome const seed = Run("sweep --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    Check(seed.code == 1 && Contains(seed.output, "4294967295"), "sweep: a seed beyond 32 bits is refused: " + seed.output);
    Check(!fs::exists(output / "base__base__seed5000000000"), "sweep: nothing is run for a refused spec");
    SweepWeightsAndTaskMetrics(root, project);
    SweepsOfWeightsIgnoreTheMeanReturn(root);
    SweepRanksInTheSuiteDirection(root, project);
    SweepComparesWithAReference(root, project);
    SweepRanksByLearningSpeed(root, project);
    SweepSpecsAreChecked(root, project);
    SweepResumeAnswersTheSpec(root, project);
    SweepWithoutAnyScoreFails(root);
    SweepPlaysKilledRunsAgain(root);
    SuitesHaveTheirOwnNames(root, project);
    OneSuiteRanksTheBest(root, project);
}

namespace {

/** @brief The files of a project that a search must leave alone: everything outside checkpoints/tune. */
std::map<std::string, std::string> SnapshotOutsideTune(fs::path const& project)
{
    std::map<std::string, std::string> files;
    for (auto const& [name, content] : Snapshot(project))
    {
        if (name.rfind("checkpoints/tune/", 0) != 0)
        {
            files.emplace(name, content);
        }
    }
    return files;
}

/**
 * @brief Moves training.json and the checkpoints folder of `project` to `shared` and puts
 *        symbolic links in their place, as a project may keep them elsewhere.
 * @return False, the project left half linked, when this system refuses to create symbolic
 *         links (Windows without the privilege): the caller then skips its checks.
 */
bool LinkToShared(fs::path const& project, fs::path const& shared)
{
    fs::create_directories(shared / "checkpoints");
    std::ofstream(shared / "checkpoints" / "notes.txt") << "kept by the original\n";
    fs::rename(project / "training.json", shared / "training.json");
    fs::remove_all(project / "checkpoints");
    std::error_code error;
    fs::create_symlink(shared / "training.json", project / "training.json", error);
    if (!error) fs::create_directory_symlink(shared / "checkpoints", project / "checkpoints", error);
    if (error) std::cout << "symbolic links cannot be created here, their checks are skipped: " << error.message() << '\n';
    return !error;
}

/** @brief Whether the copy of a run holds a real training.json and checkpoints folder, not links. */
bool HoldsRealFiles(fs::path const& copy)
{
    return fs::is_regular_file(copy / "training.json") && !fs::is_symlink(copy / "training.json")
        && fs::is_directory(copy / "checkpoints") && !fs::is_symlink(copy / "checkpoints")
        && !fs::exists(copy / "checkpoints" / "notes.txt");
}

} // namespace

/**
 * @brief A sweep and a search copy a project whose training.json and checkpoints folder are
 *        symbolic links as real files and folders: the copies train into their own checkpoints
 *        and the linked originals stay byte for byte; a link that loops back is refused.
 */
void CopiesResolveLinks(fs::path const& root)
{
    fs::path const project = MakeProject(root / "linked-source", 100.0);
    WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
    fs::path const shared = root / "linked-shared";
    if (!LinkToShared(project, shared)) return;
    auto const before = Snapshot(shared);
    fs::path const spec = root / "linked.json";
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {3}}, {"suite", "smoke"},
                        {"rank_by", "mean_return"},
                        {"settings", Json::array({{{"name", "fast"}, {"ppo", {{"actor_learning_rate", 0.001}}}}})}});
    Outcome const sweep = Run("sweep --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    fs::path const copy = root / "linked.sweep" / "fast__base__seed3" / "project";
    Check(sweep.code == 0 && Snapshot(shared) == before,
        "sweep: the linked training.json and checkpoints of the project are left as they were: " + sweep.output);
    Check(HoldsRealFiles(copy) && ReadJson(copy / "training.json").at("ppo").at("seed") == 3
            && fs::is_regular_file(copy / "checkpoints" / "policy.ppokit"),
        "sweep: the copy holds real files and trains into its own checkpoints");

    Outcome const searched = Run("tune --budget-updates 1 --seeds 2 --parallel 2 --project \"" + project.string() + "\"");
    Check(searched.code == 0 && SnapshotOutsideTune(shared) == before,
        "tune: the linked training.json and checkpoints are left as they were outside tune/: " + searched.output);
    bool real = fs::is_directory(shared / "checkpoints" / "tune" / "runs");
    for (fs::directory_entry const& run : fs::directory_iterator(shared / "checkpoints" / "tune" / "runs"))
    {
        real = real && HoldsRealFiles(run.path() / "project");
    }
    Check(real, "tune: every copy holds real files and its own checkpoints");

    std::error_code error;
    fs::create_directory_symlink(project, project / "eval" / "loop", error);
    Check(!error, "a link to a folder can be created where a link to a file can: " + error.message());
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {3}}, {"suite", "smoke"},
                        {"rank_by", "mean_return"}, {"output", "loop.sweep"}});
    Outcome const loop = Run("sweep --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    Check(loop.code == 1 && Contains(loop.output, "loop")
            && !fs::exists(root / "loop.sweep" / "base__base__seed3" / "result.json"),
        "sweep: a link back into the project is refused as a loop: " + loop.output);
}

/**
 * @brief A project whose project.json would make a throw-away copy write outside itself is
 *        refused, the key named and the original untouched: a path climbing out with ".."
 *        (here, from the copy of a run back to the journal of the original), and an
 *        absolute path (refused as soon as the project is read).
 */
void CopiesStayInside(fs::path const& root)
{
    fs::path const project = MakeProject(root / "escape-source", 100.0);
    WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
    fs::create_directories(project / "checkpoints");
    std::ofstream(project / "checkpoints" / "metrics.jsonl") << "the journal of the original\n";
    Json manifest = ReadJson(project / "project.json");
    // From escape.sweep/base__base__seed1/project, the copy of the run: the original's journal.
    manifest["journal"] = "../../../escape-source/checkpoints/metrics.jsonl";
    WriteJson(project / "project.json", manifest);
    auto const before = Snapshot(project);
    fs::path const spec = root / "escape.json";
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1}}, {"suite", "smoke"},
                        {"rank_by", "mean_return"}});
    Outcome const escaping = Run("sweep --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    Check(escaping.code == 1 && Contains(escaping.output, "\"journal\"") && Contains(escaping.output, "outside")
            && Snapshot(project) == before
            && !fs::exists(root / "escape.sweep" / "base__base__seed1" / "project" / "checkpoints"),
        "sweep: a journal that leads out of the copy is refused before it trains: " + escaping.output);
    Outcome const again = Run("sweep --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    Check(!fs::exists(root / "escape.sweep" / "base.partial") && !fs::exists(root / "escape.sweep" / "base")
            && again.code == 1 && Contains(again.output, "\"journal\"") && !Contains(again.output, "already holds runs"),
        "sweep: a refused start leaves no partial snapshot, and the next start is not told the output holds runs: "
            + again.output);

    manifest["checkpoints"] = Json{{"root", (project / "checkpoints").string()}};
    manifest.erase("journal");
    WriteJson(project / "project.json", manifest);
    auto const absolute = Snapshot(project);
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1}}, {"suite", "smoke"},
                        {"rank_by", "mean_return"}, {"output", "absolute.sweep"}});
    Outcome const refused = Run("sweep --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    Check(refused.code == 1 && Contains(refused.output, "root: must be a file of the project folder")
            && Snapshot(project) == absolute,
        "sweep: an absolute checkpoints root is refused: " + refused.output);
}

namespace {

/** @brief Whether every candidate of a tune summary names its settings, and every scored seed is one of `seeds`. */
bool TuneCandidatesAreComplete(Json const& summary, std::size_t seeds)
{
    bool complete = !summary.at("candidates").empty();
    for (Json const& candidate : summary.at("candidates"))
    {
        complete = complete && candidate.contains("settings") && candidate.contains("changes")
            && !candidate.at("rungs").empty() && candidate.at("rungs").at(0).at("scores").size() == seeds;
    }
    return complete;
}

/**
 * @brief ppokit-run tune searches around training.json with a tiny budget: the same summary
 *        each time, the project untouched until --apply, which keeps the former settings.
 */
/**
 * @brief Without --suite, tune ranks on the suite that runs during training (the validation
 *        suite --until-passed names), not on a suite played on demand that sorts first (a
 *        confirmation suite); two seeds by default.
 */
void TuneRanksOnTheValidationSuite(fs::path const& root)
{
    fs::path const project = MakeProject(root / "tune-suites", 100.0);
    WriteSuite(project, "a_confirmation", ">= 0", 1000, {}, false);
    Json confirmation = ReadJson(project / "eval" / "a_confirmation.json");
    confirmation.erase("during_training");
    WriteJson(project / "eval" / "a_confirmation.json", confirmation);
    WriteSuite(project, "b_validation", ">= 0", 1000, {}, false);
    Outcome const searched = Run("tune --budget-updates 1 --project \"" + project.string() + "\"");
    Check(searched.code == 0 && Contains(searched.output, "x 2 seeds")
            && Contains(searched.output, "on suite 'b_validation'"),
        "tune: the validation suite ranks by default, on two seeds: " + searched.output);
}

} // namespace

void Tune(fs::path const& root)
{
    fs::path const project = MakeProject(root / "tune-source", 100.0);
    std::string const at = " --project \"" + project.string() + "\"";
    Outcome const unranked = Run("tune --budget-updates 3" + at);
    Check(unranked.code == 1 && Contains(unranked.output, "suite"), "tune: a project without suite is refused: " + unranked.output);
    Check(Run("tune --apply" + at).code == 1, "tune: --apply before a search is refused");
    Check(Run("tune --apply --seeds 2" + at).code == 2, "tune: --apply takes no search option");
    Check(Run("tune --budget-updates 0" + at).code == 2, "tune: a budget of zero is a usage error");
    Outcome const oneSeed = Run("tune --seeds 1" + at);
    Check(oneSeed.code == 2 && Contains(oneSeed.output, "--seeds is at least 2"),
        "tune: one seed per candidate, which could never name a winner, is refused before the search: " + oneSeed.output);

    WriteSuite(project, "smoke", ">= 0", 1000, {}, true);
    auto const before = SnapshotOutsideTune(project);
    Outcome const first = Run("tune --budget-updates 3 --seeds 2 --parallel 2" + at);
    Check(first.code == 0 && Contains(first.output, "Rung 1/3") && Contains(first.output, "Rung 3/3")
            && Contains(first.output, "Ranked by reached.rate on suite 'smoke'"),
        "tune: three rungs and a leaderboard on the goal metric of the project: " + first.output);
    fs::path const file = project / "checkpoints" / "tune" / "summary.json";
    Json const summary = ReadJson(file);
    Check(summary.at("schema") == "ppokit.tune/1" && summary.at("state") == "complete"
            && summary.at("rung_updates") == Json::array({1, 2, 3}) && summary.at("seeds") == Json::array({1, 2})
            && summary.at("continuation") == "resume" && summary.at("rank_by") == "reached.rate"
            && summary.at("prefer") == "higher",
        "tune: the summary names its schema, rungs, seeds and ranking: " + summary.dump().substr(0, 400));
    Check(TuneCandidatesAreComplete(summary, 2), "tune: every candidate has its settings and a score per seed");
    Json const& rungs = summary.at("rungs");
    Check(rungs.size() == 3 && rungs.at(0).at("candidates").size() == summary.at("candidates").size()
            && rungs.at(1).at("candidates").size() < rungs.at(0).at("candidates").size()
            && rungs.at(2).at("candidates").size() < rungs.at(1).at("candidates").size()
            && rungs.at(0).at("kept") == rungs.at(1).at("candidates") && rungs.at(2).at("kept").empty(),
        "tune: each rung keeps fewer candidates: " + rungs.dump());
    Check(summary.at("winner").at("name").is_string() && summary.at("winner").at("updates") == 3,
        "tune: the winner trained to the budget: " + summary.at("winner").dump());
    Check(summary.at("winner_is_current") == (summary.at("winner").at("name") == "current")
            && (summary.at("margin").is_null() || summary.at("margin").get<double>() > 0.0)
            && summary.contains("challenger") && summary.contains("difference"),
        "tune: the summary says whether the current settings stay, and the margin a challenger needed: "
            + summary.dump().substr(0, 300));
    if (summary.at("margin").is_number() && summary.at("winner_is_current") == false)
        Check(summary.at("difference").get<double>() > summary.at("margin").get<double>(),
            "tune: a challenger wins only by more than the margin");
    Check(SnapshotOutsideTune(project) == before, "tune: the project is left as it was outside checkpoints/tune");
    fs::path const run = project / "checkpoints" / "tune" / "runs" / "current__seed2" / "project";
    Check(fs::exists(run / "training.json") && ReadJson(run / "training.json").at("ppo").at("seed") == 2,
        "tune: each run trains a copy with its seed");

    std::string const firstText = Snapshot(file.parent_path()).at("summary.json");
    Outcome const second = Run("tune --budget-updates 3 --seeds 2 --parallel 3" + at);
    Check(second.code == 0 && Snapshot(file.parent_path()).at("summary.json") == firstText,
        "tune: the same seeds give the same summary, whatever the parallelism");

    // Apply the best candidate that changes something: the winner itself, or (when the current
    // settings won) the first other candidate, written as the winner the way the search does.
    Json edited = summary;
    if (edited.at("winner").at("changes").empty())
    {
        Outcome const nothing = Run("tune --apply" + at);
        Check(nothing.code == 1 && Contains(nothing.output, "nothing to apply") && SnapshotOutsideTune(project) == before,
            "tune: --apply when the current settings won changes nothing: " + nothing.output);
        for (Json const& candidate : edited.at("candidates"))
        {
            if (!candidate.at("changes").empty())
            {
                edited["winner"]["name"] = candidate.at("name");
                edited["winner"]["changes"] = candidate.at("changes");
                break;
            }
        }
        WriteJson(file, edited);
    }
    // The search is tied to what it measured: a suite, a task or a setting it did not try that
    // changed since is refused, and the project is left as it is; put back, it applies.
    struct Edited
    {
        fs::path file;
        std::function<void(Json&)> edit;
        char const* named;
    };
    std::vector<Edited> const edits{
        {project / "eval" / "smoke.json", [](Json& suite) { suite["episodes"] = 3; }, "smoke"},
        {project / "task.json", [](Json& task) { task["rewards"]["Progress"]["weight"] = 0.5; }, "task.json"},
        {project / "training.json", [](Json& training) { training["ppo"]["target_kl"] = 0.02; }, "training.json"}};
    for (Edited const& input : edits)
    {
        std::string const original = ReadText(input.file);
        Json changed = ReadJson(input.file);
        input.edit(changed);
        WriteJson(input.file, changed);
        auto const untouched = SnapshotOutsideTune(project);
        Outcome const stale = Run("tune --apply" + at);
        Check(stale.code == 1 && Contains(stale.output, "changed since the search") && Contains(stale.output, input.named)
                && SnapshotOutsideTune(project) == untouched,
            "tune: --apply refuses a search measured before " + input.file.filename().string() + " changed: "
                + stale.output);
        std::ofstream(input.file, std::ios::binary | std::ios::trunc) << original;
    }
    Check(summary.contains("inputs") && summary.at("inputs").at("training_sha256").is_string()
            && summary.at("inputs").at("suite_sha256").is_string(),
        "tune: the summary records the digests of what it measured: " + summary.dump().substr(0, 300));

    Json const change = edited.at("winner").at("changes").at(0);
    Outcome const applied = Run("tune --apply" + at);
    Check(applied.code == 0 && Contains(applied.output, "training.json.before-tune"),
        "tune: --apply writes the winner and names the copy: " + applied.output);
    Check(Snapshot(project).count("training.json.before-tune") == 1
            && Snapshot(project).at("training.json.before-tune") == before.at("training.json"),
        "tune: the former training.json is kept byte for byte");
    Check(ReadJson(project / "training.json").at("ppo").at(change.at("parameter").get<std::string>()) == change.at("to"),
        "tune: training.json holds the value of the winner");
    Check(Run("train --updates 1 --fresh" + at).code == 0, "tune: the project trains with the applied settings");
    Outcome const twice = Run("tune --apply" + at);
    Check(twice.code == 1 && Contains(twice.output, "already holds"), "tune: applying twice is refused: " + twice.output);
    TuneRanksOnTheValidationSuite(root);
}

namespace {

/** @brief Folders a throw-away copy of a project leaves out, and one it keeps. */
void FillWithLeftOuts(fs::path const& project)
{
    for (char const* folder : {".git", ".hg", ".svn", "build", "cmake-build-debug", "runs/archive"})
    {
        fs::create_directories(project / folder);
        std::ofstream(project / folder / "heavy.bin") << "left out of every copy\n";
    }
    fs::create_directories(project / "data");
    std::ofstream(project / "data" / "level.txt") << "read by the environment\n";
}

/** @brief Whether a copy of FillWithLeftOuts's project holds its data and none of the left-out folders. */
bool LeavesOut(fs::path const& copy)
{
    // The copy trains into its own "runs": only the original's are absent.
    bool kept = fs::is_regular_file(copy / "data" / "level.txt") && fs::is_regular_file(copy / "project.json");
    for (char const* folder : {".git", ".hg", ".svn", "build", "cmake-build-debug", "runs/archive"})
    {
        kept = kept && !fs::exists(copy / folder);
    }
    return kept;
}

} // namespace

/**
 * @brief sweep, tune and bench make their copies with one rule: the project's real
 *        checkpoints root (here "runs", not "checkpoints"), version-control folders and build
 *        trees are left out, the rest is copied.
 */
void CopiesLeaveOutRunsAndBuildTrees(fs::path const& root)
{
    fs::path const project = MakeProject(root / "left-out-source", 100.0);
    WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
    Json manifest = ReadJson(project / "project.json");
    manifest["checkpoints"] = Json{{"root", "runs"}};
    WriteJson(project / "project.json", manifest);
    FillWithLeftOuts(project);
    fs::path const spec = root / "left-out.json";
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1}}, {"suite", "smoke"},
                        {"rank_by", "mean_return"}});
    Outcome const sweep = Run("sweep --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    Check(sweep.code == 0 && LeavesOut(root / "left-out.sweep" / "base__base__seed1" / "project"),
        "sweep: the copy leaves out the checkpoints root, version control and build trees: " + sweep.output);
    Outcome const searched = Run("tune --budget-updates 1 --seeds 2 --parallel 4 --project \"" + project.string() + "\"");
    Check(searched.code == 0 && LeavesOut(project / "runs" / "tune" / "runs" / "current__seed1" / "project"),
        "tune: the copy leaves out the checkpoints root, version control and build trees: " + searched.output);
#ifndef _WIN32
    // Bench left out "checkpoints" by name: the runs of a project kept elsewhere were copied, here a dangling link.
    fs::create_symlink("/nonexistent/ppokit-bench-target", project / "runs" / "archive" / "dangling");
    Outcome const bench = Run("bench --updates 1 --threads 1 --project \"" + project.string() + "\"");
    Check(bench.code == 0, "bench leaves out the project's own checkpoints root: " + bench.output);
    fs::remove(project / "runs" / "archive" / "dangling");
#endif
    // The copy of bench is guarded as the others: a file of a run that leads outside is refused, named.
    manifest["journal"] = "../bench-escape/metrics.jsonl";
    WriteJson(project / "project.json", manifest);
    Outcome const escaping = Run("bench --updates 1 --threads 1 --project \"" + project.string() + "\"");
    Check(escaping.code == 1 && Contains(escaping.output, "\"journal\"") && Contains(escaping.output, "outside"),
        "bench: a copy whose journal leads outside itself is refused: " + escaping.output);
}

namespace {

/** @brief A curriculum whose only stage ends the training at update `updates`. */
void EndCurriculumAt(fs::path const& project, std::uint64_t updates)
{
    WriteCurriculum(project, Json::array({{{"name", "short"}, {"payload", Json::object()},
        {"promotion", {{"source", "updates"}, {"updates", updates}}}}}));
}

/** @brief The scores of the rung `rung` (from 0) of every candidate of a tune summary that reached it. */
std::vector<Json> ScoresAtRung(fs::path const& summary, std::size_t rung)
{
    std::vector<Json> scores;
    if (!fs::exists(summary)) return scores;
    Json const document = ReadJson(summary);
    for (Json const& candidate : document.at("candidates"))
    {
        Json const& rungs = candidate.at("rungs");
        if (rungs.size() <= rung) continue;
        for (Json const& score : rungs.at(rung).at("scores")) scores.push_back(score);
    }
    return scores;
}

} // namespace

/**
 * @brief A training whose curriculum completes before its budget (its last stage passed its
 *        promotion, here at update 2) has succeeded: sweep and tune evaluate it where it ended
 *        and score it like any run, and say so.
 */
void CompletedCurriculaAreScored(fs::path const& root)
{
    fs::path const project = MakeProject(root / "completed-source", 100.0);
    WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
    EndCurriculumAt(project, 2);
    fs::path const spec = root / "completed.json";
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 3}, {"seeds", {1}}, {"suite", "smoke"},
                        {"rank_by", "mean_return"}});
    Outcome const sweep = Run("sweep --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    fs::path const output = root / "completed.sweep";
    Json const configuration = fs::exists(output / "summary.json")
        ? ReadJson(output / "summary.json").at("configurations").at(0) : Json::object();
    Json const result = fs::exists(output / "base__base__seed1" / "result.json")
        ? ReadJson(output / "base__base__seed1" / "result.json") : Json::object();
    Check(sweep.code == 0 && configuration.value("evaluated", 0) == 1 && configuration.value("failed", 9) == 0
            && configuration.value("stopped_early", 9) == 0 && configuration.value("curriculum_completed", 0) == 1
            && result.value("updates", 0) == 2 && result.value("curriculum_completed", false)
            && result.contains("metrics") && Contains(sweep.output, "completed the curriculum before update 3"),
        "sweep: a run whose curriculum completed at update 2 of 3 is evaluated there and noted: " + sweep.output
            + configuration.dump());

    Outcome const searched = Run("tune --budget-updates 9 --seeds 2 --parallel 4 --project \"" + project.string() + "\"");
    fs::path const summary = project / "checkpoints" / "tune" / "summary.json";
    std::vector<Json> const second = ScoresAtRung(summary, 1);
    std::vector<Json> const third = ScoresAtRung(summary, 2);
    bool scored = !second.empty() && !third.empty();
    for (std::vector<Json> const* rung : {&second, &third})
    {
        for (Json const& score : *rung)
        {
            scored = scored && score.at("score").is_number() && score.value("curriculum_completed_at", 0) == 2
                && !score.contains("stopped_at");
        }
    }
    Check(searched.code == 0 && scored && Contains(searched.output, "curriculum completed at update 2 of 3")
            && ReadJson(summary).at("state") == "complete",
        "tune: runs whose curriculum completed at update 2 are scored there at the later rungs, and the summary "
        "says where: " + searched.output);
}

/**
 * @brief A stage that waits for an evaluation is left when the suite passes during training. The
 *        runs of a sweep and of a search play these evaluations, so they train the stages that
 *        `train` trains; the runs of any other project only evaluate at their end, as before.
 */
void SearchesPlayTheEvaluationsACurriculumWaitsFor(fs::path const& root)
{
    fs::path const project = MakeProject(root / "promoted-source", 100.0);
    WriteSuite(project, "smoke", ">= 0", 2, {}, false);
    auto const stages = [&](Json const& promotion) {
        Json const last{{"source", "updates"}, {"updates", 100}};
        WriteCurriculum(project, Json::array({{{"name", "near"}, {"payload", Json::object()}, {"promotion", promotion}},
            {{"name", "middle"}, {"payload", Json::object()}, {"promotion", promotion}},
            {{"name", "far"}, {"payload", Json::object()}, {"promotion", last}}}));
    };
    stages({{"source", "evaluation"}, {"suite", "smoke"}, {"threshold", 1.0}});
    std::string const at = " --project \"" + project.string() + "\"";
    fs::path const spec = root / "promoted.json";
    Json document{{"schema", "ppokit.sweep/1"}, {"updates", 4}, {"seeds", {1}}, {"suite", "smoke"}, {"rank_by", "mean_return"}};
    auto const sweep = [&](std::string const& options = {}) {
        WriteJson(spec, document);
        return Run("sweep --spec \"" + spec.string() + "\"" + options + at);
    };
    Outcome const swept = sweep();
    Check(Run("train --updates 4 --fresh" + at).code == 0 && PublishedCurriculum(project).at("stage") == "far", "train passes the stages");
    fs::path const run = root / "promoted.sweep" / "base__base__seed1";
    Check(swept.code == 0 && SameRun(project, run / "project"), "sweep: a run trains the stages that train trains: " + swept.output);

    // Runs made without these evaluations trained other stages: they are not completed by new ones.
    Json result = ReadJson(run / "result.json");
    result["request"].erase("evaluates_during_training");
    WriteJson(run / "result.json", result);
    Outcome const former = sweep(" --resume");
    Check(former.code == 1 && Contains(former.output, "older version") && Contains(former.output, "\"output\""),
        "sweep: the runs of an older version are refused: " + former.output);
    result.erase("request");
    WriteJson(run / "result.json", result);
    Check(sweep(" --resume").code == 1, "sweep: so are those that do not say what they were asked");

    Outcome const searched = Run("tune --budget-updates 9 --seeds 2 --parallel 4" + at);
    Outcome const first = Run("train --until-update 1 --fresh" + at);
    Check(first.code == 0 && Run("train --until-update 3 --resume" + at).code == 0 && Run("train --until-update 9 --resume" + at).code == 0
            && searched.code == 0 && SameRun(project, project / "checkpoints" / "tune" / "runs" / "current__seed1" / "project"),
        "tune: a candidate trains the stages that train trains: " + searched.output);

    stages({{"source", "updates"}, {"updates", 1}});
    document["output"] = "counted.sweep";
    Outcome const counted = sweep();
    fs::path const other = root / "counted.sweep" / "base__base__seed1";
    Check(counted.code == 0 && !ReadJson(other / "result.json").at("request").contains("evaluates_during_training")
            && JournaledCampaigns(other / "project") == std::vector<std::string>{"smoke@4"},
        "sweep: a curriculum that waits for no evaluation is swept as before: " + counted.output);

    // One that cannot be read stops both before they touch anything.
    WriteText(project / "curriculum.json", "{");
    document["output"] = "unread.sweep";
    std::string const summary = ReadText(project / "checkpoints" / "tune" / "summary.json");
    Outcome const unread = sweep();
    Outcome const unsearched = Run("tune --budget-updates 9 --seeds 2 --parallel 4" + at);
    Check(unread.code == 1 && Contains(unread.output, "curriculum.json") && !fs::exists(root / "unread.sweep" / "base") && unsearched.code == 1
            && Contains(unsearched.output, "curriculum.json") && ReadText(project / "checkpoints" / "tune" / "summary.json") == summary,
        "a curriculum that cannot be read is said at once: " + unread.output + unsearched.output);

    // One that no copy holds is refused with its key, as any other file that project.json names.
    fs::rename(project / "curriculum.json", project / "checkpoints" / "curriculum.json");
    Json manifest = ReadJson(project / "project.json");
    manifest["externalCurriculum"] = "checkpoints/curriculum.json";
    WriteJson(project / "project.json", manifest);
    Outcome const left = Run("tune --budget-updates 9 --seeds 2 --parallel 4" + at);
    Check(left.code == 1 && Contains(left.output, "\"externalCurriculum\"") && Contains(left.output, "leaves out")
            && ReadText(project / "checkpoints" / "tune" / "summary.json") == summary,
        "tune: a curriculum that the copy leaves out is refused, the key named: " + left.output);
}

/**
 * @brief No stage comes after the last one: when it alone waits for an evaluation, the runs of a sweep and of a search train to
 *        their budget and evaluate at their end. They are the same as those of older versions, which a sweep completes.
 */
void SearchesTrainTheLastStageToTheirBudget(fs::path const& root)
{
    fs::path const project = MakeProject(root / "last-promoted-source", 100.0);
    WriteSuite(project, "smoke", ">= 0", 2, {}, false);
    WriteCurriculum(project, Json::array({{{"name", "near"}, {"payload", Json::object()}, {"promotion", {{"source", "updates"}, {"updates", 4}}}},
        {{"name", "far"}, {"payload", Json::object()},
            {"promotion", {{"source", "evaluation"}, {"suite", "smoke"}, {"threshold", 1.0}}}}}));
    std::string const at = " --project \"" + project.string() + "\"";
    fs::path const spec = root / "last-promoted.json";
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 7}, {"seeds", {1}}, {"suite", "smoke"}, {"rank_by", "mean_return"}});
    Outcome const swept = Run("sweep --spec \"" + spec.string() + "\"" + at);
    fs::path const run = root / "last-promoted.sweep" / "base__base__seed1";
    Json const result = ReadJson(run / "result.json");
    Check(swept.code == 0 && result.at("updates") == 7 && !result.contains("curriculum_completed")
            && !result.at("request").contains("evaluates_during_training")
            && JournaledCampaigns(run / "project") == std::vector<std::string>{"smoke@7"},
        "sweep: a run whose last stage waits for an evaluation trains to its budget: " + swept.output);
    Outcome const resumed = Run("sweep --resume --spec \"" + spec.string() + "\"" + at);
    Check(resumed.code == 0 && ReadJson(run / "result.json") == result, "sweep: --resume keeps such a run: " + resumed.output);

    Outcome const searched = Run("tune --budget-updates 9 --seeds 2 --parallel 4" + at);
    fs::path const candidate = project / "checkpoints" / "tune" / "runs" / "current__seed1" / "project" / "checkpoints";
    Check(searched.code == 0 && ReadJson(candidate / "generation.json").at("update") == 9,
        "tune: and so does a candidate: " + searched.output);
}

/**
 * @brief A "seed" among the settings of a sweep never changed a run, but older versions recorded it: their finished runs answer
 *        the spec that no longer has it.
 */
void SweepsRecordedWithASeedAreCompleted(fs::path const& root)
{
    fs::path const project = MakeProject(root / "recorded-seed-source", 100.0);
    WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
    fs::path const spec = root / "recorded-seed.json";
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1, 2}}, {"suite", "smoke"}, {"rank_by", "mean_return"},
        {"settings", Json::array({{{"name", "wide"}, {"ppo", {{"clip", 0.3}}}}})}});
    std::string const sweep = "sweep --spec \"" + spec.string() + "\" --project \"" + project.string() + "\"";
    Outcome const swept = Run(sweep);
    fs::path const first = root / "recorded-seed.sweep" / "wide__base__seed1" / "result.json";
    fs::path const second = root / "recorded-seed.sweep" / "wide__base__seed2" / "result.json";
    Json recorded = ReadJson(first);
    recorded["request"]["ppo"]["seed"] = 7;
    WriteJson(first, recorded);
    fs::remove(second);
    Outcome const resumed = Run(sweep + " --resume");
    Check(swept.code == 0 && resumed.code == 0 && fs::exists(second) && ReadJson(first) == recorded,
        "sweep: a run recorded with a seed in its settings is kept, and the others are played: " + resumed.output);
    recorded["request"]["ppo"]["clip"] = 0.1;
    WriteJson(first, recorded);
    Outcome const other = Run(sweep + " --resume");
    Check(other.code == 1 && Contains(other.output, "was run with other"), "sweep: any other value still counts: " + other.output);
}

namespace {

/** @brief A curriculum whose only stage never promotes, and whose time limit ends the training after one update. */
void EndStageTimeAfterOneUpdate(fs::path const& project)
{
    WriteCurriculum(project, Json::array({{{"name", "slow"}, {"payload", Json::object()}, {"max_seconds", 1e-6},
        {"promotion", {{"source", "updates"}, {"updates", 1000}}}}}));
}

} // namespace

/**
 * @brief A training that stops before its budget with exit code 0 for another reason than a
 *        completed curriculum (here a stage's max_seconds) is not scored as if it had reached
 *        it: sweep and tune count it as a failed seed and say where it stopped.
 */
void ShortRunsCountAsFailed(fs::path const& root)
{
    fs::path const project = MakeProject(root / "short-source", 100.0);
    WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
    EndStageTimeAfterOneUpdate(project);
    fs::path const spec = root / "short.json";
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 3}, {"seeds", {1}}, {"suite", "smoke"},
                        {"rank_by", "mean_return"}});
    Outcome const sweep = Run("sweep --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    fs::path const output = root / "short.sweep";
    Json const configuration = fs::exists(output / "summary.json")
        ? ReadJson(output / "summary.json").at("configurations").at(0) : Json::object();
    Check(sweep.code == 1 && Contains(sweep.output, "no run was evaluated") && configuration.value("evaluated", 9) == 0
            && configuration.value("failed", 0) == 1
            && configuration.value("stopped_early", 0) == 1 && configuration.value("curriculum_completed", 9) == 0
            && Contains(sweep.output, "stopped before update 3 (a time limit)")
            && ReadJson(output / "base__base__seed1" / "result.json").value("updates", 0) == 1,
        "sweep: a run that a time limit stopped at update 1 of 3 counts as failed and is reported: " + sweep.output
            + configuration.dump());

    Outcome const searched = Run("tune --budget-updates 9 --seeds 2 --parallel 4 --project \"" + project.string() + "\"");
    // Rung 1 trains to update 1, which the time limit lets each run reach; rung 2 resumes them
    // to update 3, and the limit stops each at update 2.
    std::vector<Json> const second = ScoresAtRung(project / "checkpoints" / "tune" / "summary.json", 1);
    bool marked = !second.empty();
    for (Json const& score : second) marked = marked && score.at("score").is_null() && score.value("stopped_at", 0) == 2;
    Check(searched.code == 1 && Contains(searched.output, "stopped at update 2 of 3 (a time limit)") && marked,
        "tune: runs that a time limit stopped are failed seeds, and the summary says where: " + searched.output);
}

/**
 * @brief A search or a sweep holds its folder: a second one on the same folder is refused
 *        with a clear message and leaves the first one's results alone.
 */
void SearchesHoldTheirFolder(fs::path const& root)
{
    fs::path const project = MakeProject(root / "held-source", 100.0);
    WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
    std::string const at = " --project \"" + project.string() + "\"";
    Outcome const first = Run("tune --budget-updates 1 --seeds 2 --parallel 4" + at);
    Check(first.code == 0, "tune: a first search: " + first.output);
    fs::path const tune = project / "checkpoints" / "tune";
    fs::path const spec = root / "held.json";
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1}}, {"suite", "smoke"},
                        {"rank_by", "mean_return"}});
    std::string const sweep = "sweep --resume --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"";
    Check(Run(sweep).code == 0, "sweep: a first sweep");
    fs::path const output = root / "held.sweep";
    auto const searched = Snapshot(tune);
    auto const swept = Snapshot(output);
    {
        // Another process holds them, as a running search or sweep does.
        ppokit::runtime::WriterLock const held({tune / "summary.json", output / "summary.json"});
        Outcome const second = Run("tune --budget-updates 1 --seeds 2" + at);
        Check(second.code == 1 && Contains(second.output, "another search or sweep") && Snapshot(tune) == searched,
            "tune: a second search on the same project is refused, the first one's runs kept: " + second.output);
        Outcome const resumed = Run(sweep);
        Check(resumed.code == 1 && Contains(resumed.output, "another search or sweep") && Snapshot(output) == swept,
            "sweep: a second sweep into the same output is refused: " + resumed.output);
    }
    Check(Run("tune --budget-updates 1 --seeds 2 --parallel 4" + at).code == 0,
        "tune: the folder is free again once its holder has ended");
    // A lock file that cannot be opened (here a folder holds its name) is no other search.
    fs::path const lock = tune / ppokit::runtime::WriterLockFileName;
    fs::remove(lock);
    fs::create_directory(lock);
    auto const kept = Snapshot(tune);
    Outcome const unlockable = Run("tune --budget-updates 1 --seeds 2" + at);
    Check(unlockable.code == 1 && Contains(unlockable.output, "cannot lock") && !Contains(unlockable.output, "another search")
            && Snapshot(tune) == kept,
        "tune: a folder that cannot be locked is reported with the system's reason, not as another search: "
            + unlockable.output);
    fs::remove(lock);
}

/**
 * @brief A sweep reads the update a run reached from what ppokit-run publishes for every
 *        learner (generation.json), not from a PPOKit checkpoint header: a network library that
 *        keeps its own checkpoint format (network ABI 6, here the recording network) is swept.
 */
void SweepsReadTheReachedUpdateOfAnyNetwork(fs::path const& root)
{
    fs::path const project = MakeProject(root / "own-format-source", 100.0);
    WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
    fs::remove(project / "network.json");
    Json description = ReadJson(project / "project.json");
    description["libraries"]["network"] = PPOKIT_RECORDING_NETWORK;
    WriteJson(project / "project.json", description);
    Json training = ReadJson(project / "training.json");
    training["ppo"]["environments"] = RecordedEnvironments;
    training["ppo"]["rollout_steps"] = RecordedRolloutSteps;
    training["ppo"]["minibatch"] = RecordedRolloutSteps;
    WriteJson(project / "training.json", training);
    fs::path const spec = root / "own-format.json";
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 2}, {"seeds", {1}}, {"suite", "smoke"},
                        {"rank_by", "mean_return"}});
    Outcome const sweep = Run("sweep --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    fs::path const result = root / "own-format.sweep" / "base__base__seed1" / "result.json";
    Json const recorded = fs::exists(result) ? ReadJson(result) : Json::object();
    Check(recorded.value("train_exit", -1) == 0 && recorded.value("updates", 0) == 2
            && !recorded.value("curriculum_completed", false),
        "sweep: a network with its own checkpoint format reaches update 2 of 2: " + sweep.output + recorded.dump());
}

/**
 * @brief A copy keeps every folder that holds a file project.json names, build trees
 *        included, leaves out only folders named as build trees (not `buildings/`), and
 *        refuses up front, the key named, a named file that lies in its checkpoints.
 */
void CopiesKeepWhatProjectJsonNames(fs::path const& root)
{
    fs::path const project = MakeProject(root / "named-source", 100.0);
    WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
    fs::path const library(PPOKIT_REACH_ENVIRONMENT);
    fs::create_directories(project / "build" / "Release");
    fs::copy_file(library, project / "build" / "Release" / library.filename());
    fs::create_directories(project / "build-debug");
    std::ofstream(project / "build-debug" / "heavy.bin") << "left out of every copy\n";
    fs::create_directories(project / "buildings");
    std::ofstream(project / "buildings" / "map.txt") << "read by the environment\n";
    Json manifest = ReadJson(project / "project.json");
    manifest["libraries"]["environment"] = (fs::path("build") / "Release" / library.filename()).generic_string();
    WriteJson(project / "project.json", manifest);
    fs::path const spec = root / "named.json";
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1}}, {"suite", "smoke"},
                        {"rank_by", "mean_return"}});
    Outcome const sweep = Run("sweep --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    fs::path const copy = root / "named.sweep" / "base__base__seed1" / "project";
    Check(sweep.code == 0 && fs::is_regular_file(copy / "build" / "Release" / library.filename())
            && fs::is_regular_file(copy / "buildings" / "map.txt") && !fs::exists(copy / "build-debug"),
        "sweep: the build folder of the environment library is copied, buildings/ too, build-debug/ is not: "
            + sweep.output);

    fs::create_directories(project / "checkpoints");
    WriteJson(project / "checkpoints" / "curriculum.json", Json{{"schema", "ppokit.curriculum/1"}});
    manifest["externalCurriculum"] = "checkpoints/curriculum.json";
    WriteJson(project / "project.json", manifest);
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1}}, {"suite", "smoke"},
                        {"rank_by", "mean_return"}, {"output", "named-in-checkpoints.sweep"}});
    Outcome const refused = Run("sweep --project \"" + project.string() + "\" --spec \"" + spec.string() + "\"");
    Check(refused.code == 1 && Contains(refused.output, "\"externalCurriculum\"") && Contains(refused.output, "leaves out")
            && !fs::exists(root / "named-in-checkpoints.sweep" / "base"),
        "sweep: a file project.json names in the checkpoints, which no copy holds, is refused before any copy: "
            + refused.output);
}

/**
 * @brief A project that plays with the one beside it, which reads it back, is swept, searched,
 *        checked and benched on private copies of both; the originals are never written.
 */
void CompanionsAreCopiedToo(fs::path const& root)
{
    fs::path const folder = root / "companions";
    fs::path const project = MakeProject(folder / "Mission", 100.0);
    WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
    fs::path const pilot = MakeProject(folder / "Pilot", 100.0);
    fs::create_directories(project / "config");
    fs::create_directories(pilot / "config");
    WriteJson(project / "config" / "control.json",
        Json{{"pilot", {{"project", "../Pilot"}, {"policy", "checkpoints/policy.ppokit"}}}});
    WriteJson(pilot / "config" / "pilot.json", Json{{"game", "../Mission"}});
    Outcome const flown = Run("train --updates 1 --fresh --project \"" + pilot.string() + "\"");
    Check(flown.code == 0, "the companion trains by itself: " + flown.output);
    // The game refuses to start when one is missing: the copy has what the original has.
    WriteText(project / "read-files.fixture", "../Pilot/config/pilot.json\n../Pilot/checkpoints/policy.ppokit\n"
                                              "../Pilot/../Mission/training.json\n");
    auto const before = Snapshot(folder);
    std::string const at = " --project \"" + project.string() + "\"";
    std::string const found = "config/control.json reads ../Pilot, beside the project";

    Outcome const bench = Run("bench --updates 1 --threads 1" + at);
    Check(bench.code == 0 && Contains(bench.output, found), "bench copies the companion, and says so: " + bench.output);
    Outcome const checked = Run("check" + at);
    Check(!Contains(checked.output, "does not find"), "check plays a copy that has its companion: " + checked.output);

    fs::path const spec = root / "companions.json";
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1, 2}}, {"suite", "smoke"},
                        {"rank_by", "mean_return"}, {"settings", Json::array({{{"name", "slow"}, {"ppo", {{"clip", 0.1}}}}})}});
    std::string const sweep = "sweep --parallel 2 --spec \"" + spec.string() + "\"" + at;
    Outcome const swept = Run(sweep);
    fs::path const output = root / "companions.sweep";
    fs::path const run = output / "slow__base__seed1" / "project";
    Check(swept.code == 0 && Contains(swept.output, found) && fs::exists(output / "base" / "Pilot" / "project.json")
            && fs::exists(run / "Mission" / "checkpoints" / "policy.ppokit") && fs::exists(run / "Pilot" / "checkpoints" / "policy.ppokit")
            && !fs::exists(run / "Pilot" / "checkpoints" / "latest.ppokit"),
        "sweep: every run has its own copy of both projects: " + swept.output);
    Check(Snapshot(folder) == before, "neither project is written by the bench, the check and the sweep");
    WriteJson(pilot / "config" / "pilot.json", Json{{"game", "../Mission"}, {"gain", 2}});
    fs::remove(output / "slow__base__seed2" / "result.json");
    Outcome const resumed = Run(sweep + " --resume");
    Check(resumed.code == 0 && Contains(resumed.output, "changed since this sweep started (../Pilot)"),
        "sweep: a companion that changed is told, and the sweep goes on with its own: " + resumed.output);

    Outcome const searched = Run("tune --budget-updates 1 --seeds 2 --parallel 4" + at);
    Check(searched.code == 0 && fs::exists(project / "checkpoints" / "tune" / "base" / "Pilot" / "project.json"),
        "tune: the search runs on copies of both projects: " + searched.output);
    Outcome const applied = Run("tune --apply" + at);
    Check(!Contains(applied.output, "changed since the search"), "tune: the search still answers for the project: " + applied.output);
}

/**
 * @brief A link to nothing that no run reads (an editor's lock file such as `.#task.json`) is
 *        left out of the copies with a note; one that project.json names is refused, named.
 */
void CopiesSkipLinksToNothing(fs::path const& root)
{
    fs::path const project = MakeProject(root / "dangling-source", 100.0);
    WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
    std::error_code error;
    // Emacs marks a file being edited so: a link to "user@host.pid", which exists nowhere.
    fs::create_symlink("user@host.4242", project / ".#task.json", error);
    if (error)
    {
        std::cout << "symbolic links cannot be created here, their checks are skipped: " << error.message() << '\n';
        return;
    }
    fs::create_directories(project / "data");
    fs::create_symlink(root / "nowhere" / "old-level.txt", project / "data" / "old-level.txt");
    std::string const at = " --project \"" + project.string() + "\"";
    fs::path const spec = root / "dangling.json";
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1}}, {"suite", "smoke"},
                        {"rank_by", "mean_return"}});
    Outcome const sweep = Run("sweep --spec \"" + spec.string() + "\"" + at);
    fs::path const copy = root / "dangling.sweep" / "base__base__seed1" / "project";
    Check(sweep.code == 0 && Contains(sweep.output, "is a link to nothing") && fs::is_regular_file(copy / "task.json")
            && !fs::exists(fs::symlink_status(copy / ".#task.json")) && fs::is_directory(copy / "data"),
        "sweep: links to nothing are left out of the copies, with a note: " + sweep.output);
    Outcome const bench = Run("bench --updates 1 --threads 1" + at);
    Check(bench.code == 0, "bench: a link to nothing does not stop it: " + bench.output);
    Outcome const searched = Run("tune --budget-updates 1 --seeds 2 --parallel 4" + at);
    Check(searched.code == 0, "tune: a link to nothing does not stop it: " + searched.output);

    fs::create_symlink(root / "nowhere" / "curriculum.json", project / "curriculum.json");
    Json manifest = ReadJson(project / "project.json");
    manifest["externalCurriculum"] = "curriculum.json";
    WriteJson(project / "project.json", manifest);
    WriteJson(spec, Json{{"schema", "ppokit.sweep/1"}, {"updates", 1}, {"seeds", {1}}, {"suite", "smoke"},
                        {"rank_by", "mean_return"}, {"output", "dangling-named.sweep"}});
    Outcome const refused = Run("sweep --spec \"" + spec.string() + "\"" + at);
    Check(refused.code == 1 && Contains(refused.output, "\"externalCurriculum\"") && Contains(refused.output, "link to nothing"),
        "sweep: a link to nothing that project.json names is refused, the key named: " + refused.output);
}

/**
 * @brief A search whose copy of the project is refused (here a journal that would lead out of
 *        it) leaves the former search whole: its summary and its runs.
 */
void RefusedSearchKeepsTheFormer(fs::path const& root)
{
    fs::path const project = MakeProject(root / "former-source", 100.0);
    WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
    std::string const at = " --project \"" + project.string() + "\"";
    Outcome const first = Run("tune --budget-updates 1 --seeds 2 --parallel 4" + at);
    fs::path const tune = project / "checkpoints" / "tune";
    Check(first.code == 0 && fs::exists(tune / "summary.json"), "tune: a first search: " + first.output);
    auto const former = Snapshot(tune);
    Json manifest = ReadJson(project / "project.json");
    manifest["journal"] = "../escape/metrics.jsonl";
    WriteJson(project / "project.json", manifest);
    Outcome const refused = Run("tune --budget-updates 1 --seeds 2" + at);
    Check(refused.code == 1 && Contains(refused.output, "\"journal\"") && Snapshot(tune) == former
            && !fs::exists(tune / "base.partial"),
        "tune: a search whose copy is refused leaves the former search as it was: " + refused.output);
}

/**
 * @brief A run that the system ends (here the environment of every second seed kills its own
 *        training, as a kill for lack of memory would) is no result of its candidate's
 *        settings: the search stops with a clear error instead of ranking the candidates on it.
 */
void InfrastructureFailuresStopTheSearch(fs::path const& root)
{
    fs::path const project = MakeProject(root / "killed-source", 100.0);
    WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
    // Seeds 1 and 2 of training.json: their environments take seeds 2 and 3.
    std::ofstream(project / "kill-seed.fixture") << 3;
    std::string const at = " --project \"" + project.string() + "\"";
    Outcome const searched = Run("tune --budget-updates 1 --seeds 2 --parallel 2" + at);
    fs::path const summary = project / "checkpoints" / "tune" / "summary.json";
    Json const document = fs::exists(summary) ? ReadJson(summary) : Json::object();
    Check(searched.code == 1 && Contains(searched.output, "ended by the system") && Contains(searched.output, "search stops")
            && document.value("state", "") == "running" && document.value("rungs", Json::array()).empty(),
        "tune: a run killed by the system stops the search, its rung unranked: " + searched.output);
}

} // namespace run_tests
