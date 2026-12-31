// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Probes, replays, timelines and X-ray files written by `ppokit-run`.
 */
#include "integration/ppokit_run/support.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <future>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "ppokit/artifacts/artifact.hpp"
#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/editor/evaluation_replay.hpp"
#include "ppokit/editor/process.hpp"
#include "ppokit/runtime/run_log.hpp"
#include "ppokit/view/replay.hpp"
#include "ppokit/view/xray.hpp"

namespace run_tests {

/**
 * @brief eval --replay records the world groups of every step of the campaign beside its
 *        report; without the option nothing is written, and a task without world is refused.
 */
void EvaluationReplay(fs::path const& root)
{
    fs::path const project = MakeProject(root / "replay", 100.0);
    WriteSuite(project, "smoke", ">= 0", 1000);
    std::string const at = " --project \"" + project.string() + "\"";
    Check(Run("train --fresh --updates 2" + at).code == 0, "the reach project trains");
    fs::path const file = project / "checkpoints" / "evaluation_smoke.ppkr";
    Outcome const plain = Run("eval --suite smoke" + at);
    Check((plain.code == 0 || plain.code == 3) && !fs::exists(file), "without --replay no replay is written");
    Outcome const recorded = Run("eval --suite smoke --replay" + at);
    Check((recorded.code == 0 || recorded.code == 3) && Contains(recorded.output, "Replay of")
            && fs::exists(file),
        "eval --replay writes the replay beside the report: " + recorded.output);
    if (fs::exists(file))
    {
        std::vector<ppokit::view::ReplayFrame> const frames = ppokit::view::ReadReplay(file);
        fs::path const path = project / "checkpoints" / "evaluation_smoke.json";
        Json const report = ReadJson(path);
        auto const digest = ppokit::artifacts::Sha256OfFile(path);
        auto const policy = report.at("policy_sha256").get<std::string>();
        auto const problem = [&](std::string const& model) {
            return ppokit::editor::EvaluationReplayProblem(path, digest, model);
        };
        Check(problem(policy).empty(), "Watch accepts the recording of this exact campaign");
        auto const opened = ppokit::schema::LoadProject(project);
        auto const record = ppokit::editor::EvaluationRecordingArguments(opened, "smoke", digest);
        Check(std::find(record.begin(), record.end(), "--replay") != record.end()
                && record.back() == opened.Policy().u8string(), "Record plays the same policy file");
        WriteSuite(project, "smoke", ">= 0.9", 1000);
        bool refused = false;
        try { (void)ppokit::editor::EvaluationRecordingArguments(opened, "smoke", digest); }
        catch (std::runtime_error const& error) { refused = Contains(error.what(), "suite"); }
        Check(refused && ppokit::artifacts::Sha256OfFile(path) == digest, "a changed suite cannot replace the report");
        Check(!problem(std::string(64, '0')).empty(), "Watch refuses another model");
        Check(!ppokit::editor::EvaluationReplayProblem(path, "older report", policy).empty(),
            "Watch refuses a report replaced since the list was drawn");
        std::size_t steps = 0;
        for (Json const& episode : report.at("episodes")) steps += episode.at("length").get<std::size_t>();
        std::size_t const episodes = report.at("episodes").size();
        Check(!frames.empty() && frames.size() == steps + episodes,
            "the replay holds the first state and every step of every episode");
        Check(frames.front().episode == 0 && frames.front().step == 0 && frames.back().episode == episodes - 1,
            "frames name their episode and their step");
        std::vector<unsigned char> bytes;
        frames.back().Unpack(bytes);
        auto const frame = ppokit::view::ReadFrame(bytes.data(), bytes.size());
        Check(frame && frame->agents == 1 && frame->ports.size() == 2 && frame->ports[0].name == "agent"
                && frame->ports[1].name == "target" && frame->ports[1].size == 2,
            "a frame carries the world groups of task.json under their names");
        std::ofstream(file, std::ios::binary | std::ios::app) << "another recording";
        Check(!problem(policy).empty(), "Watch refuses a different replay with the right filename");
        fs::remove(file);
        Check(!problem(policy).empty(), "Watch offers to record a missing replay");
    }
    Outcome const elsewhere = Run("play --episodes 1 --replay" + at);
    Check(elsewhere.code == 2 && Contains(elsewhere.output, "--replay applies only to eval"),
        "--replay is an option of eval: " + elsewhere.output);
    // The team_line task declares no world: there is nothing to record.
    fs::path const team = MakeTeamProject(root / "replay_without_world", 3);
    std::string const teamAt = " --project \"" + team.string() + "\"";
    Check(Run("train --fresh --updates 2" + teamAt).code == 0, "the team project trains");
    Outcome const noWorld = Run("eval --replay" + teamAt);
    Check(noWorld.code == 2 && Contains(noWorld.output, "this task declares none"),
        "a task without world section cannot be replayed: " + noWorld.output);
}

/**
 * @brief A recording that is stopped or killed leaves the former replay, its X-ray and its report
 *        as they were; the next one takes their place and removes what a killed one left.
 */
void InterruptedRecordingKeepsTheFormer(fs::path const& root)
{
    fs::path const project = MakeProject(root / "interrupted-recording", 100.0);
    WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
    std::string const at = " --project \"" + project.string() + "\"";
    fs::path const folder = project / "checkpoints";
    Outcome const trained = Run("train --fresh --updates 2" + at);
    Outcome const recorded = Run("eval --suite smoke --replay --xray" + at);
    std::map<std::string, std::string> const former = Fingerprint(folder);
    Check(trained.code == 0 && recorded.code == 0 && former.count("evaluation_smoke.ppkr") == 1
            && former.count("evaluation_smoke.xray") == 1,
        "a replay and its X-ray are recorded: " + trained.output + recorded.output);

    // As the studio does it, in a campaign too long to end by itself: the pause tells that it plays.
    Json longer = ReadJson(project / "eval" / "smoke.json");
    longer["episodes"] = 100000;
    WriteJson(project / "eval" / "smoke.json", longer);
    auto const interrupt = [&](bool killed) {
        ppokit::ipc::Supervisor supervisor;
        ppokit::editor::Process process;
        process.Start(Runner(), {"eval", "--suite", "smoke", "--replay", "--xray", "--project", project.string(),
            "--control", supervisor.Endpoint()}, project);
        supervisor.Request(ppokit::ipc::Command::Pause);
        bool const paused = PollUntil(supervisor,
            [&] { return supervisor.LastState() == ppokit::ipc::State::Paused; }, std::chrono::seconds(60));
        if (killed) process.Kill();
        else supervisor.Request(ppokit::ipc::Command::Stop);
        bool const ended = PollUntil(supervisor, [&] { return !process.Running(); }, std::chrono::seconds(60));
        std::string output;
        for (std::string const& line : process.TakeLines()) output += line + "\n";
        Check(paused && ended && !Contains(output, "Replay of"), "the recording is interrupted: " + output);
    };
    interrupt(false);
    Check(Fingerprint(folder) == former, "a recording that is stopped leaves the former one, and no file of its own");
    interrupt(true);
    std::map<std::string, std::string> const left = Fingerprint(folder);
    Check(std::all_of(former.begin(), former.end(),
              [&](auto const& file) { return left.count(file.first) == 1 && left.at(file.first) == file.second; }),
        "a recording that is killed leaves the former one");
    WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
    Outcome const again = Run("eval --suite smoke --replay --xray" + at);
    Check(again.code == 0 && Fingerprint(folder) == former,
        "the next recording takes the place of the former one and removes what the killed one left: " + again.output);
}

/** @brief Single-agent graph probes are opt-in per invocation and use absolute update numbers. */
void SingleAgentProbes(fs::path const& root)
{
    auto fixture = [&](char const* name) {
        auto const project = MakeProject(root / name, 100.0);
        auto training = ReadJson(project / "training.json");
        training["ppo"]["rollout_steps"] = 32;
        training["ppo"]["minibatch"] = 16;
        training["probes"]["every"] = 1; // A legacy configuration alone must not enable new journal events.
        WriteJson(project / "training.json", training);
        return project;
    };
    auto const plain = fixture("probes-off");
    auto const sampled = fixture("probes-on");
    auto const at = [](fs::path const& project) { return " --project \"" + project.string() + "\""; };
    auto const runPair = [&](std::string const& args, std::string const& option) {
        auto const reference = Run("train " + args + at(plain));
        auto const measured = Run("train " + args + option + at(sampled));
        Check(reference.code == 0 && measured.code == 0,
            "paired probe training " + args + ": " + reference.output + measured.output);
        return reference.code == 0 && measured.code == 0;
    };
    auto const journal = [](fs::path const& project) {
        return ppokit::runtime::LoadRunLog(project / "checkpoints" / "metrics.jsonl");
    };
    if (!runPair("--fresh --updates 3", " --probe-every 2")) return;
    Check(journal(sampled).probes.size() == 2, "one pair of probe records after three updates");
    if (!runPair("--resume --updates 1", " --probe-every 2")) return;
    auto const log = journal(sampled);
    Check(log.updates.size() == 4 && log.probes.size() == 4, "resuming adds one pair at update four");
    for (std::size_t i = 0; i < log.probes.size(); ++i)
    {
        auto const& record = log.probes[i];
        Check(record.update == 2 * (1 + i / 2) && record.network == (i % 2 == 0 ? "actor" : "critic")
                && std::any_of(record.blocks.begin(), record.blocks.end(), [](auto const& block) {
                       return block.samples > 0 && std::isfinite(block.deviation) && block.deviation > 0.0
                           && block.hasGradient && std::isfinite(block.gradientNorm) && block.gradientNorm > 0.0;
                   }),
            "scheduled actor and critic records contain measured outputs and parameter gradients");
    }
    if (!runPair("--resume --updates 2", "")) return;
    auto const disabled = journal(sampled);
    Check(disabled.updates.size() == 6 && disabled.probes.size() == 4 && journal(plain).probes.empty(),
        "omitting the option preserves past records and disables further single-agent probes");
    for (char const* file : {"latest.ppokit", "policy.ppokit"})
    {
        Check(CheckpointWithoutDate(plain / "checkpoints" / file) == CheckpointWithoutDate(sampled / "checkpoints" / file),
            std::string("probes preserve the resumed checkpoint: ") + file);
    }
    auto const before = Fingerprint(sampled / "checkpoints");
    for (std::string const value : {"", " 0", " -1", " 2junk", " 4294967296"})
    {
        auto const result = Run("train --fresh --updates 1" + at(sampled) + " --probe-every" + value);
        Check(result.code == 2 && Contains(result.output, "--probe-every"),
            "invalid probe interval is a usage error: " + value + " / " + result.output);
    }
    auto const wrongCommand = Run("play --episodes 1 --probe-every 1" + at(sampled));
    Check(wrongCommand.code == 2 && Contains(wrongCommand.output, "--probe-every"), "only train accepts a probe interval");
    auto const upper = Run("train --updates 1 --probe-every 4294967295" + at(root / "absent-probe-project"));
    Check(upper.code == 1, "the largest uint32 interval passes parsing and reaches project loading: " + upper.output);
    Check(Fingerprint(sampled / "checkpoints") == before && Archives(sampled).empty(),
        "invalid probe intervals leave the run untouched");
}

namespace {

/** @brief The sentence of the report on the evaluation X-ray, as report.html of `project` holds it. */
std::string XraySentenceOfTheReport(fs::path const& project)
{
    Outcome const report = Run("report --project \"" + project.string() + "\"");
    std::string const page = ReadText(project / "checkpoints" / "report.html");
    std::size_t const start = page.find("X-ray");
    Check(report.code == 0 && start != std::string::npos, "the report speaks of the X-ray: " + report.output);
    return start == std::string::npos ? std::string() : page.substr(start, page.find('<', start) - start);
}

} // namespace

/**
 * @brief The report says how to record a missing evaluation X-ray with a command for this very
 *        project (one of its suites) that names no folder of this machine, since the page is shared:
 *        run as written in the project folder, it records what the audit then looks at.
 */
void XrayCommandIsTheOneOfTheProject(fs::path const& root)
{
    fs::path const project = MakeProject(root / "xray command", 100.0);
    WriteSuite(project, "extra", ">= 0", 0, {}, false);
    WriteSuite(project, "smoke", ">= 0", 1);
    // "extra" comes first in eval/ but runs on demand only: the suite of the training is the one to record.
    Json extra = ReadJson(project / "eval" / "extra.json");
    extra.erase("during_training");
    WriteJson(project / "eval" / "extra.json", extra);
    std::string const at = " --project \"" + project.string() + "\"";
    Check(Run("train --updates 1" + at).code == 0, "the project of the X-ray command trains");
    std::string const missing = XraySentenceOfTheReport(project);
    std::string const command = "eval --project . --suite smoke --model LATEST --replay --xray";
    Check(Contains(missing, "To record one, in the project folder: ppokit-run " + command) && !Contains(missing, "DIR")
            && !Contains(missing, "NAME"),
        "the command to record the X-ray is whole, with a suite of the project: " + missing);
    Check(!Contains(ReadText(project / "checkpoints" / "report.html"), root.string()),
        "the page, which is shared, names no folder of this machine");
    fs::path const before = fs::current_path();
    fs::current_path(project);
    Outcome const recorded = Run(command);
    fs::current_path(before);
    Check(recorded.code == 0 && fs::exists(project / "checkpoints" / "evaluation_smoke.xray"),
        "run as written in the project folder, the command records the X-ray: " + recorded.output);
    // The action of this task is continuous, which the audit does not replay: recording again would
    // change nothing, so the answer is the reason and no longer the command.
    std::string const after = XraySentenceOfTheReport(project);
    Check(Contains(after, "X-ray unavailable: this check requires one agent") && !Contains(after, "To record"),
        "once recorded, the X-ray of a task the audit cannot replay says why: " + after);
}

namespace {

/** @brief A JSON value with its keys sorted, to compare documents written with different key orders. */
nlohmann::json Sorted(Json const& value)
{
    return nlohmann::json::parse(value.dump());
}

/**
 * @brief What `timeline` must give for a suite: the same files when run twice, and for the
 *        snapshot of the published update the score `eval` gives the LATEST policy.
 * @param updates Updates of the snapshots the timeline must list.
 * @return The timeline document (empty when the command failed).
 */
Json CheckTimeline(fs::path const& project, std::vector<std::uint64_t> const& updates, std::string const& what)
{
    std::string const at = " --project \"" + project.string() + "\"";
    fs::path const folder = project / "checkpoints" / "timeline" / "smoke";
    Outcome const built = Run("timeline --suite smoke --episodes 2" + at);
    Check(built.code == 0 && Contains(built.output, (folder / "timeline.json").string()),
        what + ": timeline plays every snapshot and prints its file: " + built.output);
    if (built.code != 0) return {};
    std::map<std::string, std::string> const first = Fingerprint(folder);
    Outcome const again = Run("timeline --suite smoke --episodes 2" + at);
    Check(again.code == 0 && Fingerprint(folder) == first, what + ": timeline run twice gives identical files");
    Check(!fs::exists(project / "checkpoints" / "evaluation_smoke.json") && !fs::exists(project / "checkpoints" / "best"),
        what + ": timeline writes no evaluation report and no BEST");

    Json const timeline = ReadJson(folder / "timeline.json");
    std::vector<std::uint64_t> listed;
    for (Json const& snapshot : timeline.at("snapshots")) listed.push_back(snapshot.at("update").get<std::uint64_t>());
    Check(timeline.at("schema") == "ppokit.timeline/1" && timeline.at("suite") == "smoke"
            && timeline.at("suite_sha256").get<std::string>().size() == 64 && timeline.contains("task_contract")
            && timeline.at("recorded_episodes") == 2 && listed == updates,
        what + ": timeline.json is the documented schema and lists the snapshots of the history");

    // The newest snapshot is the published update: eval of the LATEST policy scores the same.
    Outcome const evaluated = Run("eval --suite smoke" + at);
    Check(evaluated.code == 0 || evaluated.code == 3, what + ": eval runs: " + evaluated.output);
    Json const evaluation = ReadJson(project / "checkpoints" / "evaluation_smoke.json");
    Json const& newest = timeline.at("snapshots").back();
    Check(evaluation.at("update") == newest.at("update")
            && Sorted(newest.at("report").at("metrics")) == Sorted(evaluation.at("metrics"))
            && Sorted(newest.at("report").at("episodes")) == Sorted(evaluation.at("episodes"))
            && Sorted(newest.at("report").at("aggregates")) == Sorted(evaluation.at("aggregates"))
            && newest.at("report").at("episodes").size() == evaluation.at("episodes").size()
            && newest.at("mean_return") == evaluation.at("metrics").at("mean_return")
            && newest.at("mean_length") == evaluation.at("metrics").at("mean_length")
            && newest.at("passed") == evaluation.at("passed"),
        what + ": the newest snapshot's score is the score eval gives the LATEST policy");
    fs::remove(project / "checkpoints" / "evaluation_smoke.json");
    return timeline;
}

} // namespace

/**
 * @brief The learning history (train --history-every) changes nothing of the training, and
 *        `timeline` replays its snapshots on the same seeded episodes (single agent, PPO).
 */
void HistoryAndTimeline(fs::path const& root)
{
    fs::path const plain = MakeProject(root / "history-plain", 100.0);
    fs::path const kept = MakeProject(root / "history-kept", 100.0);
    for (fs::path const& project : {plain, kept}) WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
    std::string const atPlain = " --project \"" + plain.string() + "\"";
    std::string const at = " --project \"" + kept.string() + "\"";
    fs::path const history = kept / "checkpoints" / "history";

    Outcome const without = Run("train --fresh --updates 6" + atPlain);
    Outcome const with = Run("train --fresh --updates 6 --history-every 2 --history-keep 3" + at);
    Check(without.code == 0 && with.code == 0, "the reach project trains with and without a history: " + with.output);
    Check(SameRun(plain, kept), "the history changes no weight, optimizer, generator, state or journal value");
    Check(CheckpointBody(plain / "checkpoints" / "latest.ppokit") == CheckpointBody(kept / "checkpoints" / "latest.ppokit")
            && CheckpointBody(plain / "checkpoints" / "policy.ppokit")
                == CheckpointBody(kept / "checkpoints" / "policy.ppokit"),
        "the payloads of the training checkpoint and of the policy are the same bytes");
    Check(!fs::exists(plain / "checkpoints" / "history"), "without --history-every no history is written");

    // Snapshots at updates 0, 2, 4 and 6, three kept: 4 has the closest neighbours and goes.
    Check(HistoryUpdates(kept) == std::vector<std::uint64_t>{0, 2, 6}, "the history keeps update 0 and thins to its limit");
    Json const index = ReadJson(history / "index.json");
    Check(index.at("schema") == "ppokit.history/1" && index.at("every") == 2 && index.at("keep") == 3
            && index.at("snapshots").back().at("policy_sha256")
                == ppokit::artifacts::Sha256OfFile(history / "00000006" / "policy.ppokit"),
        "the index records the run's settings and the digest of each policy");
    std::size_t entries = 0;
    for (fs::directory_entry const& entry : fs::directory_iterator(history))
    {
        (void)entry;
        ++entries;
    }
    Check(entries == 4 && !fs::exists(history / "00000004"), "the history folder holds three snapshots and the index");
    auto const header = ppokit::artifacts::ReadArtifactHeader(history / "00000006" / "policy.ppokit");
    Check(header.updates == 6 && ppokit::artifacts::ReadArtifactHeader(history / "00000000" / "policy.ppokit").updates == 0
            && CheckpointWithoutDate(history / "00000006" / "policy.ppokit")
                == CheckpointWithoutDate(kept / "checkpoints" / "policy.ppokit"),
        "a snapshot is the policy artifact of its update; the newest is the published policy");
    Json const generation = ReadJson(kept / "checkpoints" / "generation.json");
    Json const context = ReadJson(history / "00000006" / "context.json");
    Check(context.at("state") == generation.at("state") && context.at("reward_weights") == generation.at("reward_weights"),
        "its context is the state and the reward weights published with that update");

    Json const timeline = CheckTimeline(kept, {0, 2, 6}, "reach");
    if (timeline.is_null()) return;
    fs::path const folder = kept / "checkpoints" / "timeline" / "smoke";
    Json const& second = timeline.at("snapshots").at(1);
    Check(second.at("replay") == "00000002.ppkr" && fs::exists(folder / "00000002.ppkr")
            && fs::exists(folder / "00000000.ppkr") && fs::exists(folder / "00000006.ppkr"),
        "each snapshot has its replay, named after its update");
    std::vector<ppokit::view::ReplayFrame> const frames = ppokit::view::ReadReplay(folder / "00000002.ppkr");
    std::size_t const recordedSteps = second.at("report").at("episodes").at(0).at("length").get<std::size_t>()
        + second.at("report").at("episodes").at(1).at("length").get<std::size_t>();
    Check(second.at("report").at("episodes").size() == 6 && !frames.empty() && frames.back().episode == 1
            && frames.size() == recordedSteps + 2,
        "the score covers the whole suite, the replay its first two episodes");

    // A snapshot is an ordinary policy with its context: eval plays it as timeline did.
    Outcome const single = Run("eval --suite smoke --policy checkpoints/history/00000002/policy.ppokit --environment-state \""
        + (history / "00000002" / "context.json").string() + "\"" + at);
    Check(single.code == 0 || single.code == 3, "eval plays a snapshot of the history: " + single.output);
    if (single.code == 0 || single.code == 3)
    {
        Json const evaluation = ReadJson(kept / "checkpoints" / "evaluation_smoke.json");
        Check(Sorted(evaluation.at("metrics")) == Sorted(second.at("report").at("metrics"))
                && Sorted(evaluation.at("episodes")) == Sorted(second.at("report").at("episodes")),
            "eval of a snapshot with its context gives the score of the timeline");
    }

    // A resumed run goes on, still identical to the run without history.
    Outcome const resumedPlain = Run("train --resume --updates 2" + atPlain);
    Outcome const resumed = Run("train --resume --updates 2 --history-every 2 --history-keep 3" + at);
    Check(resumedPlain.code == 0 && resumed.code == 0 && SameRun(plain, kept),
        "a resumed run is the same with a history: " + resumed.output);
    Check(HistoryUpdates(kept) == std::vector<std::uint64_t>{0, 2, 8}, "the history goes on across sessions");
    Outcome const refreshed = Run("timeline --suite smoke" + at);
    Check(refreshed.code == 0 && !fs::exists(folder / "00000006.ppkr") && fs::exists(folder / "00000008.ppkr")
            && ReadJson(folder / "timeline.json").at("recorded_episodes") == 1,
        "a timeline rebuilt after thinning drops the replays of the snapshots removed; one episode by default");

    // A rebuild that fails half-way (the context of its last snapshot no longer reads, after
    // the replays of the first two were recorded again with two episodes) publishes nothing:
    // the former timeline.json, replays and X-rays stay together, and nothing is left staged.
    std::map<std::string, std::string> const published = Fingerprint(folder);
    fs::path const lastContext = history / "00000008" / "context.json";
    std::string const context8 = ReadText(lastContext);
    std::ofstream(lastContext, std::ios::binary | std::ios::trunc) << "{ cut";
    Outcome const failedBuild = Run("timeline --suite smoke --episodes 2" + at);
    std::ofstream(lastContext, std::ios::binary | std::ios::trunc) << context8;
    std::vector<std::string> timelineFolders;
    for (fs::directory_entry const& entry : fs::directory_iterator(kept / "checkpoints" / "timeline"))
        timelineFolders.push_back(entry.path().filename().string());
    Check(failedBuild.code == 1 && Fingerprint(folder) == published
            && timelineFolders == std::vector<std::string>{"smoke"},
        "a timeline build that fails leaves the former timeline whole: " + failedBuild.output);
    // A build interrupted outright (Ctrl+C) leaves its staging folder: the next build sweeps it.
    fs::create_directories(kept / "checkpoints" / "timeline" / ".stage-smoke");
    std::ofstream(kept / "checkpoints" / "timeline" / ".stage-smoke" / "00000000.ppkr", std::ios::binary) << "cut";
    Check(Run("timeline --suite smoke" + at).code == 0 && Fingerprint(folder) == published
            && !fs::exists(kept / "checkpoints" / "timeline" / ".stage-smoke"),
        "the next build removes what an interrupted one left, and publishes the same files");

    // A run killed after a snapshot beyond its last checkpoint left it: a resume without
    // --history-every drops it, since that trajectory no longer exists.
    fs::copy(history / "00000008", history / "00000012", fs::copy_options::recursive);
    Outcome const withoutHistory = Run("train --resume --updates 1" + at);
    Check(withoutHistory.code == 0 && HistoryUpdates(kept) == std::vector<std::uint64_t>{0, 2, 8}
            && !fs::exists(history / "00000012") && ReadJson(history / "index.json").at("snapshots").size() == 3,
        "a resume without --history-every drops the snapshots beyond its checkpoint: " + withoutHistory.output);

    // The history is a convenience: a resume that cannot tidy it (its index cannot be written
    // here; a folder held on Windows) says so and trains on.
    fs::copy(history / "00000008", history / "00000012", fs::copy_options::recursive);
    fs::remove(history / "index.json");
    fs::create_directories(history / "index.json");
    Outcome const untidy = Run("train --resume --updates 1" + at);
    fs::remove_all(history / "index.json");
    Check(untidy.code == 0 && Contains(untidy.output, "The learning history could not be tidied")
            && Contains(untidy.output, "update 10/10"),
        "a resume whose history cannot be tidied reports it and trains: " + untidy.output);

    // Options and commands that do not apply.
    Outcome const none = Run("timeline" + atPlain);
    Check(none.code == 1 && Contains(none.output, "--history-every"), "timeline without a history says how to keep one: " + none.output);
    Check(Run("eval --history-every 2" + at).code == 2 && Run("train --history-keep 4" + at).code == 2
            && Run("train --history-every 2 --history-keep 1" + at).code == 2 && Run("train --history-every 0" + at).code == 2,
        "the history options are checked");

    // A fresh run starts its own history: the former one is archived with its run.
    Outcome const fresh = Run("train --fresh --updates 2 --history-every 1" + at);
    Check(fresh.code == 0 && HistoryUpdates(kept) == std::vector<std::uint64_t>{0, 1, 2}
            && !fs::exists(kept / "checkpoints" / "timeline"),
        "a fresh run starts a new history and leaves no timeline of the former run: " + fresh.output);
    std::vector<fs::path> const archives = Archives(kept);
    Check(!archives.empty() && fs::exists(archives.back() / "history" / "00000008" / "policy.ppokit")
            && fs::exists(archives.back() / "timeline" / "smoke" / "timeline.json"),
        "the former history and its timeline are archived with the former run");
}

/**
 * @brief timeline and a training run never work on a project together: the training thins
 *        the history timeline reads. timeline is refused while a training holds the project,
 *        leaves no timeline behind, and works once the training has stopped.
 */
void TimelineWaitsForTheTraining(fs::path const& root)
{
    fs::path const project = MakeProject(root / "timeline-during-training", 100.0);
    WriteSuite(project, "smoke", ">= 0", 100000, {}, false);
    std::string const at = " --project \"" + project.string() + "\"";
    ppokit::ipc::Supervisor supervisor;
    auto training = std::async(std::launch::async, [&] {
        return Run("train --fresh --updates 100000 --history-every 1 --history-keep 2 --control " + supervisor.Endpoint() + at);
    });
    bool const running = PollUntil(supervisor, [&] { return supervisor.Connected() && JournaledUpdates(project) >= 3; },
        std::chrono::seconds(60));
    Check(running, "a training that thins its history at every update is running");
    Outcome const during = Run("timeline --suite smoke" + at);
    Check(during.code == 1 && Contains(during.output, "a training run holds this project")
            && Contains(during.output, "once it has stopped")
            && !fs::exists(project / "checkpoints" / "timeline"),
        "timeline is refused while a training run holds the project: " + during.output);
    supervisor.Request(ppokit::ipc::Command::Stop);
    Check(PollUntil(supervisor, [&] { return training.wait_for(std::chrono::seconds(0)) == std::future_status::ready; },
              std::chrono::seconds(60)),
        "the training stops");
    Outcome const trained = training.get();
    Check(trained.code == 0 && !Contains(trained.output, "was not kept"),
        "the refused timeline disturbed no snapshot of the training: " + trained.output);
    Outcome const after = Run("timeline --suite smoke" + at);
    Check(after.code == 0 && fs::exists(project / "checkpoints" / "timeline" / "smoke" / "timeline.json")
            && ReadJson(project / "checkpoints" / "timeline" / "smoke" / "timeline.json").at("snapshots").size() == 2,
        "once the training has stopped, timeline plays the snapshots it kept: " + after.output);
}

/** @brief The same for a team (MAPPO, PPOKit graph networks): its task has no world, so no replay. */
void TeamHistoryAndTimeline(fs::path const& root)
{
    fs::path const plain = MakeTeamGraphProject(root / "team-history-plain", 2);
    fs::path const kept = MakeTeamGraphProject(root / "team-history-kept", 2);
    for (fs::path const& project : {plain, kept}) WriteSuite(project, "smoke", ">= 0", 1000, {}, false);
    Outcome const without = Run("train --fresh --updates 6 --project \"" + plain.string() + "\"");
    Outcome const with = Run("train --fresh --updates 6 --history-every 3 --project \"" + kept.string() + "\"");
    Check(without.code == 0 && with.code == 0, "the team trains with and without a history: " + with.output);
    Check(SameRun(plain, kept), "a team's history changes no weight, optimizer, generator, state or journal value");
    Check(CheckpointBody(plain / "checkpoints" / "latest.ppokit") == CheckpointBody(kept / "checkpoints" / "latest.ppokit")
            && CheckpointBody(plain / "checkpoints" / "policy.ppokit")
                == CheckpointBody(kept / "checkpoints" / "policy.ppokit"),
        "the payloads of the team's training checkpoint and policy are the same bytes");
    Check(HistoryUpdates(kept) == std::vector<std::uint64_t>{0, 3, 6}, "a team's history keeps its snapshots");
    Check(CheckpointWithoutDate(kept / "checkpoints" / "history" / "00000006" / "policy.ppokit")
            == CheckpointWithoutDate(kept / "checkpoints" / "policy.ppokit"),
        "the newest snapshot of a team is its published policy");
    Json const timeline = CheckTimeline(kept, {0, 3, 6}, "team");
    if (timeline.is_null()) return;
    Check(timeline.at("snapshots").at(0).at("replay").is_null()
            && !fs::exists(kept / "checkpoints" / "timeline" / "smoke" / "00000000.ppkr"),
        "a task without a world has scores and no replay");
}

namespace {

/** @brief The world group the team_line environments built with a world publish: each agent's position. */
Json TeamLineWorld()
{
    return Json{{"place", {{"fields", {"position"}}}}};
}

/** @brief Gives a project another environment library and a world section in its task.json. */
void GiveWorld(fs::path const& project, std::string const& environment, Json const& world)
{
    Json task = ReadJson(project / "task.json");
    task["world"] = world;
    WriteJson(project / "task.json", task);
    Json manifest = ReadJson(project / "project.json");
    manifest["libraries"]["environment"] = environment;
    WriteJson(project / "project.json", manifest);
}

/** @brief A suite "smoke" of two seeds and two episodes each, with one gate that always passes. */
void WriteSmokeSuite(fs::path const& project, std::string const& metric)
{
    Json suite;
    suite["schema"] = "ppokit.eval/1";
    suite["suite"] = "smoke";
    suite["seeds"] = {{"first", 301}, {"count", 2}};
    suite["episodes"] = 2;
    suite["gates"] = {{metric, ">= 0"}};
    fs::create_directories(project / "eval");
    WriteJson(project / "eval" / "smoke.json", suite);
}

/** @brief The pong game (a categorical action) with the environment that publishes a world. */
fs::path MakePongProject(fs::path const& folder)
{
    fs::path const pong(PPOKIT_PONG_DIR);
    fs::create_directories(folder);
    for (char const* file : {"task.json", "network.json", "training.json"})
        fs::copy_file(pong / file, folder / file, fs::copy_options::overwrite_existing);
    Json project;
    project["schema"] = "ppokit.project/1";
    project["name"] = "pong_xray";
    project["libraries"] = {{"environment", PPOKIT_PONG_WORLD_ENVIRONMENT}, {"network", PPOKIT_REACH_NETWORK}};
    project["program"] = {{"executable", "ppokit-run"}, {"train", {"train", "--project", "{project}"}},
        {"evaluate", {"eval", "--project", "{project}"}}, {"inference", {"play", "--project", "{project}"}}};
    WriteJson(folder / "project.json", project);
    GiveWorld(folder, PPOKIT_PONG_WORLD_ENVIRONMENT,
        Json{{"ball", {{"fields", {"world_ball_x", "world_ball_y", "world_ball_vx", "world_ball_vy"}}}},
            {"paddle", {{"fields", {"world_paddle_x"}}}}});
    WriteSmokeSuite(folder, "success.rate");
    return folder;
}

/**
 * @brief eval --replay --xray on a trained project: the X-ray is verified, has one record per
 *        replay frame, is the same bytes when recorded twice, and changes neither the replay
 *        nor the evaluation report.
 * @param project Trained project with a suite "smoke" and a world.
 * @param what Name of the project in the messages.
 * @return The X-ray read back; without records when the evaluation failed.
 */
ppokit::view::Xray CheckEvaluationXray(fs::path const& project, std::string const& what)
{
    std::string const at = " --project \"" + project.string() + "\"";
    fs::path const replay = project / "checkpoints" / "evaluation_smoke.ppkr";
    fs::path const report = project / "checkpoints" / "evaluation_smoke.json";
    fs::path const sidecar = project / "checkpoints" / "evaluation_smoke.xray";
    Outcome const plain = Run("eval --suite smoke --replay" + at);
    Check(plain.code == 0 && fs::exists(replay) && !fs::exists(sidecar) && !Contains(plain.output, "X-ray"),
        what + ": without --xray no X-ray is written: " + plain.output);
    std::string const plainReplay = ReadText(replay);
    std::string const plainReport = ReadText(report);

    Outcome const first = Run("eval --suite smoke --replay --xray" + at);
    Check(first.code == 0 && fs::exists(sidecar) && Contains(first.output, "records (verified)")
            && Contains(first.output, sidecar.string()),
        what + ": eval --replay --xray writes the X-ray beside the replay: " + first.output);
    if (first.code != 0 || !fs::exists(sidecar)) return {};
    Check(ReadText(replay) == plainReplay && ReadText(report) == plainReport,
        what + ": the replay and the evaluation report are the same bytes with and without --xray");
    std::string const firstBytes = ReadText(sidecar);
    Outcome const second = Run("eval --suite smoke --replay --xray" + at);
    Check(second.code == 0 && ReadText(sidecar) == firstBytes && ReadText(replay) == plainReplay
            && ReadText(report) == plainReport,
        what + ": recorded twice, the X-ray is the same bytes");

    ppokit::view::Xray const xray = ppokit::view::ReadXray(sidecar);
    std::size_t const frames = ppokit::view::ReadReplay(replay).size();
    Check(xray.header.verified, what + ": the shadow played, bit for bit, the actions of the network library");
    Check(frames != 0 && xray.records.size() == frames, what + ": the X-ray has one record per replay frame");
    Check(xray.header.policySha256 == ReadJson(report).at("policy_sha256").get<std::string>(),
        what + ": the X-ray names the policy of the report");
    return xray;
}

/** @brief Shift the recorded paddle input without writing to the project or trusting a different policy. */
void CheckPongShift(fs::path const& project, ppokit::view::Xray const& xray)
{
    fs::path const folder = project / "checkpoints";
    fs::path const source = folder / "evaluation_smoke.xray";
    fs::path const mismatch = folder / "mismatched.xray";
    std::string bytes = ReadText(source);
    char& digit = bytes.at(bytes.find(xray.header.policySha256));
    digit = digit == '0' ? '1' : '0';
    std::ofstream(mismatch, std::ios::binary) << bytes;
    Check(ppokit::view::ReadXray(mismatch).header.policySha256 != xray.header.policySha256,
        "shift: the second recording is readable and differs only in the policy digest");

    auto command = [&](fs::path const& file) {
        return "xray-shift --project \"" + project.string() + "\" --policy \"" + (folder / "policy.ppokit").string()
            + "\" --xray-file \"" + file.string() + "\" --record 0 --coordinate 4 --delta 0.1 --lower -1";
    };
    auto const before = Fingerprint(project);
    std::string const base = command(source);
    Outcome const result = Run(base + " --upper 1");
    Json const report = Json::parse(result.output, nullptr, false);
    Check(result.code == 0 && report.is_object(), "shift: expected a JSON decision pair: " + result.output);
    if (report.is_object())
    {
        auto const& record = xray.records.front();
        float const* row = record.Row(xray.layout, 0);
        float const paddle = row[ppokit::view::XrayLayout::Observation + 4];
        auto const& original = report.at("original");
        auto const& shifted = report.at("shifted");
        Check(report.at("record") == 0 && report.at("coordinate") == 4 && report.at("episode") == record.episode
                && report.at("step") == record.step && original.at("input").get<float>() == paddle
                && shifted.at("input").get<float>() == paddle + 0.1F,
            "shift: zero-based decision and paddle coordinate, with the requested offset");
        auto const expected = ppokit::view::CategoricalProbabilities(row + xray.layout.CategoricalLogit(), nullptr, 3);
        auto const actual = original.at("probabilities").get<std::vector<double>>();
        auto const changed = shifted.at("probabilities").get<std::vector<double>>();
        Check(original.at("action") == row[xray.layout.Action()] && actual == expected,
            "shift: the reference action and distribution match the recording");
        auto const mode = std::distance(changed.begin(), std::max_element(changed.begin(), changed.end()));
        Check(changed.size() == 3 && std::abs(changed[0] + changed[1] + changed[2] - 1.0) < 1e-12
                && shifted.at("action") == mode,
            "shift: the reported action is a mode of the shifted distribution");
    }
    Outcome const relative = Run("xray-shift --project \"" + project.string()
        + "\" --policy checkpoints/policy.ppokit --xray-file checkpoints/evaluation_smoke.xray"
          " --record 0 --coordinate 4 --delta 0.1 --lower -1 --upper 1");
    Check(relative.code == 0 && relative.output == result.output, "shift: resolve files relative to the project");
    Check(Run(base).code == 2 && Run(base + " --upper 1 --record 0").code == 2,
        "shift: missing and duplicate arguments are usage errors");
    Outcome const outside = Run(base + " --upper 0.01");
    Check(outside.code == 1 && Contains(outside.output, "bounds"), "shift: the paddle must stay inside the bounds");
    Outcome const wrong = Run(command(mismatch) + " --upper 1");
    Check(wrong.code == 1 && Contains(wrong.output, "SHA-256"), "shift: refuse an unrelated policy digest");
    Check(Fingerprint(project) == before, "shift: accepted and rejected requests leave all project files unchanged");
    // An offline analyst need not have the DLLs of the project's observers.
    fs::path const offline = project.parent_path() / "offline-shift";
    fs::create_directories(offline);
    for (auto const* name : {"project.json", "task.json", "training.json"})
        fs::copy_file(project / name, offline / name, fs::copy_options::overwrite_existing);
    auto graph = ReadJson(project / "network.json");
    graph["components"] = {"uninstalled_observer"};
    WriteJson(offline / "network.json", graph);
    auto offlineCommand = base;
    offlineCommand.replace(offlineCommand.find(project.string()), project.string().size(), offline.string());
    Outcome const offlineResult = Run(offlineCommand + " --upper 1");
    Check(offlineResult.code == 0 && offlineResult.output == result.output,
        "shift: offline analysis opens no observer library: " + offlineResult.output);
    // Neither enters a decision: a recording outlives a change of training.json.
    auto training = ReadJson(offline / "training.json");
    training["ppo"]["gamma"] = 0.5;
    training["ppo"]["lambda"] = 0.25;
    WriteJson(offline / "training.json", training);
    Outcome const discounted = Run(offlineCommand + " --upper 1");
    Outcome const audited = Run("xray-audit --project \"" + offline.string() + "\" --policy \""
        + (folder / "policy.ppokit").string() + "\" --xray-file \"" + source.string() + "\"");
    Check(xray.header.gamma != 0.5 && xray.header.lambda != 0.25 && discounted.code == 0
            && discounted.output == result.output && audited.code == 0,
        "shift, audit: a recording is read after a change of gamma and lambda: " + discounted.output + audited.output);
}

/** @brief Audit every decision of a recorded Pong evaluation with the original policy. */
void CheckPongAudit(fs::path const& project, ppokit::view::Xray const& xray)
{
    fs::path const folder = project / "checkpoints";
    fs::path const source = folder / "evaluation_smoke.xray";
    fs::path const policy = folder / "policy.ppokit";
    fs::path const variants = project.parent_path() / "xray-audit-inputs";
    fs::create_directories(variants);
    auto const before = Fingerprint(project);
    std::string const base = "xray-audit --project \"" + project.string() + "\" --policy \"" + policy.string() + "\"";
    auto const command = [&](fs::path const& file) {
        return base + " --xray-file \"" + file.string() + "\"";
    };

    std::vector<std::size_t> actionCounts(3, 0);
    std::size_t lastDecision = 0;
    std::size_t decisions = 0;
    for (std::size_t index = 0; index < xray.records.size(); ++index)
    {
        auto const& record = xray.records[index];
        if (record.terminal) continue;
        auto const* row = record.Row(xray.layout, 0);
        ++actionCounts.at(static_cast<std::size_t>(row[xray.layout.Action()]));
        lastDecision = index;
        ++decisions;
    }
    Outcome const strict = Run(command(source) + " --require-critic-values");
    Check(strict.code != 0 && Contains(strict.output, "needs a team recording"),
        "audit: critic values cannot be required of a single agent: " + strict.output);
    Outcome const twice = Run(command(source) + " --require-critic-values --require-critic-values");
    Check(twice.code == 2 && Contains(twice.output, "duplicate xray-audit argument: --require-critic-values"),
        "audit: a repeated flag is named: " + twice.output);
    Check(decisions > 1 && xray.records.back().terminal,
        "audit: the fixture has a later decision and a terminal record to remove");
    Outcome const result = Run(command(source));
    Json const report = Json::parse(result.output, nullptr, false);
    Check(result.code == 0 && report.is_object(), "audit: expected a JSON report: " + result.output);
    if (report.is_object())
    {
        Check(report.at("records") == xray.records.size() && report.at("episodes") == xray.episodes.size()
                && report.at("decisions") == decisions && report.at("action_counts") == Json(actionCounts),
            "audit: counts match the recorded decisions, episodes and actions");
        Check(report.at("policy_sha256") == ppokit::artifacts::Sha256OfFile(policy)
                && report.at("task_contract").is_string() && report.at("task_contract") == xray.header.taskContract
                && report.at("xray_sha256") == ppokit::artifacts::Sha256OfFile(source),
            "audit: the report identifies the task, policy and recording");
    }

    auto const write = [&](fs::path const& file, ppokit::view::Xray const& copy, std::size_t count) {
        ppokit::view::XrayWriter writer(file, copy.header);
        for (std::size_t index = 0; index < count; ++index)
        {
            auto const& row = copy.records[index];
            Check(writer.Write(row.episode, row.step, row.end, row.terminal, row.rows.data()),
                "audit: write a variant record");
        }
        Check(writer.Finish(copy.header.verified), "audit: write the variant header");
    };
    auto const refuse = [&](fs::path const& file, std::string const& diagnostic) {
        Outcome const rejected = Run(command(file));
        Check(rejected.code == 1 && Contains(rejected.output, diagnostic),
            "audit: expected " + diagnostic + ": " + rejected.output);
    };
    fs::path const mismatch = variants / "wrong-policy.xray";
    auto copy = xray;
    char& digit = copy.header.policySha256.at(0);
    digit = digit == '0' ? '1' : '0';
    write(mismatch, copy, copy.records.size());
    refuse(mismatch, "SHA-256");

    for (bool changeAction : {true, false})
    {
        copy = xray;
        auto& row = copy.records[lastDecision].rows;
        auto& value = row[changeAction ? xray.layout.Action() : xray.layout.CategoricalLogit()];
        value = value == 0.F ? 1.F : 0.F;
        fs::path const changed = variants / (changeAction ? "late-action.xray" : "late-logit.xray");
        write(changed, copy, copy.records.size());
        refuse(changed, "action or logits mismatch");
    }
    auto const invalid = [&](auto change, std::string const& diagnostic) {
        auto variant = xray;
        change(variant);
        auto const path = variants / "invalid.xray";
        write(path, variant, variant.records.size());
        refuse(path, diagnostic);
    };
    invalid([](auto& trace) {
        for (auto& record : trace.records) ++record.episode;
    }, "chronology");
    invalid([&](auto& trace) { ++trace.records[lastDecision].step; }, "chronology");
    invalid([](auto& trace) { trace.records.back().end = PPOKIT_STEP_RUNNING; }, "chronology");
    invalid([](auto& trace) { ++trace.header.update.value(); }, "header mismatch");
    refuse(variants, "regular file");
    invalid([&](auto& trace) {
        trace.records[lastDecision].rows[ppokit::view::XrayLayout::Available] = 0.F;
    }, "unavailable");
    invalid([](auto& trace) {
        trace.records.back().rows.front() = std::numeric_limits<float>::quiet_NaN();
    }, "non-finite");
    auto const counted = command(source) + " --expected-episodes ";
    auto const complete = Run(counted + std::to_string(xray.episodes.size()));
    Check(complete.code == 0 && complete.output == result.output,
        "audit: a matching campaign count accepts the same recording");
    auto const incomplete = Run(counted + std::to_string(xray.episodes.size() + 1));
    Check(incomplete.code == 1 && Contains(incomplete.output, "episode count mismatch"),
        "audit: a complete prefix is not a full campaign");
    Check(Run(counted + "0").code == 2 && Run(counted + "1x").code == 2,
        "audit: the expected episode count must be a positive integer");
    fs::path const cut = variants / "missing-terminal.xray";
    write(cut, xray, xray.records.size() - 1);
    refuse(cut, "cut before the end of episode");

    Check(Run(base).code == 2 && Run(command(source) + " --xray-file \"" + source.string() + "\"").code == 2,
        "audit: missing and duplicate arguments are usage errors");
    Check(Fingerprint(project) == before, "audit: accepted and rejected requests leave all project files unchanged");
}

} // namespace

/**
 * @brief The decision X-ray (eval --replay --xray, timeline --xray): PPO (reach), a
 *        categorical action (pong), MAPPO (team_line with a world); the options checked; a
 *        network library without shadow evaluates without X-ray.
 */
void DecisionXray(fs::path const& root)
{
    // PPO, Gaussian action: the scaffold project.
    fs::path const reach = MakeProject(root / "xray-reach", 100.0);
    WriteSuite(reach, "smoke", ">= 0", 1000, {}, false);
    std::string const at = " --project \"" + reach.string() + "\"";
    Outcome const trained = Run("train --fresh --updates 4 --history-every 2" + at);
    Check(trained.code == 0, "the reach project trains: " + trained.output);
    if (trained.code != 0) return;
    ppokit::view::Xray const single = CheckEvaluationXray(reach, "reach");
    Check(single.header.hasValue && single.header.update == std::optional<std::uint64_t>(4)
            && single.header.heads.gaussianAxes.size() == 2 && single.header.agentCapacity == 1,
        "the X-ray of the LATEST policy has the value of its critic and the Gaussian head");

    Outcome const noReplay = Run("eval --suite smoke --xray" + at);
    Check(noReplay.code == 2 && Contains(noReplay.output, "--xray goes with --replay"),
        "--xray without --replay is a usage error: " + noReplay.output);
    Check(Run("play --episodes 1 --xray" + at).code == 2 && Run("train --updates 1 --xray" + at).code == 2,
        "--xray is an option of eval and timeline");
    fs::path const sidecar = reach / "checkpoints" / "evaluation_smoke.xray";
    Outcome const replayed = Run("eval --suite smoke --replay" + at);
    Check(replayed.code == 0 && !fs::exists(sidecar),
        "a replay recorded again without --xray does not keep the X-ray of the former one");
    fs::remove(reach / "checkpoints" / "evaluation_smoke.json");
    fs::remove(reach / "checkpoints" / "evaluation_smoke.ppkr");

    // timeline --xray: one X-ray per snapshot replay; the value only where LATEST holds the critic.
    fs::path const folder = reach / "checkpoints" / "timeline" / "smoke";
    Outcome const plainTimeline = Run("timeline --suite smoke --episodes 2" + at);
    Check(plainTimeline.code == 0 && !fs::exists(folder / "00000004.xray"), "timeline without --xray writes no X-ray");
    std::map<std::string, std::string> const plainFiles = Fingerprint(folder);
    Outcome const timeline = Run("timeline --suite smoke --episodes 2 --xray" + at);
    std::string const once = "X-ray: 2 of 3 snapshots have no critic value V(s): the history keeps their actor alone";
    Check(timeline.code == 0 && Contains(timeline.output, once) && !Contains(timeline.output, "X-ray without value")
            && timeline.output.find(once) == timeline.output.rfind(once),
        "timeline --xray plays every snapshot and says once that the older ones have no critic value: "
            + timeline.output);
    if (timeline.code != 0) return;
    std::size_t named = 0;
    for (std::string const& line : Lines(timeline.output))
    {
        if (line.rfind("X-ray of ", 0) != 0) continue;
        std::string const file = line.substr(line.find("): ") + 3);
        named += fs::is_regular_file(file) ? 1 : 0;
        Check(fs::is_regular_file(file), "timeline names X-rays that are there once it has ended: " + file);
    }
    Check(named == 3, "timeline names the X-ray of each snapshot: " + timeline.output);
    std::map<std::string, std::string> const withXray = Fingerprint(folder);
    Check(withXray.size() == plainFiles.size() + 3, "timeline --xray adds one X-ray per snapshot replay");
    for (auto const& [name, digest] : plainFiles)
        Check(withXray.count(name) != 0 && withXray.at(name) == digest,
            "timeline --xray changes neither the replays nor timeline.json: " + name);
    Check(Run("timeline --suite smoke --episodes 2 --xray" + at).code == 0 && Fingerprint(folder) == withXray,
        "timeline --xray run twice gives identical files");
    for (char const* snapshot : {"00000000", "00000002", "00000004"})
    {
        fs::path const replay = folder / (std::string(snapshot) + ".ppkr");
        ppokit::view::Xray const xray = ppokit::view::ReadXray(ppokit::view::XrayPathFor(replay));
        bool const latest = std::string(snapshot) == "00000004";
        Check(xray.header.verified && xray.records.size() == ppokit::view::ReadReplay(replay).size()
                && xray.header.hasValue == latest && !xray.episodes.empty() && xray.records.back().episode == 1,
            std::string("the X-ray of snapshot ") + snapshot
                + " is verified, follows its replay, and has a value only with the critic of its update");
    }
    Outcome const without = Run("timeline --suite smoke --episodes 2" + at);
    Check(without.code == 0 && Fingerprint(folder) == plainFiles,
        "a timeline rebuilt without --xray keeps no X-ray of the former one");

    // A categorical action: the pong game.
    fs::path const pong = MakePongProject(root / "xray-pong");
    Outcome const pongTrained = Run("train --fresh --updates 2 --project \"" + pong.string() + "\"");
    Check(pongTrained.code == 0, "the pong project trains: " + pongTrained.output);
    if (pongTrained.code == 0)
    {
        ppokit::view::Xray const xray = CheckEvaluationXray(pong, "pong");
        Check(xray.header.hasValue && xray.header.heads.categorical.size() == 1
                && xray.header.heads.categorical.front().categories == 3,
            "the X-ray of a categorical policy has its three logits and the value");
        if (!xray.records.empty())
        {
            CheckPongShift(pong, xray);
            CheckPongAudit(pong, xray);
        }
        // Without a recording, the episodes of a game whose objects share nothing are played on several threads.
        fs::path const report = pong / "checkpoints" / "evaluation_smoke.json";
        std::string const expected = ReadText(report);
        Outcome const threads = Run("eval --suite smoke --threads 4 --project \"" + pong.string() + "\"");
        Check(threads.code == 0 && !Contains(threads.output, "One thread plays") && ReadText(report) == expected,
            "pong is evaluated on several threads, with the same report: " + threads.output);
    }

    // MAPPO: the team with a centralized critic, in the environment that publishes a world.
    fs::path const team = MakeTeamGraphProject(root / "xray-team", 1);
    GiveWorld(team, PPOKIT_TEAM_LINE_WORLD_ENVIRONMENT, TeamLineWorld());
    WriteSmokeSuite(team, "reached.rate");
    Outcome const teamTrained = Run("train --fresh --updates 3 --project \"" + team.string() + "\"");
    Check(teamTrained.code == 0, "the team with a world trains: " + teamTrained.output);
    if (teamTrained.code == 0)
    {
        ppokit::view::Xray const xray = CheckEvaluationXray(team, "team");
        Check(xray.header.hasValue && xray.header.agentCapacity == 3 && !xray.header.criticGroups.empty()
                && xray.header.hasCriticInput,
            "the X-ray of a team has a row per agent, the centralized critic's input and its value");
        std::vector<std::size_t> counts(xray.layout.agents);
        std::size_t total = 0;
        for (auto const& record : xray.records)
        {
            if (record.terminal) continue;
            for (std::size_t agent = 0; agent < counts.size(); ++agent)
            {
                if (record.Row(xray.layout, agent)[ppokit::view::XrayLayout::Available] == 1.F)
                {
                    ++counts[agent];
                    ++total;
                }
            }
        }
        Outcome const audit = Run("xray-audit --project \"" + team.string() + "\" --policy checkpoints/policy.ppokit"
            " --xray-file checkpoints/evaluation_smoke.xray");
        Json const report = Json::parse(audit.output, nullptr, false);
        Check(audit.code == 0 && report.is_object() && report.at("agent_decisions") == Json(counts)
                && report.at("decisions") == total && report.at("episodes") == xray.episodes.size()
                && report.at("critic_values_checked") == true && !report.contains("action_counts"),
            "team audit: count available decisions by slot across episodes: " + audit.output);
        // The same audit is the X-ray line of the report, which finds the recording by itself.
        Outcome const page = Run("report --project \"" + team.string() + "\"");
        Check(page.code == 0
                && Contains(ReadText(team / "checkpoints" / "report.html"),
                    "the agent of update 3 makes the same " + std::to_string(total) + " decisions again. Critic values checked."),
            "the report of the team reads its evaluation X-ray: " + page.output);
        std::string const strict = "xray-audit --require-critic-values --project \"" + team.string()
            + "\" --policy checkpoints/policy.ppokit --xray-file checkpoints/evaluation_smoke.xray";
        Outcome const verified = Run(strict);
        Check(verified.code == 0 && verified.output == audit.output,
            "team audit: requiring critic values changes nothing when they were checked: " + verified.output);
        // An unreadable training artifact beside the policy hides the matching one of the project.
        fs::path const unreadable = team / "checkpoints" / "training.ppokit";
        std::ofstream(unreadable) << "not an artifact";
        Outcome const tolerant = Run("xray-audit --project \"" + team.string() + "\" --policy checkpoints/policy.ppokit"
            " --xray-file checkpoints/evaluation_smoke.xray");
        Check(tolerant.code == 0 && Contains(tolerant.output, "\"critic_values_checked\":false"),
            "team audit: critic values stay optional by default: " + tolerant.output);
        Outcome const unverified = Run(strict);
        fs::remove(unreadable);
        Check(unverified.code != 0 && Contains(unverified.output, "critic values not checked"),
            "team audit: requiring critic values fails without a usable training checkpoint: " + unverified.output);
    }

    // A native network library has no shadow: the evaluation goes on, without X-ray.
    fs::path const native = MakeTeamProject(root / "xray-native", 3);
    GiveWorld(native, PPOKIT_TEAM_LINE_NATIVE_WORLD_ENVIRONMENT, TeamLineWorld());
    std::string const nativeAt = " --project \"" + native.string() + "\"";
    Check(Run("train --fresh --updates 2" + nativeAt).code == 0, "the native team with a world trains");
    Outcome const unavailable = Run("eval --suite line --replay --xray" + nativeAt);
    Check(unavailable.code == 0
            && Contains(unavailable.output, "X-ray unavailable: the network library is not a PPOKit graph backend")
            && fs::exists(native / "checkpoints" / "evaluation_line.ppkr")
            && fs::exists(native / "checkpoints" / "evaluation_line.json")
            && !fs::exists(native / "checkpoints" / "evaluation_line.xray"),
        "a network library without shadow evaluates and replays without X-ray: " + unavailable.output);
}

/**
 * @brief The audit of the evaluation X-ray does not replay a network with memory: once recorded, the
 *        report says so and gives no command, since recording again would end the same way.
 */
void XrayOfANetworkWithMemory(fs::path const& root)
{
    fs::path const project = MakeMemoryProject(root / "memory-xray", 1);
    WriteSuite(project, "smoke", ">= 0", 1);
    std::string const at = " --project \"" + project.string() + "\"";
    Check(Run("train --updates 1 --fresh" + at).code == 0, "the project with memory of the X-ray trains");
    Outcome const recorded = Run("eval" + at + " --suite smoke --model LATEST --replay --xray");
    Check(recorded.code == 0 && fs::exists(project / "checkpoints" / "evaluation_smoke.xray"),
        "the X-ray of a network with memory is recorded: " + recorded.output);
    std::string const said = XraySentenceOfTheReport(project);
    Check(said.rfind("X-ray unavailable: this check does not replay a network with memory (gru, lstm).", 0) == 0
            && !Contains(said, "To record"),
        "the X-ray of a network with memory says why it is not checked, without a command to run again: " + said);
}

} // namespace run_tests
